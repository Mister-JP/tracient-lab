"""CPU-only fixture. Make real tiny MP4s, stub model loads, score invented labels."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lab import camera_driver as driver, camera_evidence as ev
from lab import camera_stream as cs, camera_tracks as ct, records
from lab.camera_service import Service, PERIOD
from tests.test_camera_stream import metadata, movie
from tests.test_camera_score import HEADER, label
from tests.test_camera_tracks import fake


class Scheduling(unittest.TestCase):
    def test_clocks_share_full_cost_and_charge_intervening_advances(self):
        out = []
        s = Service("example", None, out.append)
        params = dict(method="center", ground_m=-2.2)
        for i, advance in enumerate((10, 10, 60, 10, 50, 10)):
            view = dict(advance_ns=advance, decode_ns=advance + 2, infer_ns=20)
            row = dict(
                window=0,
                tick=i // 2,
                clock=("container", "metadata")[i % 2],
                views={"6": view, "7": view},
                reused=i == 1,
                variants=[dict(**params, map_ns=3, fuse_ns=4)],
            )
            s.step(row, [dict(**params, source="fused", track_ns=7)])
        self.assertEqual([r["service_ns"] for r in out], [78, 78, 178, 198, 178, 178])

    def test_no_waiting_and_boundary(self):
        out = []
        s = Service("example", None, out.append)
        key = (60, *ct.PRIMARY)
        for k, ns in enumerate((PERIOD, PERIOD + 1, 1, 4 * PERIOD)):
            s.schedule(key, k, ns)
        s.schedule((240, *ct.PRIMARY), 4, 1)
        self.assertEqual(
            [r["outcome"] for r in out], ["timely", "late", "dropped", "late", "timely"]
        )
        self.assertEqual(
            s.counts[key],
            dict(scheduled=4, accepted=3, completed=3, dropped=1, late=2, timely=1),
        )

    def test_frozen_grid(self):
        requests = driver.requests()
        self.assertEqual(len(requests), 480)
        for row in requests:
            t = row["tick"]
            self.assertEqual(
                row["frame"], 6 * t + (t // 1000 if row["clock"] == "metadata" else 0)
            )


class Driver(unittest.TestCase):
    def setUp(self):
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        root = Path(self.enterContext(TemporaryDirectory()))
        self.data, self.weights, release = (
            root / "data",
            root / "weights",
            root / "motion",
        )
        self.pred, self.scored = root / "direct", root / "score"
        self.manifest = root / "pins.json"
        self.reference = self.weights / "VIS2" / "Label.csv"
        for p in [self.data, self.weights / "TV1", release, self.reference.parent]:
            p.mkdir(parents=True)
        (release / "run.json").write_text('{"phase":"motion"}')
        (release / "manifest.json").write_text(
            records.encode(records.manifest(release))
        )
        weights = {}
        for m, (filename, _) in ev.WEIGHTS.items():
            f = self.weights / "TV1" / filename
            f.write_text("fixture " + m)
            weights[m] = (filename, records.digest(f))
        self.enterContext(patch.dict(ev.WEIGHTS, weights))
        sensors = ((6, 68, 18), (7, 75, 18))
        self.enterContext(patch.object(ev, "SENSORS", sensors))
        self.doc = dict(
            schema="camera-1",
            cameras=[],
            code_sha256=records.fingerprint(),
            detectors={m: sha for m, (_, sha) in weights.items()},
            release_sha256=records.digest(release / "manifest.json"),
        )
        for d, s, n in sensors:
            path = self.data / f"camera{d}.json"
            path.write_text(records.encode(metadata(d) | dict(sessionId=s)))
            clip = movie(root, d - 5)
            clip.path.rename(self.data / f"camera{d}.mp4")
            self.doc["cameras"].append(
                dict(
                    device=d,
                    session=s,
                    frames=n,
                    record_sha256=records.digest(path),
                    video_sha256=clip.sha256,
                )
            )
        self.manifest.write_text(records.encode(self.doc))
        self.common = [
            "--manifest",
            str(self.manifest),
            "--manifest-sha256",
            records.digest(self.manifest),
            "--data",
            str(self.data),
        ]
        self.predict = [
            "predict",
            *self.common,
            "--weights",
            str(self.weights),
            "--release",
            str(release),
            "--out",
            str(self.pred),
        ]
        grid = [
            r | dict(frame=i)
            for r, i in zip(islice(cs.schedule(), 6), [0, 0, 6, 7, 12, 13], strict=True)
        ]
        self.enterContext(patch.object(driver, "EXPECTED", (6, 5)))
        self.enterContext(patch.object(cs, "schedule", side_effect=lambda: iter(grid)))
        calibrate = cs.calibration
        self.enterContext(
            patch.object(
                cs,
                "calibration",
                side_effect=lambda *args: calibrate(*args, width=64, height=48),
            )
        )
        self.enterContext(
            patch.object(
                cs, "_load", return_value=lambda _: ([[30, 20, 34, 28]], [3], [0.9])
            )
        )
        self.enterContext(
            patch.object(ev, "memory", return_value=dict(peak_rss_bytes=10))
        )

        def tracker(folder, digest, *, emit):
            with cs._measure(emit, "load_s6"):
                return ct.Tracking(fake, emit=emit)

        self.enterContext(
            patch.object(ct.Tracking, "from_release", side_effect=tracker)
        )

    def commands(self):
        digest = driver.main(self.predict)
        self.assertEqual(digest, records.digest(self.pred / "manifest.json"))
        # The only CSV did not exist during prediction.
        self.reference.write_text(
            HEADER + "".join(label(t, x=2) for t in range(600, 661))
        )
        return [
            "score",
            *self.common,
            "--predictions",
            str(self.pred),
            "--predictions-sha256",
            digest,
            "--reference",
            str(self.reference),
            "--reference-sha256",
            records.digest(self.reference),
            "--out",
            str(self.scored),
        ]

    def test_round_trip(self):
        args = self.commands()
        direct = records.read(self.pred / "run.json")
        self.assertEqual([r["model"] for r in direct["models"]], list(ev.MODELS))
        self.assertEqual(direct["models"][0]["stages"]["infer"]["warm"]["n"], 9)
        self.assertEqual(len(list(ev.rows(self.pred / "delivery.jsonl"))), 216)
        digest = driver.main(args)
        result = records.verify(self.scored, digest)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["models"][1]["roster"]["pooled"]["eligible"], 3)
        self.assertEqual(
            self.stdout.getvalue().splitlines(),
            [f"PROGRESS {i}" for i in range(1, 13)] * 2,
        )
        with self.assertRaises(FileExistsError):
            driver.main(self.predict)

    def test_cli_excludes_reference_and_duplicates(self):
        for suffix in (["--ref", "x"], ["--reference", "x"], ["--out", "new"]):
            with self.assertRaises(SystemExit):
                driver.parse(self.predict + suffix)

    def test_reference_and_camera_digest(self):
        args = self.commands()
        self.reference.write_text(HEADER)
        with self.assertRaisesRegex(ValueError, "changed input"):
            driver.main(args)
        self.assertFalse((self.scored / "manifest.json").exists())
        (self.data / "camera7.json").write_text("{}")
        args[-1] += "-second"
        with self.assertRaisesRegex(ValueError, "changed input"):
            driver.main(args)

    def test_corrupt_output_rejected_before_opening_reference(self):
        args = self.commands()
        self.reference.unlink()
        (self.pred / f"{ev.MODELS[1]}.estimates.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "changed input"):
            driver.main(args)

    def test_resealed_wrong_roster_precedes_reference(self):
        args = self.commands()
        self.reference.unlink()
        file = self.pred / f"{ev.MODELS[1]}.estimates.jsonl"
        lines = file.read_bytes().splitlines(keepends=True)
        tampered = json.loads(lines[-1])
        tampered["tracks"][0]["last"] += 1
        for i, (content, error) in enumerate(
            [
                (lines[:-1], "partial estimates"),
                (lines[:-1] + [lines[-2]], "unexpected slot"),
                (
                    lines[:-1] + [(json.dumps(tampered) + "\n").encode()],
                    "future or injected",
                ),
            ]
        ):
            file.write_bytes(b"".join(content))
            manifest = self.pred / "manifest.json"
            manifest.write_text(records.encode(records.manifest(self.pred)))
            args[args.index("--predictions-sha256") + 1] = records.digest(manifest)
            args[-1] += str(i)
            with self.assertRaisesRegex(ValueError, error):
                driver.main(args)

    def test_resealed_wrong_delivery(self):
        args = self.commands()
        self.reference.unlink()
        ledger = self.pred / "delivery.jsonl"
        ledger.write_bytes(
            ledger.read_bytes().replace(b'"service_ns":', b'"incorrect":', 1)
        )
        manifest = self.pred / "manifest.json"
        manifest.write_text(records.encode(records.manifest(self.pred)))
        args[args.index("--predictions-sha256") + 1] = records.digest(manifest)
        with self.assertRaisesRegex(ValueError, "inconsistent delivery"):
            driver.main(args)

    def test_edited_camera_during_execution(self):
        step = ev.Archive.step

        def mutate(archive, row):
            step(archive, row)
            if archive.state["completed"] == 5:
                file = self.data / "camera6.json"
                file.write_bytes(file.read_bytes() + b" ")

        with patch.object(ev.Archive, "step", mutate):
            with self.assertRaisesRegex(ValueError, "inputs or code changed"):
                driver.main(self.predict)
        self.assertFalse((self.pred / "manifest.json").exists())

    def test_evidence_mutation_before_sealing(self):
        step = ev.Archive.step

        def mutate(archive, row):
            step(archive, row)
            if archive.state["completed"] == 12:
                with (self.pred / "events.jsonl").open("ab") as f:
                    f.write(b"{}\n")

        with patch.object(ev.Archive, "step", mutate):
            with self.assertRaisesRegex(ValueError, "changed output"):
                driver.main(self.predict)
        self.assertFalse((self.pred / "manifest.json").exists())

    def test_failed_late_finish_no_seal(self):
        observe = cs.observe

        def truncated(*args, **kwargs):
            # Every expected result exists but the generator never emits finish.
            yield from islice(observe(*args, **kwargs), 6)

        with patch.object(cs, "observe", side_effect=truncated):
            with self.assertRaisesRegex(ValueError, "incorrect finish"):
                driver.main(self.predict)
        self.assertEqual(records.read(self.pred / "run.json")["status"], "failed")
        self.assertEqual(len(list(ev.rows(self.pred / "progress.jsonl"))), 6)
        self.assertFalse((self.pred / "manifest.json").exists())

    def test_duplicate_json_and_nonfinite(self):
        for bad in ('{"x":1,"x":2}', '{"x":1e900}', '{"x":NaN}'):
            self.manifest.write_text(bad + "\n")
            with self.assertRaises(ValueError):
                list(ev.rows(self.manifest))

    def test_wrong_order_and_extra_role(self):
        for index, wrong in enumerate(
            (
                self.doc | dict(reference="anything"),
                self.doc | dict(cameras=self.doc["cameras"][::-1]),
            )
        ):
            self.manifest.write_text(records.encode(wrong))
            self.predict[self.predict.index("--manifest-sha256") + 1] = records.digest(
                self.manifest
            )
            self.predict[-1] += str(index)
            with self.assertRaises(ValueError):
                driver.main(self.predict)
