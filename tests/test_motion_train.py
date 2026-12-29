"""Private-development trainer contracts exercised on invented coordinates only."""

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from lab import (
    engine,
    motion_models as m,
    motion_samples as s,
    motion_train as driver,
    records,
)
from tests.motion_fixture import tracks, generate, tiny


def prefix():
    h = np.zeros((1, 11, 2))
    h[0, :, 1] = np.arange(11)
    return dict(
        history=h,
        start_us=np.array([1716820000000000]),
        frame_us=np.array([1716820000800000]),
    )


class Features(TestCase):
    def test_motion_heading_time_scale_and_rotation(self):
        h = prefix()["history"]
        p = np.array([[3.0, 16.0]])
        x, v, basis = m.inputs("S6", h, p, [800_000], [3])
        np.testing.assert_allclose(v, [[0, 5]])
        np.testing.assert_allclose(basis, [[[0, 1], [-1, 0]]])
        np.testing.assert_allclose(x[0, -1], [2, 0, -3, 3, 5, 0, 0.8, 5])
        offset = np.array([5e5, 3e6])
        rot = np.array([[0.6, 0.8], [-0.8, 0.6]])
        for stage, sec in (("S2", None), ("S6", [3])):
            before = m.inputs(stage, h, p, [800_000], sec)
            after = m.inputs(stage, h @ rot + offset, p @ rot + offset, [800_000], sec)
            np.testing.assert_allclose(after[0], before[0], atol=1e-6)
            np.testing.assert_allclose(after[1], before[1] @ rot, atol=1e-6)
        stationary, _, axis = m.inputs("S2", h * 0, p * 1e6, [1_150_000])
        np.testing.assert_equal(axis, [np.eye(2)])
        self.assertLessEqual(abs(stationary).max(), 12)
        for dt in [0, 800, 799_999, 1_150_001, 800_000.0]:
            with self.assertRaises(ValueError):
                m.inputs("S2", h, p, [dt])
        with self.assertRaises(ValueError):
            m.inputs("S6", h, p, [1_000_000], [4])

    def test_wrong_contact_uses_same_features_and_absolute_frame(self):
        item = prefix()
        p = np.array([[3.0, 16.0]])
        fake = m.Model("S6", None, {})
        with patch.object(
            engine, "predict", return_value=np.tile([1.0, 2.0], (4, 1))
        ) as call:
            result = m.forecast(fake, item, p)
            np.testing.assert_equal(result[0, 2], [1.0, 32.0])
            seen = call.call_args.args[1]["x"][2]
            np.testing.assert_equal(
                seen, m.inputs("S6", item["history"], p, [800_000], [3])[0][0]
            )
            changed = m.forecast(fake, item, p + [4, 0])
            np.testing.assert_equal(changed[0, 2], [5.0, 32.0])
            self.assertTrue(np.isnan(m.forecast(fake, item, [[np.nan, np.nan]])).all())
            self.assertEqual(call.call_count, 2)
            with self.assertRaises(ValueError):
                m.forecast(fake, item, [[2.0, np.nan]])

    def test_hard_fifth_absent_and_no_label_path(self):
        x, y, quality, counts = tracks()
        s._validate(x, y)
        entry = dict(scene=0, site="test", group="sample", quality=quality)
        a = s.example("S2", entry, x, y, True)
        b = s.example("S6", entry, x, y, True)
        self.assertEqual(y["truth"][0], 4)
        np.testing.assert_equal(a["y"][a["row"] == 0], np.zeros((4, 1)))
        np.testing.assert_equal(a["y"][a["status"] == 1], np.zeros((4, 1)))
        self.assertEqual(s.support(a)["absent"], 1)
        np.testing.assert_equal(b["column"][b["row"] == 0], [0, 1, 2, 3])
        np.testing.assert_equal(b["point"][0], y["truth_xy"][0])
        c = s.example("S6", entry, x, y, False)
        self.assertEqual(len(c["x"]), counts["known_3s"])
        self.assertEqual(set(c["column"]), {2})
        # Metadata poisoning cannot alter the permitted features.
        other = dict(y, future=y["future"] + 10, actor=y["actor"] + 42)
        poisoned = dict(
            x,
            velocity=np.full_like(x["velocity"], np.nan),
            scene=x["scene"] + 4,
            kind=x["kind"] * 0,
            moving=~x["moving"],
        )
        for stage, split in (("S2", a), ("S6", b)):
            after = s.example(stage, entry, poisoned, other, True)
            np.testing.assert_equal(after["x"], split["x"])
            if stage == "S6":
                self.assertFalse(np.array_equal(after["y"], split["y"]))
        with self.assertRaises(ValueError):
            s._validate(x, dict(y, truth_slot=y["truth_slot"] + 1))

    def test_class_endings_partial_followup_and_microsecond_deadlines(self):
        x, y, quality, _ = tracks()
        entry = dict(scene=8, site="4", group="visit-0082", quality=quality)
        y["status"][y["status"] == 1] = 3
        y["known"][1, 2:] = False
        y["future"][1, 2:] = np.nan
        y["broken"][2] = True
        x["start_us"] += 1_716_820_000_000_000
        valid = x["frame_us"] >= 0
        x["frame_us"][valid] += 1_716_820_000_350_000
        s._validate(x, y)
        links = s.example("S2", entry, x, y, False)
        self.assertEqual(s.support(links)["absent"], 0)
        self.assertTrue((links["status"] == 4).all())
        motion = s.example("S6", entry, x, y, False)
        self.assertNotIn(1, motion["row"])
        self.assertIn(2, motion["row"])
        self.assertEqual(s.support(motion)["broken"], 1)
        np.testing.assert_allclose(motion["x"][:, -1, 6], 1.15)
        self.assertEqual(motion["issue"][0], 1_716_820_003_150)

    def test_rare_and_ordinary_sampling(self):
        x, y, quality, _ = tracks()
        x, y = (
            {k: np.concatenate([v] * 10) for k, v in part.items()} for part in (x, y)
        )
        entry = dict(scene=0, site="test", group="sample", quality=quality)
        for stage in m.TASK:
            split = s.example(stage, entry, x, y, True)
            stats = s.support(split)
            self.assertEqual(stats["hard"], 10)
            self.assertGreater(stats["ordinary"], 0)
            self.assertLessEqual(stats["cases"], 248)
            if stage == "S2":
                self.assertGreaterEqual(stats["absent"], 2)
                self.assertEqual(stats["starts"], 62)
            else:
                self.assertEqual(stats["per_column"]["2"], 140)
            repeat = s.example(stage, entry, x, y, True)
            np.testing.assert_equal(split["case"], repeat["case"])
            # No eligible windows, no absent contacts and sparse coverage are valid.
            empty = [{k: a[:0] for k, a in part.items()} for part in (x, y)]
            self.assertIsNone(s.example(stage, entry, *empty, True))

    def test_matrix_and_mean_selection(self):
        jobs = list(driver.schedule())
        self.assertEqual(len({i["id"] for i in jobs}), 112)
        first = []
        for draw in range(2):
            sets = [
                set(
                    next(
                        i
                        for i in jobs
                        if i["fraction"] == f and i["config"]["draw"] == draw
                    )["groups"]
                )
                for f in (0.1, 0.25, 0.5)
            ]
            self.assertTrue(sets[0] < sets[1] < sets[2])
            if draw:
                self.assertEqual([len(a & b) for a, b in zip(sets, first)], [0, 0, 2])
            first = sets
        with self.assertRaises(ValueError):
            driver.select(jobs)
        for j in jobs:
            j.update(
                status="complete",
                loss=0 if j["fraction"] < 1 else 1,
                score={"score": 0.5},
            )
        self.assertEqual(driver.select(jobs)[1], {"S2": 0, "S6": 0})
        jobs[-1]["loss"] = 0.5
        self.assertEqual(driver.select(jobs)[1], {"S2": 0, "S6": 64})


class Integration(TestCase):
    def setUp(self):
        self.logs = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        self.args = generate(Path(self.enterContext(TemporaryDirectory())))
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def test_replay_probes_seal_and_leakage(self):
        args = self.args
        sha = tiny(args)
        self.assertEqual(
            self.logs.getvalue().splitlines(), [f"PROGRESS {i}" for i in range(1, 9)]
        )
        frozen = m.Frozen(args.out, sha)
        self.assertTrue(frozen.synthetic)
        x, y, _, _ = tracks(offset=1000)
        for stage in m.TASK:
            model = frozen.load(stage, arm=16, seed=41)
            folder = args.out / (stage + "-100-0-16-41")
            row = records.read(folder / "run.json")["trials"][0]
            self.assertIsNotNone(row["cka_to_first_seed"])
            self.assertIn("constant_channels", row["probe"]["layers"]["input"])
            self.assertEqual(row["step"]["completed_batches"], 2)
            self.assertEqual(len(row["probe"]["trace"]), 3)
            self.assertEqual(row["score"]["by_light"], {})
            with np.load(folder / "checkpoints" / "val.npz", allow_pickle=False) as val:
                if stage == "S2":
                    p = m.probabilities(model, x)
                    self.assertTrue(np.isnan(p[x["slot"] < 0]).all())
                    expected = p[x["slot"] >= 0]
                    np.testing.assert_allclose(
                        expected, val["pred"][: len(expected), 0], atol=1e-5
                    )
                    flipped = dict(
                        x, point=x["point"][:, ::-1], slot=x["slot"][:, ::-1]
                    )
                    np.testing.assert_allclose(
                        m.probabilities(model, flipped), p[:, ::-1], atol=1e-5
                    )
                else:
                    result = m.forecast(model, x, y["truth_xy"])
                    valid = y["known"][:, 2]
                    features, v, basis = m.inputs(
                        stage,
                        x["history"][valid],
                        y["truth_xy"][valid],
                        x["frame_us"][valid] - x["start_us"][valid],
                        np.full(valid.sum(), 3),
                    )
                    expected = (
                        basis
                        @ (result[valid, 2] - y["truth_xy"][valid] - 3 * v)[:, :, None]
                    )[:, :, 0]
                    np.testing.assert_allclose(
                        expected, val["pred"][: len(expected)], atol=1e-4
                    )
        self.assertEqual(
            m.load(args.out, sha, "S6").config["width"], frozen.selected["S6"]
        )
        with self.assertRaises(FileExistsError):
            tiny(args)
        item = frozen.queue[0]
        file = args.out / item["id"] / "checkpoints" / f"epoch-{item['best']}.pt"
        file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            frozen.load("S2", arm=0)
        with self.assertRaisesRegex(ValueError, "verification"):
            m.Frozen(args.out, sha)

    def test_failed_attempt_and_wrong_inputs(self):
        args = self.args
        with patch.object(
            driver.w, "probe", side_effect=RuntimeError("invented interruption")
        ):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                tiny(args)
        state = records.read(args.out / "run.json")
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["queue"][0]["status"], "failed")
        self.assertEqual(state["queue"][1]["status"], "queued")
        with self.assertRaises(ValueError):
            m.Frozen(args.out, records.digest(args.out / "manifest.json"))
        with self.assertRaisesRegex(ValueError, "untrusted"):
            s.build(args.fit, "fit", "f" * 64)
        with self.assertRaisesRegex(ValueError, "role"):
            s.build(args.tune, "fit", args.tune_sha256)
        args.out = args.out.with_name("over")
        args.budget_seconds = 7201
        with self.assertRaisesRegex(ValueError, "budget"):
            tiny(args)
