"""Use only ephemeral generated data, including for the study-custody tests."""

from contextlib import redirect_stderr
import io
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

import run
from lab import (
    data,
    device,
    engine,
    experiment,
    fixtures,
    health,
    inspectors,
    plan,
    records as r,
)


def consent(package):
    key = r.sha(package)
    return dict(
        plan=key,
        author="author",
        rights=True,
        authorized=True,
        reviews={
            role: dict(vote="APPROVE", plan=key, reviewer=role, evidence=r.sha(role))
            for role in plan.ROLES
        },
    )


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.out = self.dir / "attempt"
        self.inputs = self.dir / "source"
        self.test = self.dir / "different-custodian.npz"
        self.inputs.mkdir()
        # A supported roster to exercise the prepared-data path.
        for role in health.ROLES:
            src = fixtures.sample("S4", role)
            for site in np.unique(src["site"]):
                for cls in [0, 1]:
                    ix = np.flatnonzero(
                        src["known"]
                        & src["available"]
                        & (src["site"] == site)
                        & (src["y"][:, 0] == cls)
                    )
                    src["night"][ix] = np.arange(len(ix)) % 2 == 0
            np.savez(self.inputs / (role + ".npz"), **src)
        r.save(self.inputs / "criteria.json", r.encode(health.illustrative("binary")))
        (self.inputs / "test.npz").rename(self.test)
        self.spec = r.read(r.ROOT / "plans/S4.json") | dict(
            epochs=2, device="cpu", widths=[8], fractions=[1]
        )
        self.package = plan.freeze(
            self.spec, self.inputs, r.digest(self.test), "</script><b>Study</b>"
        )
        self.enterContext(redirect_stderr(io.StringIO()))

    def start(self, approval=None):
        r.save(self.inputs / "plan.json", r.encode(self.package))
        r.save(
            self.inputs / "approval.json", r.encode(approval or consent(self.package))
        )
        run.fit(self.inputs, self.out)
        lock = r.digest(self.out / "fit/manifest.json")
        self.release = dict(
            fit=lock,
            test=r.digest(self.test),
            custodian="outside",
            release=True,
            readiness=r.sha("ready"),
            evidence_review=r.sha("reviewed"),
        )
        return r.verify(self.out / "fit", lock)

    def examine(self):
        experiment.examine(
            self.out, self.inputs, self.test, self.release["fit"], self.release
        )

    def test_health_order_and_independent_score(self):
        with patch.object(data, "load", wraps=data.load) as load:
            state = self.start()
            self.assertEqual(
                [c.args[0].name for c in load.call_args_list],
                ["train.npz", "val.npz", "transfer.npz"],
            )
        self.assertEqual(state["status"], "complete")
        self.assertEqual(set(state["health"]), {"train", "val", "transfer"})
        self.assertNotIn("</script><b>", (self.out / "fit/index.html").read_text())
        self.assertEqual(len(state["selected"]), 2)
        for row in state["trials"]:
            self.assertEqual(
                row["best"], min(row["epochs"], key=lambda a: a["val_loss"])["epoch"]
            )
            self.assertEqual(row["score"]["no_call"], 3)
            missing = [e for e in row["examples"] if e["outcome"] == "No input"]
            self.assertEqual(len(missing), 3)
            self.assertTrue(
                all(
                    e["prediction"] is None and e["target"] is not None for e in missing
                )
            )
            folder = self.out / "fit" / row["id"]
            self.assertTrue((folder / "probe-0.json").is_file())
            self.assertEqual(row["initial_sha256"], r.digest(folder / "initial.pt"))
            self.assertIn("cka_to_initial", row["probe"]["layers"]["input"])
            if row["config"]["seed"] == 41:
                self.assertIn("cka_to_first_seed", row)
            if row["config"]["width"]:
                counts = row["paired"]
                self.assertEqual(sum(counts[k] for k in ["wins", "losses", "ties"]), 45)
        self.examine()
        exam = r.read(self.out / "exam/run.json")
        self.assertEqual([t["id"] for t in exam["trials"]], state["selected"])
        for trial in exam["trials"]:
            with np.load(
                self.out / "exam" / (trial["id"] + ".npz"), allow_pickle=False
            ) as p:
                hits = sum(
                    ok and seen and (v[0] >= 0.5) == bool(y[0])
                    for ok, seen, v, y in zip(
                        p["known"], p["available"], p["pred"], p["y"]
                    )
                )
                self.assertEqual(trial["score"]["score"], hits / 45)
        with self.assertRaises(FileExistsError):
            self.examine()
        with self.assertRaises(FileExistsError):
            run.fit(self.inputs, self.out)

    def test_hash_and_custody(self):
        state = self.start()
        row = state["trials"][0]
        folder = self.out / "fit"
        self.release["release"] = False
        with self.assertRaises(ValueError):
            self.examine()
        self.release["release"] = True
        file = folder / row["id"] / f"epoch-{row['best']}.pt"
        file.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "artifact"):
            self.examine()
        self.assertFalse((self.out / "exam").exists())
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            experiment._restore(folder, row, {}, "binary", row["best"])

    def test_changed_test_consumes_slot(self):
        self.start()
        original = self.test.read_bytes()
        self.test.write_bytes(original + b"x")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.examine()
        self.test.write_bytes(original)
        with self.assertRaises(FileExistsError):
            self.examine()
        self.assertEqual(r.read(self.out / "exam/run.json")["status"], "failed")

    def test_exact_fraction_counts_precede_budget_check(self):
        for percent in range(1, 101):
            for groups in (1, 25, 50, 100, 999, 50000):
                self.assertEqual(
                    data.group_count(groups, percent / 100),
                    (groups * percent + 99) // 100,
                )
        self.assertEqual(data.group_count(25, 0.2800000000000001), 8)
        path = self.inputs / "train.npz"
        with np.load(path, allow_pickle=False) as src:
            x = dict(src)
        x["group"] = np.array([f"train-event-{(i // 2) % 24}" for i in range(96)])
        x["group"][-2:] = "train-event-24"
        np.savez(path, **x)
        self.spec.update(fractions=[0.28, 0.32, 1], max_train_examples=900)
        self.package = plan.freeze(
            self.spec, self.inputs, r.digest(self.test), "generated schedule"
        )
        with patch.object(device, "choose") as choose:
            with self.assertRaisesRegex(ValueError, "budget"):
                self.start()
            choose.assert_not_called()
        state = r.read(self.out / "fit/run.json")
        self.assertEqual(
            (len(state["trials"]), state["skipped_fractions"], state["train_examples"]),
            (12, [], 1024),
        )
        self.assertEqual(state["checks"], "UNKNOWN")

    def test_budget_stop(self):
        self.spec["max_train_examples"] = 1
        with patch.object(device, "choose") as choose:
            with self.assertRaisesRegex(ValueError, "budget"):
                self.start()
            choose.assert_not_called()
        self.assertEqual(r.read(self.out / "fit/run.json")["status"], "failed")

    def test_review_and_source(self):
        for key, value in [
            ("vote", "REVISE"),
            ("reviewer", " AUTHOR "),
            ("plan", "bad"),
            ("evidence", r.sha("failure")),
        ]:
            record = consent(self.package)
            record["reviews"]["methods"][key] = value
            with self.assertRaises(ValueError):
                plan.approve(self.package, record)
        self.package["source"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source"):
            self.start()

    def test_detect_changed_data_before_training(self):
        (self.inputs / "train.npz").write_bytes(b"new")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.start()

    def test_exam_error_never_inherits_pass(self):
        self.start()
        original = experiment._restore
        for fail_after in (0, 1):
            if fail_after:
                self.out = self.dir / "next-fit"
                self.start()

            def stop(*args):
                if stop.count == fail_after:
                    raise RuntimeError("cannot restore")
                stop.count += 1
                return original(*args)

            stop.count = 0
            with patch("lab.experiment._restore", side_effect=stop):
                with self.assertRaises(RuntimeError):
                    self.examine()
            result = r.read(self.out / "exam/run.json")
            self.assertEqual(
                (result["status"], result["checks"], len(result["trials"])),
                ("failed", "UNKNOWN", fail_after),
            )
            with self.assertRaises(FileExistsError):
                self.examine()

    def test_failure_after_scoring_blocks_clearance(self):
        self.start()
        with patch.object(r.Window, "reconcile", side_effect=ValueError("lost file")):
            with self.assertRaisesRegex(ValueError, "lost file"):
                self.examine()
        result = r.read(self.out / "exam/run.json")
        self.assertEqual((result["status"], result["checks"]), ("failed", "UNKNOWN"))

    def test_failed_checkpoint_keeps_partial_observations(self):
        with patch(
            "lab.experiment._restore", side_effect=RuntimeError("checkpoint failure")
        ):
            with self.assertRaises(RuntimeError):
                self.start()
        result = r.read(self.out / "fit/run.json")
        trial = result["trials"][0]
        self.assertNotIn("fit", trial["epochs"][0])
        self.assertEqual(trial["epochs"][0]["exposures"], trial["step"]["examples"])
        self.assertEqual(result["checks"], "UNKNOWN")

    def test_deleted_unsealed_probe(self):
        original = r.Window.reconcile

        def damage(window):
            (window.folder / "run-001/probe-0.json").unlink()
            original(window)

        with patch.object(r.Window, "reconcile", damage):
            with self.assertRaisesRegex(ValueError, "evidence lost"):
                self.start()
        self.assertEqual(r.read(self.out / "fit/run.json")["status"], "failed")

    def test_changed_unsealed_prediction(self):
        original = r.Window.reconcile

        def damage(window):
            (window.folder / "run-001/val.npz").write_bytes(b"changed")
            original(window)

        with patch.object(r.Window, "reconcile", damage):
            with self.assertRaisesRegex(ValueError, "evidence lost"):
                self.start()

    def test_readiness_and_support_block_release(self):
        self.start()
        del self.release["readiness"]
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.examine()
        self.assertFalse((self.out / "exam").exists())
        self.package["criteria"]["min_groups"] = 999
        self.out = self.dir / "second"
        state = self.start()
        self.assertEqual(state["checks"], "UNKNOWN")
        with self.assertRaisesRegex(ValueError, "did not pass"):
            self.examine()

    def test_transfer_cannot_choose_model(self):
        first = self.start()
        transfer = self.inputs / "transfer.npz"
        with np.load(transfer, allow_pickle=False) as file:
            s = dict(file)
        s["y"][s["known"]] = 1 - s["y"][s["known"]]
        np.savez(transfer, **s)
        self.package["inputs"]["transfer"] = r.digest(transfer)
        self.out = self.dir / "second"
        second = self.start()
        self.assertEqual(first["selected"], second["selected"])
        for a, b in zip(first["trials"], second["trials"]):
            self.assertEqual(a["best"], b["best"])
            self.assertEqual(
                [e["sha256"] for e in a["epochs"]], [e["sha256"] for e in b["epochs"]]
            )
        self.assertNotEqual(first["transfer"]["results"], second["transfer"]["results"])

    def test_first_batch_failure_record(self):
        original = torch.optim.Adam.step
        counter = 0

        def stop(optimizer, *args, **kwargs):
            nonlocal counter
            counter += 1
            if counter == 4:  # two device checks and one good training step
                raise RuntimeError("step failed")
            return original(optimizer, *args, **kwargs)

        with patch.object(torch.optim.Adam, "step", stop):
            with self.assertRaisesRegex(RuntimeError, "step failed"):
                self.start()
        t = r.read(self.out / "fit/run.json")["trials"][0]
        self.assertEqual(
            t["step"], dict(epoch=1, batch_started=2, examples=32, completed_batches=1)
        )
        self.assertEqual(t["epochs"], [])

    def test_abort_keeps_epoch_and_window(self):
        original = engine._train

        def interrupt(*args):
            if args[-1]["epoch"] == 2:
                raise KeyboardInterrupt
            return original(*args)

        with patch("lab.engine._train", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.start()
        folder = self.out / "fit"
        state = r.verify(folder, r.digest(folder / "manifest.json"))
        self.assertEqual(
            [t["status"] for t in state["trials"]], ["failed"] + ["queued"] * 3
        )
        self.assertEqual(len(state["trials"][0]["epochs"]), 1)
        self.assertNotIn('http-equiv="refresh"', (folder / "index.html").read_text())
        self.assertNotIn("selected", state)

    def test_compute_and_selection_rules(self):
        calls = []

        def emulate(backend, *_):
            calls.append(backend)
            if backend != "cpu":
                raise RuntimeError("missing")

        log = []
        with patch.object(device, "_probe", side_effect=emulate):
            jobs = list(plan.matrix(self.spec, 9))
            self.assertEqual(device.choose("auto", {}, "binary", jobs, log), "cpu")
            self.assertEqual(calls[:2], ["cuda", "mps"])
            with self.assertRaises(RuntimeError):
                device.choose("cuda", {}, "binary", jobs, [])
        self.assertEqual(len(log), 3)
        rows = [
            dict(
                fraction=f, config=dict(width=w), loss=loss, id=i, score={"score": 0.7}
            )
            for i, (f, w, loss) in enumerate([(0.5, 0, 0), (1, 8, 1), (1, 0, 1)])
        ]
        self.assertEqual(experiment.compare(rows)[1], [2])

    def test_reject_malformed_and_handle_tiny_groups(self):
        for override in [
            dict(epochs=True),
            dict(widths=[7]),
            dict(fractions=[0.5]),
            dict(seeds=[2, 2]),
            dict(other=3),
        ]:
            with self.assertRaises(ValueError):
                plan.validate(self.spec | override)
        self.assertEqual(
            {f for f, c in plan.matrix(self.spec | dict(fractions=[0.1, 0.5, 1]), 1)},
            {1},
        )

    def test_neighbour_can_differ_from_output_match(self):
        def subset(role, rows):
            src = fixtures.sample("S1", role)
            return {k: v[rows] for k, v in src.items()}

        train, val = subset("train", [1, 2]), subset("val", [1])
        train["x"] = np.array([[0, 100, 0, 0], [1, 0, 0, 0]], np.float32).reshape(
            2, 2, 2
        )
        val["x"] = np.zeros((1, 2, 2), np.float32)
        cfg = next(plan.matrix(self.spec, 1))[1]
        model = engine._build(train, "binary", cfg)
        with torch.no_grad():
            model.head.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
            model.head.bias.zero_()
        self.assertEqual(
            engine.predict(model, train, cfg)[0, 0],
            engine.predict(model, val, cfg)[0, 0],
        )
        sample, _ = inspectors.snapshot(model, train, val, "binary", cfg, {})
        self.assertEqual(sample["neighbour_layer"], "input")
        self.assertEqual(sample["neighbours"][0]["nearest"], "train-row-2")
        cfg.update(model="transformer", width=8)
        sample, _ = inspectors.snapshot(
            engine._build(train, "binary", cfg), train, val, "binary", cfg, {}
        )
        self.assertEqual(sample["neighbour_layer"], "block_0")

    def test_decision_clock_includes_capture_delay(self):
        for stage, seconds in (("S3", 0), ("S6", 3)):
            x, vx, y, vy = np.random.default_rng(100 * int(stage[1]) + 1).normal(
                size=(4, 48, 1)
            )
            s = fixtures.sample(stage, "val")
            delay = (s["issue"] - s["time"][:, -1])[:, None] / 1000
            np.testing.assert_allclose(delay, 0.05)
            at_capture = np.hstack([x - delay * vx, y - delay * vy])
            expected = at_capture + (delay + seconds) * np.hstack([vx, vy])
            np.testing.assert_allclose(
                s["y"][s["known"]], expected[s["known"]], rtol=1e-6
            )
            # Verify the latest observed position actually moved back 50 ms.
            pos = s["x"][:, -1, [0, 3]]
            rng = np.random.default_rng(100 * int(stage[1]) + 1)
            rng.normal(size=(5, 48, 1))
            noise = (
                rng.normal(size=s["x"].shape)[:, -1, [0, 3]]
                * np.where(s["night"], 0.22, 0.07)[:, None]
            )
            mask = s["available"]
            np.testing.assert_allclose(pos[mask], (at_capture + noise)[mask], rtol=1e-6)

    def test_all_stage_contracts(self):
        for stage in plan.STAGES:
            s = r.read(r.ROOT / "plans" / (stage + ".json"))
            plan.validate(s)
            self.assertEqual(s["stage"], stage)
            folder = self.dir / stage
            fixtures.write(stage, folder)
            data.disjoint(
                *(data.load(f, r.digest(f), plan.task(s)) for f in folder.glob("*.npz"))
            )
