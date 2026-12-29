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
from lab import data, device, experiment, fixtures, plan, records as r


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
        fixtures.write("S4", self.inputs)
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
            fit=lock, test=r.digest(self.test), custodian="outside", release=True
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
                [c.args[0].name for c in load.call_args_list], ["train.npz", "val.npz"]
            )
        self.assertEqual(state["status"], "complete")
        self.assertEqual(set(state["health"]), {"train", "val"})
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

    def test_abort_keeps_epoch_and_window(self):
        with patch(
            "lab.engine._train", side_effect=[{"train_loss": 0}, KeyboardInterrupt()]
        ):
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
