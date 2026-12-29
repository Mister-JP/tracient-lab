"""Small CPU-only tests of training, held-out predictions and counterexamples."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lab import engine


CONFIG = dict(
    model="linear",
    width=8,
    layers=2,
    heads=2,
    epochs=3,
    batch=5,
    lr=0.01,
    seed=37,
    device="cpu",
)


def fixture(n=12, scale=1.0):
    # Two balanced orthogonal features in complete blocks of four.
    idx = np.arange(n)
    a = (idx % 2).astype(np.float32)
    b = ((idx // 2) % 2).astype(np.float32)
    x = np.stack((2 * a - 1, 2 * b - 1), axis=1) * np.float32(scale)
    return dict(
        x=np.stack((x, -x), axis=1),
        y=a[:, None].copy(),
        concept=a,
        nuisance=b,
        known=np.ones(n, bool),
        available=np.ones(n, bool),
    )


class EngineTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.train, self.val = fixture(), fixture(8, 0.75)

    def run_fit(self, cfg=CONFIG, task="binary", name="a"):
        out = self.root / name
        out.mkdir()
        records = []

        def collect(log):
            self.assertTrue((out / f"epoch-{log['epoch']}.pt").is_file())
            json.dumps(log, allow_nan=False)
            records.append(log)

        selected = engine.fit(self.train, self.val, task, cfg, out, collect)
        self.assertEqual(
            [log["epoch"] for log in records], list(range(1, cfg["epochs"] + 1))
        )
        self.assertEqual(selected, min(records, key=lambda r: r["val_loss"])["epoch"])
        return out / f"epoch-{selected}.pt", records

    def test_linear_validation_loss_and_epoch_selection(self):
        # Opposite labels ensure continued training can hurt validation.
        self.val["y"] = 1 - self.val["y"]
        path, logs = self.run_fit()
        self.assertEqual(path.name, "epoch-1.pt")
        self.assertLess(logs[-1]["train_loss"], logs[0]["train_loss"])
        for log in logs:
            saved = path.parent / f"epoch-{log['epoch']}.pt"
            state = torch.load(saved, weights_only=True)
            self.assertTrue(all(type(v) is torch.Tensor for v in state.values()))
            model = engine.restore(self.val, "binary", CONFIG, saved)
            p = engine.predict(model, {"x": self.val["x"]}, CONFIG)
            self.assertEqual(p.shape, (8, 1))
            self.assertEqual(p.dtype, np.float32)
            prob = np.where(self.val["y"], p, 1 - p)
            self.assertAlmostEqual(
                float(-np.log(prob).mean()), log["val_loss"], places=6
            )
            self.assertEqual(log["steps"], 3)
            self.assertGreater(log["train_cases_per_second"], 0)
            self.assertGreater(log["val_cases_per_second"], 0)

    def test_transformer_regression_and_repeat_inference(self):
        for split in (self.train, self.val):
            split["y"] = split["x"][:, 0, :].copy()
        cfg = CONFIG | dict(model="transformer", epochs=2)
        path, logs = self.run_fit(cfg, "regression")
        model = engine.restore(self.train, "regression", cfg, path)
        p = engine.predict(model, self.val, cfg)
        self.assertEqual(p.shape, (8, 2))
        np.testing.assert_allclose(
            np.mean((p - self.val["y"]) ** 2),
            min(row["val_loss"] for row in logs),
            rtol=1e-6,
        )
        layers = {"embedding", "block_0", "block_1", "head"}
        for row in logs:
            self.assertEqual(set(row["grad_norm"]), layers)
            self.assertEqual(set(row["relative_update"]), layers)
            self.assertEqual(set(row["activations"]), layers | {"input"})
            self.assertTrue(all(v > 0 for v in row["relative_update"].values()))
        report = engine.diagnose(model, self.train, self.val, "regression", cfg)
        json.dumps(report, allow_nan=False)
        self.assertEqual(set(report["layers"]), layers | {"input"})
        np.testing.assert_array_equal(p, engine.predict(model, self.val, cfg))
        with self.assertRaisesRegex(ValueError, "signature"):
            engine.restore(self.train, "regression", cfg | dict(heads=1), path)

    def test_one_step_against_logistic_gradient(self):
        cfg = CONFIG | dict(epochs=1, batch=12)
        initial = engine._build(self.train, "binary", cfg)
        p = engine.predict(initial, self.train, cfg)
        x = self.train["x"].reshape(12, -1)
        design = np.column_stack([x, np.ones(12)])
        expected = design.T @ (p - self.train["y"]) / len(p)
        start = np.r_[
            initial.head.weight.detach().numpy().flatten(),
            initial.head.bias.detach().numpy(),
        ]
        path, logs = self.run_fit(cfg)
        state = torch.load(path, weights_only=True)
        end = np.r_[state["head.weight"].numpy().flatten(), state["head.bias"].numpy()]
        self.assertAlmostEqual(
            logs[0]["grad_norm"]["head"], np.linalg.norm(expected), places=6
        )
        self.assertAlmostEqual(
            logs[0]["relative_update"]["head"],
            np.linalg.norm(end - start) / np.linalg.norm(start),
            places=6,
        )
        self.assertEqual(logs[0]["train_positive"], 6)

    def test_preprocessing_and_masked_cases(self):
        cfg = CONFIG | dict(epochs=1)
        for split in (self.train, self.val):
            split["known"][0] = False
            split["x"][0] = 100
            split["available"][1] = False
            split["x"][1] = 0
        path, logs = self.run_fit(cfg)
        self.assertEqual(logs[0]["train_cases"], 10)
        self.assertEqual(logs[0]["val_cases"], 6)
        saved = torch.load(path, weights_only=True)
        usable = self.train["x"][2:]
        np.testing.assert_allclose(saved["center"], usable.mean((0, 1)))
        np.testing.assert_allclose(saved["scale"], usable.std((0, 1)))
        for split in (self.train, self.val):
            split["x"][0] = -200
            split["y"][1] = 0
            split["concept"][:] = 0
            split["nuisance"][:] = 0
        same, records = self.run_fit(cfg, name="b")
        self.assertEqual(records[0]["val_loss"], logs[0]["val_loss"])
        self.val["x"][2:] += 3
        self.val["y"][2:] = 1 - self.val["y"][2:]
        other, _ = self.run_fit(cfg, name="c")
        for file in (same, other):
            actual = torch.load(file, weights_only=True)
            for key, value in saved.items():
                self.assertTrue(torch.equal(value, actual[key]), key)

    def test_known_rank_probe_and_mask(self):
        model = engine._build(self.train, "regression", CONFIG)
        with torch.no_grad():
            model.head.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
            model.head.bias.zero_()
        self.val["y"] = self.val["x"][:, 0, :1].copy()
        before = self.val["x"].copy()
        result = engine.diagnose(model, self.train, self.val, "regression", CONFIG)
        layer = result["layers"]["input"]
        self.assertAlmostEqual(layer["effective_rank"], 2)
        for label in ("concept", "nuisance"):
            self.assertEqual(layer[label]["accuracy"], 1)
            self.assertLess(layer[label]["shuffled_accuracy"], 1)
        head = result["layers"]["head"]
        self.assertEqual(head["effective_rank"], 1)
        self.assertEqual(head["concept"]["accuracy"], 1)
        self.assertEqual(head["nuisance"]["accuracy"], 0.5)
        mask = result["masking"]
        self.assertEqual(mask["base_loss"], 0)
        self.assertEqual(mask["target"]["mean_absolute_change"], 0.75)
        self.assertEqual(mask["sham"]["mean_absolute_change"], 0)
        self.assertEqual(mask["target_minus_sham"], 0.75**2)
        np.testing.assert_array_equal(before, self.val["x"])

    def test_bounded_sample_and_unsupported_probes(self):
        split = fixture(260)
        model = engine._build(split, "binary", CONFIG)
        result = engine.diagnose(model, split, fixture(1), "binary", CONFIG)
        self.assertEqual(result["train_cases"], 256)
        self.assertEqual(result["val_cases"], 1)
        layer = result["layers"]["input"]
        self.assertIsNone(layer["effective_rank"])
        self.assertIsNone(layer["concept"]["accuracy"])
        json.dumps(result, allow_nan=False)

    def test_interruption_and_overwrite(self):
        def stop(log):
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            engine.fit(self.train, self.val, "binary", CONFIG, self.root, stop)
        path = self.root / "epoch-1.pt"
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            engine.fit(
                self.train,
                self.val,
                "binary",
                CONFIG | dict(seed=0),
                self.root,
                self.fail,
            )
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_reject_invalid_checkpoint(self):
        path, _ = self.run_fit(CONFIG | dict(epochs=1))
        with self.assertRaisesRegex(ValueError, "signature"):
            engine.restore(self.train, "regression", CONFIG, path)
        for scale, error in [
            (None, ValueError),
            (torch.zeros(2), ValueError),
            (torch.tensor([1.0, float("nan")]), FloatingPointError),
        ]:
            state = torch.load(path, weights_only=True)
            broken = self.root / "invalid.pt"
            torch.save(state | dict(scale=scale), broken)
            with self.assertRaises(error):
                engine.restore(self.train, "binary", CONFIG, broken)

    def test_missing_device_and_bad_config(self):
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                self.run_fit(CONFIG | dict(device="cuda"))
        for i, option in enumerate(
            [
                dict(model="transformer", heads=3),
                dict(model="other"),
                dict(batch=0),
                dict(seed=-1),
                dict(epochs=0),
                dict(lr=float("nan")),
            ]
        ):
            with self.subTest(option=option), self.assertRaises(ValueError):
                self.run_fit(CONFIG | option, name=str(i))

    def test_empty_support_and_nonfinite(self):
        self.val["known"][:] = False
        with self.assertRaisesRegex(ValueError, "usable"):
            self.run_fit()
        self.val["known"][:] = True
        self.val["x"][1, 0, 0] = np.nan
        with self.assertRaisesRegex(FloatingPointError, "non-finite"):
            self.run_fit(name="b")
        self.assertFalse(list(self.root.rglob("*.pt")))
