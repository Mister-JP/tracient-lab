"""Invented arrays only. No dataset access, device fallback or study run."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from lab.scene_net import SceneNet, load_model
from lab.scene_train import fit, _batches, _batch, _noise, _moving, _metrics


def example(offset=0, n=14):
    rng = np.random.default_rng(19 + offset)
    speed = rng.uniform(2, 10, n).astype(np.float32)
    speed[:2] = 0
    x = rng.normal(size=(n, 3, 6, 2)).astype(np.float32)
    x[:, 0, :, 0] = speed[:, None] * np.arange(-5, 1) / 5
    x[:, 0, :, 1] = 0.0
    kind = rng.integers(3, size=(n, 3))
    kind[:3, 1:] = 3
    x[kind == 3] = 0.0
    y = np.zeros((n, 4, 2), np.float32)
    y[:, :, 0] = speed[:, None] * [1, 2, 3, 5]
    known = np.ones((n, 4), bool)
    known[::2, -1] = False
    y[~known] = np.nan
    row = np.arange(n, dtype=np.int64)
    return dict(
        x=x,
        kind=kind,
        y=y,
        known=known,
        site=offset + row % 2,
        scene=row // 2 + offset * 100,
        row=row,
    )


class SceneForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_no_context_leakage_and_missing_slots(self):
        a = example()
        x, k, *_ = _batch(a, slice(None), "cpu")
        altered = x.clone()
        altered[:, 1:] = 1e4
        changed = k.clone()
        changed[:, 1:] = 2
        for arm in ["clean", "noise"]:
            model = SceneNet(arm)
            pred, z = model(x, k, return_latent=True)
            pred2, z2 = model(altered, changed, return_latent=True)
            self.assertTrue(torch.equal(pred, pred2))
            self.assertTrue(torch.equal(z, z2))
        model = SceneNet("scene")
        pred, z = model(x, k, return_latent=True)
        self.assertEqual(tuple(z.shape), (len(x), 64))
        self.assertTrue(torch.isfinite(pred).all())
        self.assertTrue(torch.equal(pred[:3], model(altered, k)[:3]))
        self.assertFalse(torch.equal(pred[3:], model(altered, k)[3:]))
        torch.testing.assert_close(pred, model(x[:, [0, 2, 1]], k[:, [0, 2, 1]]))
        torch.testing.assert_close(pred[:1], model(x[:1], k[:1]))
        self.assertEqual(model(x[:0], k[:0]).shape, (0, 4, 2))
        with self.assertRaisesRegex(ValueError, "absent focal"):
            model(x[:1], torch.full_like(k[:1], 3))
        with self.assertRaisesRegex(ValueError, "histories"):
            model(x[:, :, :-1], k)

    def test_physics_and_clamps(self):
        model = SceneNet("scene")
        with torch.no_grad():
            model.head.weight.zero_()
        a = example()
        x, k, y, known = _batch(a, slice(None), "cpu")
        pred = model(x, k)
        torch.testing.assert_close(pred[known], y[known], atol=1e-5, rtol=1e-6)
        pred = model(x * 1000, k)
        self.assertTrue(
            (pred.norm(dim=2) <= torch.tensor([50.0, 100.0, 150.0, 250.0]) + 1e-4).all()
        )

    def test_matched_noise_and_passes(self):
        a = example()
        batches = list(_batches(14, 9, 4, seed=41))
        rows, visits = map(np.concatenate, zip(*batches, strict=True))
        np.testing.assert_array_equal(np.sort(rows[:14]), np.arange(14))
        np.testing.assert_array_equal(np.sort(rows[14:28]), np.arange(14))
        np.testing.assert_array_equal(visits, np.arange(len(rows)) // 14)
        errors = _noise(rows, visits, 41)
        small = np.isin(rows, [3, 6])
        np.testing.assert_array_equal(
            _noise(rows[small], visits[small], 41), errors[small]
        )
        self.assertFalse(np.array_equal(_noise(rows, visits, 7), errors))
        self.assertFalse(np.array_equal(errors[rows == 6][0], errors[rows == 6][1]))
        x, k, y, mask = _batch(a, rows, "cpu", errors)
        self.assertFalse(x[k == 3].any())
        self.assertFalse(x[:, 0, -1].any())
        self.assertTrue(torch.isfinite(y).all())
        expected = a["y"][rows] - errors[:, 0, -1, None, :]
        np.testing.assert_allclose(y[mask], expected[mask.numpy()])

    def test_macro_selection_boundary_and_missing(self):
        a = example()
        a["x"][:, 0] = 0.0
        # Exact 1 m/s slope using integer coordinates, no tolerance at the boundary.
        a["x"][:, 0, 1, 0] = -2
        a["x"][:, 0, 2, 0] = -1
        a["x"][0, 0] = 0.0
        a["site"][2:] = 0
        moving = _moving(a["x"])
        self.assertEqual(moving.tolist(), [False] + [True] * 13)
        pred = np.nan_to_num(a["y"])
        pred[1, 2, 1] = 2.0
        pred[2:, 2, 1] = 2.001
        val = _metrics(pred, a, moving)
        self.assertEqual(val["score"], 0.5)
        self.assertEqual(val["sites"]["0"]["moving"]["3"]["hit2"], 0)
        self.assertEqual(val["sites"]["0"]["stationary"]["5"]["n"], 0)
        with self.assertRaisesRegex(ValueError, "no moving"):
            _metrics(pred, a, np.zeros_like(moving))

    def test_fit_reload_and_order(self):
        with TemporaryDirectory() as temp:
            a, valid = example(), example(4)
            initial, final, order = [], [], []
            for i, arm in enumerate(["scene", "noise", "clean", "small", "scene"]):
                out = Path(temp) / str(i)
                if i == 4:
                    a["y"][~a["known"]] = 1e6
                summary = fit(
                    a, valid, arm, 7, out, "cpu", steps=4, batch_size=8, epochs=2
                )
                self.assertEqual(
                    summary, json.loads((out / "summary.json").read_text())
                )
                self.assertEqual(summary["repeats"], 18)
                curve = [
                    json.loads(line)
                    for line in (out / "validation.jsonl").read_text().splitlines()
                ]
                self.assertEqual([d["step"] for d in curve], [0, 2, 4])
                best = max(curve[1:], key=lambda d: d["score"])
                self.assertEqual(summary["best_epoch"], best["epoch"])
                journal = [
                    json.loads(line)
                    for line in (out / "steps.jsonl").read_text().splitlines()
                ]
                self.assertEqual([d["unique"] for d in journal], [8, 14, 14, 14])
                for d in journal:
                    self.assertAlmostEqual(
                        sum(layer["gradient"] ** 2 for layer in d["layers"].values())
                        ** 0.5,
                        d["grad_norm"],
                        places=4,
                    )
                    self.assertGreater(d["layers"]["head"]["update"], 0.0)
                order.append([d["row_sha256"] for d in journal])
                models = [
                    load_model(out / (name + ".pt"))
                    for name in ("initial", "early", "best", "final")
                ]
                initial.append(models[0])
                final.append(models[-1])
                x, k, *_ = _batch(valid, slice(None), "cpu")
                pred = models[2](x, k).detach().numpy()
                self.assertEqual(
                    _metrics(pred, valid, _moving(valid["x"]))["score"],
                    summary["best_score"],
                )
            for model in initial[1:]:
                for p, q in zip(
                    initial[0].parameters(), model.parameters(), strict=True
                ):
                    self.assertTrue(torch.equal(p, q))
            for p, q in zip(final[0].parameters(), final[-1].parameters(), strict=True):
                self.assertTrue(torch.equal(p, q))
            self.assertTrue(all(h == order[0] for h in order))
            with self.assertRaises(FileExistsError):
                fit(a, valid, "scene", 7, out, "cpu", steps=4, batch_size=8, epochs=2)

    def test_failure_during_step_keeps_last_evidence(self):
        from unittest.mock import patch
        from lab import scene_train

        a, valid = example(), example(4)
        step = scene_train._step

        def stop(model, optimizer, batch, index, steps):
            if index == 2:
                with torch.no_grad():
                    model.head.weight.fill_(float("nan"))
            return step(model, optimizer, batch, index, steps)

        with TemporaryDirectory() as folder, patch.object(scene_train, "_step", stop):
            out = Path(folder)
            with self.assertRaises((RuntimeError, FloatingPointError)):
                fit(a, valid, "scene", 7, out, "cpu", steps=2, batch_size=8, epochs=2)
            self.assertEqual(json.loads((out / "failure.json").read_text())["step"], 2)
            self.assertEqual(len((out / "steps.jsonl").read_text().splitlines()), 1)
            load_model(out / "early.pt")
            self.assertFalse((out / "final.pt").exists())

    def test_failed_attempt_kept(self):
        with TemporaryDirectory() as temp:
            for i, bad in enumerate(("known", "x", "y", "site", "kind")):
                a = example()
                if bad == "known":
                    a[bad][0, 2] = False
                elif bad == "site":
                    a[bad][0] = 4
                elif bad == "kind":
                    a[bad][0, 0] = 3
                else:
                    a[bad][0, 0] = np.inf
                out = Path(temp) / str(i)
                with self.assertRaises(ValueError):
                    fit(
                        a,
                        example(4),
                        "clean",
                        7,
                        out,
                        "cpu",
                        steps=4,
                        batch_size=8,
                        epochs=2,
                    )
                failure = json.loads((out / "failure.json").read_text())
                self.assertEqual(failure["step"], 0)
                self.assertFalse((out / "summary.json").exists())
