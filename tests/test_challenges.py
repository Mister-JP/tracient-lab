"""Hand-checkable traps. Passing these verifies the tools, never the field behavior."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from lab import challenges as ch, engine, fixtures, metrics
from tests.test_engine import CONFIG


class Challenges(unittest.TestCase):
    def test_future_masked_as_current(self):
        packets = [(0, 3), (2, 4), (4, 100)]
        ch.check_prefix(lambda a, t: [x for at, x in a if at <= t], packets, 2)
        with self.assertRaisesRegex(ValueError, "future"):
            ch.check_prefix(lambda a, t: [np.mean([x for _, x in a])], packets, 2)

    def test_s1_lost_input_still_counts(self):
        s = fixtures.sample("S1", "val")
        s["available"][:] = 1
        s["available"][1] = False
        m = metrics.score(s, s["y"], None)
        self.assertEqual((m["hits"], m["known"], m["no_call"]), (44, 45, 1))

    def test_s2_competing_assignments(self):
        pairs = [("car A", "box 2"), ("car B", "box 1")]
        self.assertEqual(
            ch.check_assignment(pairs), ch.check_assignment(reversed(pairs))
        )
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            ch.check_assignment([("A", 1), ("B", 1)])

    def test_s3_motion_centre_interaction(self):
        h = ch.histories(np.array([[1.0, 0], [2, 0]]), np.array([[0.0, 0], [2.5, 0]]))

        def at_three(x):
            return x[-1] + 3 * (x[-1] - x[-2])

        np.testing.assert_allclose(
            [at_three(x)[0] for x in h.values()], [5, 5.5, 9.5, 10]
        )

    def test_s4_blocked_steady_lamp_can_mimic_flashing(self):
        # Same observed brightness, opposite true states. A third channel carries visibility.
        s = fixtures.sample("S4", "val")
        s = {k: v[[1, 2]] for k, v in s.items()}
        visible = np.arange(8) % 2
        s["x"][:] = 0
        s["x"][0, :, 0] = 1 * visible
        s["x"][1, :, 0] = visible * 1
        s["x"][0, :, 2] = visible
        s["x"][1, :, 2] = 1
        s["y"][:, 0] = [0, 1]
        model = engine._build(s, "binary", CONFIG)
        with torch.no_grad():
            model.head.weight[:, 2::5] = 0
        pred = engine.predict(model, s, CONFIG)
        self.assertEqual(metrics.score(s, pred, None)["hits"], 1)
        self.assertFalse(np.array_equal(s["x"][0], s["x"][1]))

    def test_s5_adjacent_signal_reverses_at_transfer_site(self):
        a, b = fixtures.sample("S5", "train"), fixtures.sample("S5", "val")
        for s in (a, b):
            s["x"][:] = 0
            s["x"][:, :, 0] = s["y"]
            s["x"][:, :, 1] = s["y"] if s is a else 1 - s["y"]
            s["x"][~s["available"]] = 0
        model = engine._build(a, "binary", CONFIG)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.weight[0, 1] = 8
            model.head.bias.fill_(-4)
        for s, expected in ((a, 1), (b, 0)):
            self.assertEqual(
                metrics.score(s, engine.predict(model, s, CONFIG), None)["conditional"],
                expected,
            )
        d = engine.diagnose(model, a, b, "binary", CONFIG)["masking"]
        self.assertEqual(d["target"]["mean_absolute_change"], 0)
        self.assertGreater(d["sham"]["mean_absolute_change"], 0.1)

    def test_s6_hindsight_does_not_count_as_ranked_success(self):
        paths = np.array([[1, 0], [9, 0]])
        y = np.array([0, 0])
        before, after = [
            ch.ranking(paths, p, y, 1)
            for p in (np.array([0.1, 0.9]), np.array([0.9, 0.1]))
        ]
        self.assertEqual((before["first"], after["first"]), (False, True))
        self.assertTrue(before["any"] and after["any"])

    def test_s7_alert_credit_requires_temporal_overlap(self):
        # Point actors meet at the origin on the same two paths only when aligned.
        t = np.arange(-2, 3)
        a = np.column_stack([t, 0 * t])
        b = np.column_stack([0 * t, t])
        delayed = np.column_stack([0 * t, t - 1])
        self.assertTrue(np.any(np.all(a == b, axis=1)))
        self.assertFalse(np.any(np.all(a == delayed, axis=1)))
        self.assertTrue(np.all(a[2] == delayed[3]))
        m = ch.warnings(
            {"A": (0, 2), "B": (7, 9)},
            [("A", 1), ("A", 2), ("B", 1), ("B", 10), (None, 9)],
        )
        self.assertEqual((m["hits"], m["misses"]), (1, 1))
        self.assertEqual(
            [m[k] for k in ("duplicate", "early", "late", "unmatched")], [1] * 4
        )

    def test_observation_does_not_change_fit(self):
        train, val = fixtures.sample("S1", "train"), fixtures.sample("S1", "val")
        cfg = CONFIG | dict(epochs=2, batch=32, model="transformer")

        def observe(model):
            engine.diagnose(model, train, val, "binary", cfg)

        scores = []
        for before in (None, observe):
            with TemporaryDirectory() as d:
                epoch = engine.fit(
                    train, val, "binary", cfg, d, lambda log: None, before=before
                )
                model = engine.restore(
                    train, "binary", cfg, Path(d) / f"epoch-{epoch}.pt"
                )
                scores.append((epoch, engine.predict(model, val, cfg)))
        self.assertEqual(scores[0][0], scores[1][0])
        np.testing.assert_array_equal(scores[0][1], scores[1][1])
