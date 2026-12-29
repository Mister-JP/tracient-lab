"""Counterexamples for the original study requirements, including misleading successes."""

import unittest
import numpy as np
from lab import health, plan, metrics, fixtures, records as r


class Evidence(unittest.TestCase):
    def setUp(self):
        self.s = fixtures.sample("S4", "val")
        self.c = health.illustrative("binary")

    def test_no_night_and_rare_class(self):
        s = self.s
        cells = health.support(s, self.c, "val")["cells"]
        self.assertEqual(
            (cells[-1]["known_groups"], cells[-1]["status"]), (0, "UNKNOWN")
        )
        s["known"][:] = s["available"][:] = True
        s["available"][0] = False
        s["y"][:] = 0
        s["y"][0] = 1
        score = metrics.score(s, np.zeros((48, 1)), None)
        self.assertEqual(score["score"], 47 / 48)
        self.assertEqual(score["positive"]["recall"], 0)
        self.assertEqual(score["confidence"][-1]["all_known"], 47 / 48)
        self.assertTrue(
            all(
                x["status"] == "UNKNOWN"
                for x in health.support(s, self.c, "val")["cells"]
            )
        )

    def test_transfer_exposes_confidence_change_with_fixed_hits(self):
        s = fixtures.sample("S1", "transfer")
        low = np.full(s["y"].shape, 0.51)
        high = np.full(s["y"].shape, 0.9999)
        result = health.transfer(
            s, high, low, None, metrics.score(s, low, None), self.c
        )
        self.assertEqual(result["pooled"]["gain"], 0)
        a, b = result["candidate_metrics"], result["control_metrics"]
        self.assertEqual(a["score"], b["score"])
        self.assertGreater(a["confident_errors"], b["confident_errors"])
        self.assertGreater(a["brier"], b["brier"])
        self.assertIn("confidence", a)
        self.assertIn("night", b["by_light"])

    def test_confidence_at_both_tails(self):
        for dtype in (np.float32, np.float64):
            low, high = dtype(0.1), dtype(0.9)
            probs = [
                low,
                np.nextafter(low, dtype(1)),
                high,
                np.nextafter(high, dtype(0)),
            ]
            p = np.tile(np.array(probs, dtype=dtype), 30)[:, None]
            s = dict(
                site=np.array(["A"] * 120),
                known=np.ones(120, bool),
                available=np.ones(120, bool),
                night=np.zeros(120, bool),
                y=(p < 0.5).astype(float),
            )
            m = metrics.score(s, p, None)
            self.assertEqual((m["confident_calls"], m["confident_errors"]), (60, 60))
            self.assertEqual(m["confidence"][2]["calls"], 60)
            self.assertEqual(m["confidence"][2]["hits"], 0)

    def test_bootstrap_boundary_on_real_counts(self):
        c = self.c | dict(
            min_groups=2, min_class_groups=2, score_floor=0.7, gap_ceiling=0.1
        )

        def roster(role):
            i = np.arange(120)
            return dict(
                group=(i // 10).astype(str),
                site=np.repeat(c["sites"][role], 40),
                known=np.ones(120, bool),
                available=np.ones(120, bool),
                y=(i % 2)[:, None],
                night=(i // 10) % 2 == 0,
            )

        s, t, v = map(roster, ("transfer", "test", "val"))
        p = np.where(np.arange(120)[:, None] % 10 < 7, s["y"], 1 - s["y"])
        q = np.where(np.arange(120)[:, None] % 10 < 8, v["y"], 1 - v["y"])
        val = metrics.score(v, q, None)
        for bound, expected in ((0.7, "PASS"), (0.7 + 1e-12, "FAIL")):
            c["score_floor"] = bound
            self.assertEqual(health.transfer(s, p, p, None, val, c)["status"], expected)
            self.assertEqual(
                health.absolute(t, p, None, metrics.score(t, p, None), c)["status"],
                expected,
            )
        c.update(score_floor=0.7, gap_ceiling=0.1 - 1e-12)
        self.assertEqual(health.transfer(s, p, p, None, val, c)["status"], "FAIL")

    def test_seed_aliases(self):
        with self.assertRaisesRegex(ValueError, "initialization seeds"):
            plan.validate(r.read(r.ROOT / "plans/S1.json") | dict(seeds=[7, 7 + 2**32]))

    def test_repetition_is_not_independent_support(self):
        s = {k: np.repeat(v[[1]], 100, axis=0) for k, v in self.s.items()}
        s["y"][:] = 1
        support = health.support(s, self.c | dict(min_class_groups=2), "val")
        self.assertEqual(support["distinct_histories"], 1)
        self.assertEqual(support["usable_groups"], 1)
        self.assertEqual(max(v["positive_groups"] for v in support["cells"]), 1)
        self.assertEqual(support["status"], "UNKNOWN")

    def test_uneven_sites_and_shift(self):
        s = dict(
            site=np.array(["A"] * 90 + ["B"] * 10),
            known=np.ones(100, bool),
            available=np.ones(100, bool),
            y=np.ones((100, 1)),
            night=np.arange(100) % 2 == 0,
            group=np.arange(100).astype(str),
        )
        values = (s["site"] == "A")[:, None].astype(float)
        ctrl = np.ones_like(values)
        ctrl[81:90] = ctrl[98:] = 0
        c = self.c | dict(sites=dict(transfer=["A", "B"]))
        r = health.transfer(
            s, values, ctrl, None, dict(by_site={"x": dict(score=0.8)}), c
        )
        self.assertEqual(
            (r["pooled"]["score"], r["equal_site"], r["worst"]), (0.9, 0.5, 0)
        )
        self.assertAlmostEqual(r["pooled"]["gain"], 0.01)
        self.assertAlmostEqual(r["equal_site_gain"], -0.35)
        self.assertAlmostEqual(r["gap"], 0.3)
        self.assertEqual(r["status"], "UNKNOWN")
        self.assertEqual(r["leave_one_out"], {"A": 0, "B": 1})

    def test_interval_gate_and_unsupported_evidence(self):
        self.assertEqual(health.decision((0.6, 0.8), 0.6), "PASS")
        self.assertEqual(health.decision((0.6, 0.8), 0.8, False), "PASS")
        self.assertEqual(health.decision((0.6, 0.8), 0.7), "UNKNOWN")
        self.assertEqual(health.decision((0.6, 0.8), 0.5, False), "FAIL")
        self.assertEqual(health.combine(["PASS", "UNKNOWN"]), "UNKNOWN")
        self.assertEqual(health.combine(["PASS", "FAIL", "UNKNOWN"]), "FAIL")
        del self.c["evidence"]["feature_prefix"]
        with self.assertRaises(ValueError):
            health.validate(self.c, "binary")

    def test_seeded_sample_is_order_independent(self):
        s = self.s
        reverse = {k: v[::-1] for k, v in s.items()}
        ids = health.sample(s, 16)
        np.testing.assert_array_equal(
            s["case"][ids], reverse["case"][health.sample(reverse, 16)]
        )
        self.assertEqual(len(set(s["group"][ids])), 16)

    def test_draws_and_weights_are_separate(self):
        recipe = r.read(r.ROOT / "plans/S4.json") | dict(draws=[1, 2])
        plan.validate(recipe)
        jobs = list(plan.matrix(recipe, 48))
        self.assertEqual([c["draw"] for f, c in jobs if f == 1], [1] * 6)
        self.assertEqual(
            {(c["draw"], c["seed"]) for f, c in jobs if f < 1},
            {(1, 7), (1, 41), (2, 7), (2, 41)},
        )
        self.assertEqual(r._display(dict(seed=2**53 + 1))["seed"], str(2**53 + 1))
