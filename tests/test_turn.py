"""Invented planar paths and hand-counted outcomes. No fit or data access."""

import copy
import io
import json
import unittest

import numpy as np

from lab import turn


T = np.arange(-10, 1) / 5


def line(x):
    return np.column_stack([x, np.zeros_like(x)])


def path(formula, dt=1.0):
    return turn.model(formula(T)[None], formula(np.array([dt])), np.array([dt]))


def fixture():
    # Rows 0,1 form one pair. Row 2 revisits actor 0 with no candidate selected.
    # Row 3 takes the wrong class-compatible candidate. Rows 4 and 5 have a
    # censored future and no observation at all, respectively.
    n = 6
    start = np.array([0, 0, 3, 6, 9, 12]) * 1_000_000
    frame = start + 1_000_000
    frame[-1] = -1
    slot = np.full((n, 4), -1)
    slot[:2, :2] = [[0, 1], [1, 0]]
    slot[2, 0] = slot[4, 0] = 0
    slot[3, :2] = [0, 1]
    p = np.full((n, 4, 2), np.nan)
    p[:2, :2] = [[[5, 0], [5, 4]], [[5, 4], [5, 0]]]
    p[2, 0] = [1, 0]
    p[3, :2] = [[0, 0], [0, 1]]
    p[4, 0] = [0, 0]
    h = np.zeros((n, 11, 2))
    h[:2, :, 0] = 5 * T
    h[1, :, 1] = 4
    h[2, :, 0] = T
    v = line(np.array([5.0, 5.0, 1.0, 0.0, 0.0, 0.0]))
    x = dict(
        history=h,
        point=p,
        velocity=v,
        moving=v[:, 0] >= 1,
        scene=np.zeros(n, int),
        kind=np.zeros(n, int),
        pool=(slot >= 0).sum(1),
        slot=slot,
        start_us=start,
        frame_us=frame,
    )
    d = dict(
        choice_mixture_joint=np.array([0, 0, -1, 0, 0, -1], np.int8),
        pairs=np.array([[0, 1]]),
    )
    truth = np.array([0, 0, 0, 1, 0, -1])
    actor = np.array([0, 1, 0, 2, 3, 4])
    future = np.full((n, 4, 2), np.nan)
    future[0] = future[1] = line(5 * (1 + np.array(turn.HORIZONS)))
    future[1, :, 1] = 4
    future[2] = line(1 + np.array(turn.HORIZONS))
    future[3] = [0, 0]
    future[4, :2] = [0, 0]
    rows = np.arange(n)
    y = dict(
        status=np.array([4, 4, 4, 4, 4, 0]),
        actor=actor,
        truth=truth,
        broken=np.zeros(n, bool),
        hard=truth > 0,
        truth_slot=slot[rows, truth],
        truth_xy=p[rows, truth].copy(),
        future=future,
        known=np.isfinite(future).all(2),
    )
    return x, d, y


class Paths(unittest.TestCase):
    def test_lag_and_stop(self):
        # At contact speed 4, brake at 2 for 2s to a full stop 4m away.
        p = path(lambda t: line(6 * t - t * t))
        self.assertEqual(p["braking"][0], 2)
        np.testing.assert_allclose(p["brake"][0], line([8, 9, 9, 9]), atol=1e-12)
        np.testing.assert_array_equal(p["combined"], p["brake"])
        np.testing.assert_array_equal(p["turn"], p["gap"])
        # The cap is applied before estimating contact speed. Zero crossing
        # between 100 ms boundaries must leave exactly the stopping distance.
        p = path(lambda t: line(6.25 * t - 2.5 * t * t))
        self.assertEqual(p["braking"][0], 4)
        self.assertAlmostEqual(p["brake"][0, 0, 0] - 3.75, 1.75**2 / 8)
        self.assertEqual(p["brake"][0, 0, 0], p["brake"][0, 3, 0])

    def test_arc_clock_rotation_and_reflection(self):
        def arc(t):
            return 25 * np.column_stack([np.sin(0.2 * t), 1 - np.cos(0.2 * t)])

        p = path(arc, 0.8)
        self.assertAlmostEqual(p["yaw"][0], 0.2)
        self.assertEqual(p["braking"][0], 0)
        # Chord speed rather than arc speed and 100 ms quadrature cost < 1 cm.
        np.testing.assert_allclose(p["turn"][0, 0], arc(np.array([1.8]))[0], atol=0.01)
        np.testing.assert_array_equal(p["combined"], p["turn"])
        # Past the fade, the last two seconds have a fixed heading.
        late = p["turn"][0, -1] - p["turn"][0, -2]
        self.assertAlmostEqual(np.arctan2(late[1], late[0]), 0.2 * (0.8 + 2))
        for flip in (1, -1):
            a = 0.73
            transform = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) * [
                1,
                flip,
            ]

            def transformed(t):
                return arc(t) @ transform + [56, -20]

            q = path(transformed, 0.8)
            self.assertAlmostEqual(q["yaw"][0], 0.2 * flip)
            for name in turn.RULES[1:]:
                np.testing.assert_allclose(
                    q[name], p[name] @ transform + [56, -20], atol=1e-10
                )

    def test_joint_and_caps(self):
        # Exactly 12, 10, 8 m chords with successive 0.6 rad heading increments.
        angle = 0.6 * np.arange(3)
        delta = (
            np.column_stack([np.cos(angle), np.sin(angle)])
            * np.array([12, 10, 8])[:, None]
        )
        h = np.vstack(
            [
                np.linspace([0, 0], delta[0], 6),
                delta[0] + np.linspace([0, 0], delta[1], 6)[1:],
            ]
        )
        p = turn.model(h[None], delta.sum(0)[None], np.ones(1))
        self.assertAlmostEqual(p["yaw"][0], 0.5)
        self.assertAlmostEqual(p["braking"][0], 2)
        for name in ("turn", "brake", "gap"):
            self.assertFalse(np.allclose(p["combined"], p[name]))
        dist = np.linalg.norm(p["combined"][0, -1] - p["point"][0])
        self.assertLess(dist, 7**2 / 4)
        self.assertGreater(dist, 10)

    def test_slow_noise_and_jump(self):
        for speed in (0, 0.12):
            p = path(lambda t: line(t * speed))
            for name in ("turn", "brake", "combined", "robust"):
                np.testing.assert_allclose(p[name][0], line([speed] * 4))
        h = line(T * 6)
        h[-1, 1] = 0.9
        p = turn.model(h[None], np.array([[6.0, 0.0]]), np.ones(1))
        self.assertEqual(p["yaw"][0], 0)  # opposed signed sweeps
        self.assertLess(abs(p["robust"][0, 2, 1]), abs(p["gap"][0, 2, 1]))
        h[-2, 1] = 10
        p = turn.model(h[None], np.array([[6.0, 0.0]]), np.ones(1))
        self.assertTrue(p["jump"][0])
        for name in ("turn", "brake", "combined", "robust"):
            np.testing.assert_array_equal(p[name], p["gap"])

    def test_reversal_and_straight(self):
        p = turn.model(line(5 * T)[None], np.array([[-2.0, 0.0]]), np.ones(1))
        self.assertEqual(p["yaw"][0], 0)
        self.assertEqual(p["braking"][0], 0)
        np.testing.assert_array_equal(p["combined"], p["gap"])
        for dt in (0.8, 1.15):
            p = path(lambda t: line(t * 3), dt)
            for name in turn.RULES[1:]:
                np.testing.assert_allclose(
                    p[name][0], line(3 * (dt + np.array(turn.HORIZONS)))
                )


def select(rows, rule="combined", panel="all", seconds=3):
    return next(
        r
        for r in rows
        if r["rule"] == rule and r["slice"] == panel and r["seconds"] == seconds
    )


class Ledger(unittest.TestCase):
    def test_save_controls_and_independence(self):
        x, d, y = fixture()
        p = turn.predict(x, d)
        for name in turn.RULES:
            self.assertTrue(np.isnan(p[name][[2, 5]]).all())
        with io.BytesIO() as f:
            np.savez(f, **p)
            f.seek(0)
            with np.load(f, allow_pickle=False) as a:
                q = dict(a)
        old = {"mixture_joint__" + name: q[name].copy() for name in ("gap", "incoming")}
        turn.check_controls(p, old)
        old["mixture_joint__gap"][0, 0, 0] += 1e-10
        with self.assertRaisesRegex(ValueError, "changed control"):
            turn.check_controls(p, old)
        turn.score("A", x, d, y, q)
        # Change a later independent row and irrelevant decision arrays.
        x["history"][4] = line(T * 2)
        d["unused"] = np.array([-9])
        changed = turn.predict(x, d)
        for name in changed:
            np.testing.assert_array_equal(changed[name][:4], p[name][:4])

    def test_hand_counts_and_axes(self):
        x, d, y = fixture()
        y["future"][0, 2, 0] += 2
        y["future"][1, 2, 1] -= 2
        tables, cases = turn.score("A", x, d, y, turn.predict(x, d))
        json.dumps(tables, allow_nan=False)
        r = select(tables["forecast"])
        for field, value in dict(
            starts=6,
            returns=5,
            known=4,
            unknown=1,
            emitted=3,
            correct=2,
            wrong=1,
            unavailable=1,
            near=3,
            hit=2,
            rate=0.5,
            conditional_rate=1,
            actors=3,
            actor_rate=0.5,
            axis_n=2,
            axis_excluded=0,
            along_mae=1,
            along_bias=-1,
            across_mae=1,
            across_bias=1,
            both=2,
            neither=2,
        ).items():
            self.assertEqual(r[field], value, field)
        np.testing.assert_array_equal(
            cases["hit_combined"][:, 2], [True, True, False, False, False, False]
        )
        self.assertEqual(select(tables["forecast"], seconds=1)["axis_excluded"], 1)
        self.assertIsNone(select(tables["forecast"], panel="jump")["rate"])
        for pair in tables["pairs"]:
            self.assertEqual(pair["true_near"], 1)
            self.assertEqual(pair["both"], 1)
        np.testing.assert_array_equal(cases["pair_distance_gap"], [4])

    def test_hidden_rank_no_pairs_and_thresholds(self):
        x, d, y = fixture()
        # Preserve only the wrong link. The true contact is the fifth ranked
        # candidate, outside the shortlist, and its future is known.
        x, y = ({k: v[3:4].copy() for k, v in block.items()} for block in (x, y))
        x["slot"][0] = np.arange(4)
        x["point"][0] = [[0, 0], [0, 1], [0, 2], [0, 3]]
        x["pool"][0] = 5
        y["truth"][0] = y["truth_slot"][0] = 4
        y["truth_xy"][0] = [0, 4]
        d = dict(choice_mixture_joint=np.array([0]), pairs=np.empty((0, 2), int))
        x["history"][0, 3, 1] = 4
        p = turn.predict(x, d)
        self.assertFalse(p["jump"][0])
        tables, _ = turn.score("B", x, d, y, p)
        r = select(tables["forecast"])
        self.assertEqual((r["known"], r["wrong"], r["near"], r["hit"]), (1, 1, 1, 0))
        self.assertIsNone(r["conditional_rate"])
        self.assertEqual(tables["pairs"][0]["pairs"], 0)
        x["history"][0, 3, 1] += 0.0001
        self.assertTrue(turn.predict(x, d)["jump"][0])

    def test_pair_changes(self):
        x, d, y = fixture()
        x["velocity"][1, 1] = 1.0
        # True distance 4, incoming predicts 7 and loses a true positive.
        r = turn.score("B", x, d, y, turn.predict(x, d))[0]["pairs"][0]
        self.assertEqual((r["rule"], r["lost"], r["missed"]), ("incoming", 1, 1))
        y["future"][1, 2, 1] = 7.0
        # The same change now removes a false positive.
        r = turn.score("B", x, d, y, turn.predict(x, d))[0]["pairs"][0]
        self.assertEqual((r["false_lost"], r["false_near"], r["lost"]), (1, 0, 0))

    def test_pair_rules(self):
        for state in ("censored", "wrong", "refused", "far"):
            x, d, y = fixture()
            if state == "censored":
                y["known"][0, 2:] = False
                y["future"][0, 2:] = np.nan
            if state == "wrong":
                y["truth"][:2] = 1
                y["truth_slot"][:2] = [1, 0]
                y["truth_xy"][:2] = x["point"][:2, 1]
            if state == "refused":
                d["choice_mixture_joint"][1] = -1
            if state == "far":
                y["future"][1, 2, 1] += 0.001
            table = turn.score("A", x, d, y, turn.predict(x, d))[0]["pairs"][0]
            self.assertEqual(table["true_near"], 0)
            self.assertEqual(table["missed"], int(state in ("wrong", "refused")))
            self.assertEqual(table["unknown_near"], int(state == "censored"))
            self.assertEqual(table["wrong_id_near_positive"], int(state == "wrong"))
            self.assertEqual(table["unavailable_positive"], int(state == "refused"))
            self.assertEqual(table["false_near"], int(state == "far"))

    def test_gains_losses_and_source_weights(self):
        x, d, y = fixture()
        x["velocity"][0, 0] = 7
        y["future"][0, 2, 0] += 6
        x["velocity"][1, 0] = 3
        rows = turn.score("A", x, d, y, turn.predict(x, d))[0]["forecast"]
        r = select(rows, "incoming")
        self.assertEqual(
            (r["gained"], r["lost"], r["both"], r["neither"]), (1, 1, 0, 2)
        )
        self.assertAlmostEqual(r["actor_delta"], -1 / 6)
        y["known"][1:, 2:] = False
        y["future"][1:, 2:] = np.nan
        rows += turn.score("B", x, d, y, turn.predict(x, d))[0]["forecast"]
        total = select(turn.aggregate(rows), "incoming")
        self.assertAlmostEqual(total["actor_rate"], 1.5 / 4)
        self.assertAlmostEqual(total["pooled_rate"], 2 / 5)
        self.assertAlmostEqual(total["equal_rate"], 0.625)
        self.assertAlmostEqual(total["equal_delta"], 0.5)
        self.assertEqual(total["loo_min_delta"], 0)
        self.assertEqual(total["loo_max_delta"], 1)
        self.assertIsNone(select(turn.aggregate(rows), panel="jump")["equal_delta"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            turn.aggregate(rows + rows)

    def test_refuse_corruption(self):
        x, d, y = fixture()
        p = turn.predict(x, d)
        for data, key, index, value in (
            (x, "frame_us", 0, 799999),
            (x, "frame_us", 0, 1150001),
            (x, "point", (0, 0, 0), np.nan),
            (d, "choice_mixture_joint", 0, 1),
            (d, "choice_mixture_joint", 0, 2),
            (d, "pairs", (0, 0), 1),
            (y, "known", (0, 2), False),
            (y, "future", (4, 2, 1), 1),
            (y, "truth", 0, 1),
            (y, "actor", 1, 0),
            (p, "combined", (0, 1, 0), np.nan),
            (p, "gap", (0, 2, 0), 100),
        ):
            with self.subTest(key=key, index=index):
                old = copy.copy(data[key][index])
                data[key][index] = value
                with self.assertRaises(ValueError):
                    turn.score("A", x, d, y, p)
                data[key][index] = old


if __name__ == "__main__":
    unittest.main()
