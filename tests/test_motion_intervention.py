"""Invented positions only. Slow replay is independent of the prefix cache."""

from copy import deepcopy
from math import dist
from random import Random
import unittest

from lab.camera_tracks import _Bank
from lab.motion_intervention import response, substitute
from lab.stable_motion import StableMotion


def point(x, y=0.0, view="a", kind="motor"):
    return dict(xy=[float(x), float(y)], members=[f"{v}/0/0" for v in view], kind=kind)


def record(frames, start=100):
    bank = _Bank()
    return [(t, bank.step(t, items)["tracks"]) for t, items in enumerate(frames, start)]


def live(frames):
    model = StableMotion()
    answers = []
    for tick, rows in record(frames):
        outputs = model.step(tick, rows)
        for r in rows:
            if r["state"] == "lost":
                continue
            base = outputs[r["id"]]
            args = model._history[r["id"]], r, base
            before = deepcopy(args)
            candidate = response(*args)
            assert before == args
            assert (candidate is None) == (base["scene"] is None)
            if r["id"] == 1:
                answers.append((base, candidate))
    return answers


def observations(tape, ident=1):
    return {
        t: r["xy"]
        for t, rows in tape
        for r in rows
        if r["id"] == ident and r["state"] == "observed"
    }


def slow(tape, ident, ref):
    """Uncached, all actors at every tick. Independently rebuild short priors."""
    camera = observations(tape, ident)
    issue = tape[-1][0]
    offset = [a - b for a, b in zip(ref[issue], camera[issue])]
    answer = {}
    for arm in "ABCD":
        model = StableMotion()
        measured = {}
        for t, raw in tape:
            rows = [r.copy() if r["id"] == ident else r for r in raw]
            for r in rows:
                if r["id"] != ident:
                    continue
                prior = None
                if measured:
                    last = max(measured)
                    stamps = [s for s in measured if last - s <= 5]
                    center = sum(stamps) / len(stamps)
                    prior = list(measured[last])
                    if len(stamps) >= 3:
                        for axis in (0, 1):
                            cov = sum(
                                (u - center) * (measured[u][axis] - prior[axis])
                                for u in stamps
                            )
                            var = sum((u - center) ** 2 for u in stamps)
                            prior[axis] += cov / (var / 5) * ((t - last) / 5)
                r["prior_xy"] = prior
                if t not in camera:
                    r["xy"] = prior
                    continue
                xy = camera[t] if arm in "AB" else ref[t]
                if arm in "BC":
                    sign = 1 if arm == "B" else -1
                    xy = [a + sign * b for a, b in zip(xy, offset)]
                    if t == issue:
                        xy = ref[t] if arm == "B" else camera[t]
                measured[t] = r["xy"] = xy
                r["residual_m"] = dist(prior, xy) if prior else None
            output = model.step(t, rows)
        answer[arm] = output[ident]
    return answer


class Response(unittest.TestCase):
    def test_ramp_recovery_regression_and_prefix(self):
        prefix = [[point((t / 5) ** 2)] for t in range(6)]
        # One launch, then either constant terminal speed or slower progress.
        for target in (7, 4):
            future = [[point(1 + (target - 1) * t / 15)] for t in range(1, 16)]
            self.assertEqual(live(prefix + future)[:6], live(prefix))
        base, candidate = live(prefix)[-1]
        self.assertEqual(set(candidate), {"1", "2", "3", "5"})
        for h, xy in candidate.items():
            self.assertAlmostEqual(xy[0], 1 + 2 * int(h))
        for target, expect in ((7, (False, True)), (4, (True, False))):
            got = tuple(
                dist(path["3"], [target, 0]) <= 2 for path in (base["scene"], candidate)
            )
            self.assertEqual(got, expect)

    def test_only_one_outlier_is_never_a_ramp(self):
        for speed in (0, 3):
            for bad in range(6):
                for jump in (-0.8, -0.3, 0.3, 0.8):
                    frames = [
                        [point(t * speed / 5 + (jump if t == bad else 0))]
                        for t in range(6)
                    ]
                    base, candidate = live(frames)[-1]
                    self.assertEqual(candidate, base["scene"])

    def test_smooth_camera_drift_is_confounded_with_true_acceleration(self):
        # True motion 1 m/s, camera bias 0 at both ends and -24 cm inside.
        # Its terminal estimate 2 m/s loses a hit that the control retained.
        frames = [[point((t / 5) ** 2)] for t in range(6)]
        base, candidate = live(frames)[-1]
        self.assertEqual(dist(base["scene"]["3"], [4, 0]), 0)
        self.assertGreater(dist(candidate["3"], [4, 0]), 2)

    def test_alternating_jitter_does_not_hide_a_true_launch(self):
        for amplitude in (0.01, 0.02, 0.03, 0.05):
            frames = [
                [point((t / 5) ** 2 + (amplitude * (-1) ** t if 0 < t < 5 else 0))]
                for t in range(6)
            ]
            base, candidate = live(frames)[-1]
            self.assertGreater(dist(base["scene"]["3"], [7, 0]), 2)
            self.assertLessEqual(dist(candidate["3"], [7, 0]), 2)

    def test_early_slowdown_and_negative_direction(self):
        frames = [[point(7, -t + (t / 5) ** 2)] for t in range(6)]
        base, candidate = live(frames)[-1]
        self.assertAlmostEqual(base["scene"]["3"][1], -16)
        self.assertAlmostEqual(candidate["3"][1], -13)
        self.assertAlmostEqual(candidate["3"][0], 7)

    def test_fallbacks_do_not_create_new_coverage(self):
        for frames in (
            [[point(t)] for t in range(6)] + [[]] * 5,
            [[point((t / 5) ** 2)] for t in range(6)] + [[]],
            [[point((t / 5) ** 2)] if t != 3 else [] for t in range(6)],
            [[point((t / 5) ** 2, view="b" if t == 3 else "a")] for t in range(6)],
            [[point((t / 5) ** 2, kind="bicycle")] for t in range(6)],
            [[point((t / 5) ** 2, kind="person")] for t in range(6)],
            [[point(t)] for t in range(6)] + [[]] * 4 + [[point(10)]],
            [[point(0.12 * (-1) ** t)] for t in range(11)],
            [[point(t + (0.8 if t == 5 else 0))] for t in range(6)],
            [[point(min(t, 3), max(t - 3, 0))] for t in range(6)],
        ):
            base, candidate = live(frames)[-1]
            self.assertEqual(candidate, base["scene"])

    def test_braking_and_leader_veto(self):
        base, candidate = live([[point(t - (t / 5) ** 2)] for t in range(11)])[-1]
        self.assertNotEqual(base["braking"], base["stable"])
        self.assertEqual(candidate, base["scene"])
        base, candidate = live([[point((t / 5) ** 2), point(13)] for t in range(11)])[
            -1
        ]
        self.assertEqual(base["lead"], 2)
        self.assertEqual(candidate, base["scene"])


class Substitute(unittest.TestCase):
    def compare(self, tape, reference, ident=1):
        original = deepcopy((tape, reference))
        got = substitute(tape, ident, reference)
        self.assertEqual((tape, reference), original)
        self.assertEqual(got, slow(tape, ident, reference))
        return got

    def test_factorial_known_answer_and_no_future(self):
        frames = [[point(t, -2)] for t in range(11)]
        tape = record(frames)
        ref = {100 + t: [2 * t + 3, 1] for t in range(11)}
        got = self.compare(tape, ref)
        self.assertEqual(
            [got[k]["scene"]["3"] for k in "ABCD"],
            [[25, -2], [38, 1], [40, -2], [53, 1]],
        )
        future = record(frames + [[point(11, 1)]])
        self.assertEqual(substitute(future[:-1], 1, ref), got)
        with self.assertRaises(ValueError):
            substitute(tape, 1, {**ref, 111: [0, 0]})

    def test_recompute_leader_gap_streak_and_history(self):
        tape = record([[point(t), point(20, 2)] for t in range(11)])
        ref = {t: [x, 2] for t, (x, _) in observations(tape).items()}
        got = self.compare(tape, ref)
        self.assertEqual([got[k]["lead"] for k in "ABCD"], [None, 2, None, 2])
        self.assertEqual(got["B"]["scene"]["3"], [15, 2])
        # Same current coordinates and no change to IDs. Erase the first
        # of three required contacts and the leader must disappear.
        tape = record(
            [[point(t)] + ([] if t == 8 else [point(20, 2)]) for t in range(11)]
        )
        self.assertIsNone(self.compare(tape, ref)["B"]["lead"])

    def test_reference_changes_brake_and_residual(self):
        tape = record([[point(t)] for t in range(11)])
        ref = {t + 100: [t - (t / 5) ** 2, 0] for t in range(11)}
        got = self.compare(tape, ref)
        self.assertNotEqual(got["D"]["braking"], got["D"]["stable"])
        self.assertAlmostEqual(got["D"]["scene"]["3"][0], 7)
        # Corrected residual exceeds the leader reliability bound.
        tape = record([[point(t), point(20)] for t in range(11)])
        ref = observations(tape)
        ref[110] = [11.5, 0]
        got = self.compare(tape, ref)
        self.assertEqual(got["A"]["lead"], 2)
        self.assertIsNone(got["D"]["lead"])

    def test_sparse_views_late_birth_and_lost_neighbors(self):
        rng = Random(17)
        frames = []
        for t in range(50):
            items = [point(t, 8), point(t * 0.25, 15, kind="person")]
            if t < 12:
                items.append(point(50, -7))
            if t >= 4 and t not in (7, 8, 12, 16, 20, 37, 46):
                items.append(
                    point(
                        0.65 * t + rng.uniform(-0.1, 0.1),
                        0,
                        rng.choice(("a", "ab", "b")),
                    )
                )
            frames.append(items)
        tape = record(frames)
        ref = {t: [x * 1.2, y + 2.7] for t, (x, y) in observations(tape, 4).items()}
        self.compare(tape, ref, 4)
        self.compare(tape, observations(tape, 2), 2)
        self.compare(
            record([[], [], [point(0)], [point(1)], [point(2)]]),
            {102: [0, 0], 103: [1, 0], 104: [2, 0]},
        )

    def test_cached_crossing_heading_changes_when_same_list_is_edited(self):
        # Last three frames agree exactly. Only the crossing track retains
        # a heading, so only the initially stationary motor counts as a leader.
        tape = record([[point(t), point(26, min(t - 6, 0) * 0.4)] for t in range(20)])
        ref = observations(tape)
        self.assertIsNone(self.compare(tape, ref)["A"]["lead"])
        stationary = record([[point(t), point(26)] for t in range(20)])
        self.assertEqual(tape[-3:], stationary[-3:])
        tape[:-3] = stationary[:-3]
        self.assertEqual(self.compare(tape, ref)["A"]["lead"], 2)

    def test_randomized_all_arm_slow_equivalence(self):
        rng = Random(306)
        for n in (3, 6, 13, 19, 31, 60):
            frames = []
            for i in range(n):
                items = []
                if i == 0 or i >= n - 3 or i % 7 not in (1, 2):
                    items.append(
                        point(
                            0.7 * i + rng.uniform(-0.1, 0.1), 0, rng.choice(("a", "ab"))
                        )
                    )
                items.append(point(n + 5 - 0.1 * i, 0.7))
                if i % 6:
                    items.append(point(n + 14, 0))
                frames.append(items)
            tape = record(frames)
            ref = {
                t: [x + rng.uniform(-0.4, 0.4), y + 0.8]
                for t, (x, y) in observations(tape).items()
            }
            self.compare(tape, ref)

    def test_invalid_inputs_are_not_silently_imputed(self):
        tape = record([[point(t)] if t != 3 else [] for t in range(8)])
        ref = observations(tape)
        for wrong in (
            None,
            {},
            {**ref, 103: [0, 0]},
            {**ref, 101: [1]},
            {**ref, 101: [1, 2, 3]},
            {**ref, 101: [True, 0]},
            {**ref, 101: {0, 1}},
            {**ref, 101: [1e308, -1e308]},
            {**ref, 101: [float("nan"), 1]},
            {**ref, 101: [0, float("inf")]},
            {**ref, "107": [7, 0]},
        ):
            with self.assertRaises(ValueError):
                substitute(tape, 1, wrong)
        for wrong in (
            [],
            tape[1:],
            tape[:2] + tape[3:],
            tape[:4],
            tape[:-1] + [(107, tape[-1][1] * 2)],
            tape[:2] + [(102, [])] + tape[3:],
        ):
            with self.assertRaises(ValueError):
                substitute(wrong, 1, ref)
        with self.assertRaises(ValueError):
            substitute(tape, True, ref)
        with self.assertRaises(ValueError):
            substitute(tape, 2, ref)
        for key, value in (
            ("age_ticks", 0.0),
            ("residual_m", float("nan")),
            ("members", []),
            ("kind", "bicycle"),
            ("last", 300),
        ):
            changed = deepcopy(tape)
            changed[-1][1][0][key] = value
            with self.assertRaises(ValueError):
                substitute(changed, 1, ref)


def profile():
    """Standalone synthetic timing, deliberately outside the test suite."""
    from statistics import median
    from time import perf_counter
    from lab.motion_intervention import _background

    tape = record(
        [[point((j % 6) * 30 + t, (j // 6) * 5) for j in range(30)] for t in range(50)]
    )
    cold, warm, full = [], [], []
    for ident in range(1, 9):
        ref = {t: [x + 3, y - 1] for t, (x, y) in observations(tape, ident).items()}
        _background.cache_clear()
        for fn, samples in ((substitute, cold), (substitute, warm), (slow, full)):
            before = perf_counter()
            got = fn(tape, ident, ref)
            samples.append(1000 * (perf_counter() - before))
            if samples is cold:
                expected = got
            else:
                assert got == expected
    for label, samples in (("cold", cold), ("warm", warm), ("full", full)):
        print(
            label,
            "n",
            len(samples),
            "median ms",
            round(median(samples), 3),
            "min",
            round(min(samples), 3),
            "max",
            round(max(samples), 3),
        )
