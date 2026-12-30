"""Invented tracks on the actual bank clock, with no camera data or trained models."""

from copy import deepcopy
from random import Random
import unittest

from lab.camera_tracks import _Bank
from lab.stable_motion import StableMotion, _estimate


def point(x, y=0, kind="motor", views="6"):
    return dict(xy=[x, y], kind=kind, members=list(views))


def run(frames, reverse=False):
    bank = _Bank()
    model = StableMotion()
    for tick, items in enumerate(frames, start=300):
        for j, item in enumerate(items):
            item["members"] = [f"{v}/{tick}/{j}" for v in item["members"]]
        rows = bank.step(tick, items)["tracks"]
        if reverse:
            rows.reverse()
        frozen = deepcopy(rows)
        output = model.step(tick, rows)
        yield frozen, rows, output


def final(frames, reverse=False):
    return list(run(frames, reverse))[-1][-1]


class Motion(unittest.TestCase):
    def test_contract_and_expiry(self):
        frames = [[point(t, y=2 * t)] for t in range(6)] + [[]] * 5
        for tick, (frozen, rows, output) in enumerate(run(frames)):
            self.assertEqual(frozen, rows)
            self.assertEqual(set(output), set() if tick == 10 else {1})
            if not output:
                continue
            out = output[1]
            for arm in ("stable", "braking", "scene"):
                self.assertEqual(out[arm], rows[0]["forecasts"]["short"]["endpoints"])
                if tick >= 2:
                    self.assertEqual(set(out[arm]), {"1", "2", "3", "5"})
                    self.assertEqual(out[arm]["3"], [tick + 15, 2 * (tick + 15)])
                else:
                    self.assertEqual(out["mode"], "history")
                    self.assertIsNone(out["speed"])
            self.assertIsNone(out["lead"])

    def test_ticks(self):
        model = StableMotion()
        for invalid in (False, -1, 0.0):
            with self.assertRaises(ValueError):
                model.step(invalid, [])
        self.assertEqual(model.step(5, []), {})
        for invalid in (5, 7, 4):
            with self.assertRaises(ValueError):
                model.step(invalid, [])
        self.assertEqual(model.step(6, []), {})

    def test_reject_future_contact_and_inconsistent_age(self):
        _, rows, _ = next(run([[point(0)]]))
        model = StableMotion()
        for tick in (299, 301):
            with self.assertRaises(ValueError):
                model.step(tick, rows)
        self.assertEqual(model.step(300, rows)[1]["mode"], "history")

    def test_new_measurement_can_lose_short_coverage(self):
        frames = [[point(t)] for t in range(6)] + [[]] * 4 + [[point(10)]]
        _, rows, output = list(run(frames))[-1]
        self.assertEqual(rows[0]["state"], "observed")
        self.assertIsNone(rows[0]["forecasts"]["short"]["endpoints"])
        for arm in ("stable", "braking", "scene"):
            self.assertIsNone(output[1][arm])

    def test_stationary_and_moving_handoff(self):
        for speed in (0, 3):
            frames = []
            for t in range(9):
                view = ("6", "67", "7")[t % 3]
                x = t * speed / 5 + (0, 0.9, 1.8)[t % 3]
                frames.append([point(x, views=view)])
            steps = list(run(frames))
            early = steps[2][2][1]
            self.assertEqual(early["mode"], "unsupported")
            self.assertIsNone(early["speed"])
            self.assertEqual(early["stable"]["3"], steps[2][1][0]["xy"])
            _, rows, output = steps[-1]
            self.assertAlmostEqual(output[1]["speed"], speed)
            self.assertAlmostEqual(output[1]["stable"]["3"][0], x + speed * 3)
            self.assertNotAlmostEqual(
                rows[0]["forecasts"]["short"]["velocity_mps"][0], speed
            )

    def test_queued_noise_outlier_and_slow_nonmotor(self):
        for kind, speed in (("person", 0.3), ("bicycle", 0.4), ("motor", 1.0)):
            out = final([[point(0, -t * speed / 5, kind)] for t in range(7)])[1]
            self.assertAlmostEqual(out["speed"], speed)
            self.assertAlmostEqual(out["scene"]["3"][1], -speed * 4.2)
        for kind in ("motor", "bicycle", "person"):
            frames = [[point((-1) ** t * 0.12, kind=kind)] for t in range(11)]
            frames[7] = [point(1.7, kind=kind)]
            out = final(frames)[1]
            self.assertEqual(out["speed"], 0)
            self.assertEqual(out["braking"]["5"], [0.12, 0])

    def test_stop_and_restart_without_speed_rebound(self):
        frames = [[point(min(t, 10) + max(t - 16, 0))] for t in range(23)]
        speeds = [r[1]["speed"] for _, _, r in run(frames)]
        self.assertEqual(speeds[10:17], sorted(speeds[10:17], reverse=True))
        self.assertEqual(speeds[14:17], [0.0] * 3)
        self.assertAlmostEqual(speeds[-1], 5)

    def test_invented_jitter_preserves_a_walking_track_and_motor_stop(self):
        # Independent, zero-mean 35 cm per-axis noise on two seconds of contacts.
        rng = Random(81)
        for kind, speed in (("motor", 0), ("person", 1.5)):
            correct = 0
            for _ in range(200):
                points = [
                    (t, speed * t / 5 + rng.gauss(0, 0.35), rng.gauss(0, 0.35), ("6",))
                    for t in range(11)
                ]
                fit, mode = _estimate(points, kind)
                if speed == 0:
                    correct += mode == "still"
                else:
                    correct += mode != "still" and abs(fit.vx - speed) < 0.75
            self.assertGreater(correct, 160)

    def test_deceleration_and_stale(self):
        frames = [[point(5 * (i / 5) - (i / 5) ** 2)] for i in range(11)]
        steps = list(run(frames + [[]]))
        out = steps[-2][2][1]
        self.assertAlmostEqual(out["speed"], 2)
        self.assertAlmostEqual(out["stable"]["3"][0], 12)
        for xy in out["braking"].values():
            self.assertAlmostEqual(xy[0], 7)
        self.assertEqual(out["scene"], out["braking"])
        stale = steps[-1][2][1]
        self.assertEqual(stale["braking"], stale["stable"])
        self.assertEqual(stale["speed"], out["speed"])
        self.assertEqual(stale["mode"], out["mode"])

    def test_single_error_and_turn_are_not_braking(self):
        for frames in (
            [[point(t + (1 if t == 8 else 0))] for t in range(11)],
            [[point(min(t, 5), 0.5 * max(t - 5, 0))] for t in range(11)],
            [[point(t * t / 20)] for t in range(11)],
        ):
            out = final(frames)[1]
            self.assertEqual(out["braking"], out["stable"])

    def test_missing_contact_keeps_elapsed_time(self):
        frames = [[] if t in (3, 5, 7) else [point(t)] for t in range(11)]
        self.assertAlmostEqual(final(frames)[1]["speed"], 5)


class Scene(unittest.TestCase):
    def test_queue_only_changes_scene_after_persistence(self):
        frames = [[point(0, -t), point(0, -20)] for t in range(11)]
        steps = list(run(deepcopy(frames)))
        self.assertIsNone(steps[5][2][1]["lead"])
        out = steps[-1][2][1]
        self.assertEqual(out["lead"], 2)
        self.assertEqual(out["scene"]["3"], [0, -15])
        self.assertEqual(out["stable"]["3"], [0, -25])
        self.assertEqual(out["braking"], out["stable"])
        self.assertEqual(out, final(deepcopy(frames), reverse=True)[1])
        self.assertIsNone(steps[-1][2][2]["lead"])
        no_leader = final([[p] for p, _ in frames])[1]
        self.assertEqual(no_leader["braking"], out["braking"])
        self.assertEqual(no_leader["scene"], out["braking"])

    def test_nearest_and_replacement(self):
        frames = [[point(t), point(19), point(23)] for t in range(9)]
        frames += [[point(t), point(23)] for t in range(9, 12)]
        self.assertEqual(
            [o[1]["lead"] for _, _, o in run(frames)][-4:], [2, None, None, 3]
        )

    def test_reject_held_follower_and_held_leader(self):
        for survivor in (point(9), point(19)):
            frames = [[point(t), point(19)] for t in range(9)] + [[survivor]]
            out = final(frames)[1]
            self.assertIsNone(out["lead"])
            self.assertEqual(out["scene"], out["braking"])

    def test_crossing_neighbors_opening_or_distant(self):
        for actor in (
            lambda t: point(23, 3),
            lambda t: point(23, (t - 10) * 0.4),
            lambda t: point(23, min(t - 6, 0) * 0.4),
            lambda t: point(30 - t),
            lambda t: point(18 + 1.1 * t),
            lambda t: point(23, kind="person"),
            lambda t: point(23, kind="bicycle"),
            lambda t: point(55),
        ):
            out = final([[point(t), actor(t)] for t in range(13)])[1]
            self.assertIsNone(out["lead"])
            self.assertEqual(out["scene"], out["braking"])

    def test_moving_leader_and_vulnerable_follower(self):
        for kind in ("motor", "person", "bicycle"):
            frames = [[point(t, kind=kind), point(15 + t / 2)] for t in range(11)]
            out = final(frames)[1]
            if kind == "motor":
                self.assertEqual(out["lead"], 2)
                self.assertAlmostEqual(out["scene"]["5"][0], 27.5)
            else:
                self.assertEqual(out["scene"], out["braking"])
