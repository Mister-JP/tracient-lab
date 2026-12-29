"""Pure synthetic checks. No recordings, learned models, GPUs or labels."""

from copy import deepcopy
from itertools import islice
import json
import os
from time import perf_counter_ns
import unittest
from unittest.mock import Mock, patch

import numpy as np

from lab import camera_stream as cs, camera_tracks as ct
from lab.camera_geometry import fuse, locate
from tests.test_camera_stream import camera, NAME


def point(x, member="6/0/0", kind="motor", y=0):
    return dict(xy=[x, y], kind=kind, score=0.9, members=[member], disagreement_m=None)


def observation(request, views=("6", "7"), x=1.0):
    frame = request["frame"]
    a, b = ([point(x, f"{k}/{frame}/0")] if k in views else [] for k in ("6", "7"))
    values = {"6": a, "7": b, "fused": fuse(a, b)}
    variants = [
        dict(method=m, ground_m=g, observations=deepcopy(values))
        for m in ("bottom", "center")
        for g in cs.GROUND
    ]
    return dict(model=NAME, variants=variants, **request)


def choose(results, source="fused"):
    return next(
        r
        for r in results
        if (r["method"], r["ground_m"], r["source"]) == ("center", -2.2, source)
    )


def fake(x, contacts):
    return contacts[:, None, :] + np.array([1, 2, 3, 5])[None, :, None]


def cue(value, **changes):
    return dict(actor=1, tick=3, movement="left", valid=True, value=value) | changes


class Tracking(unittest.TestCase):
    def test_gate_kind_and_global_matching(self):
        bank = ct._Bank()
        bank.step(0, [point(0), point(4), point(0, kind="person")])
        row = bank.step(1, [point(1), point(-4), point(5, kind="bicycle")])
        self.assertEqual([a["xy"][0] for a in row["tracks"]], [-4, 1, 0, 5])
        self.assertEqual(
            [a["state"] for a in row["tracks"]],
            ["observed", "observed", "held", "observed"],
        )
        self.assertEqual(
            [a["ids"] for a in row["pairs"]],
            [[1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]],
        )
        self.assertTrue(all(p["proximity"] is None for p in row["pairs"]))
        far = ct._Bank()
        far.step(0, [point(0)])
        self.assertEqual(len(far.step(1, [point(4.0001)])["tracks"]), 2)

    def test_crossing_gap_and_expiry(self):
        bank = ct._Bank()
        for tick in range(7):
            x, y = tick, 7 - tick
            items = sorted([point(x), point(y)], key=lambda p: p["xy"][0])
            if tick == 4:
                items = [point(y)]
            a, b = bank.step(tick, items)["tracks"]
            self.assertEqual((a["xy"][0], b["xy"][0]), (x, y))
            self.assertEqual(a["state"], "held" if tick == 4 else "observed")
        self.assertEqual(a["forecasts"]["long"]["ticks"], [0, 1, 2, 3, 5, 6])
        self.assertEqual(a["forecasts"]["short"]["ticks"], [1, 2, 3, 5, 6])
        for tick in range(7, 11):
            a, b = bank.step(tick, [])["tracks"]
            self.assertEqual(a["members"], [])
            self.assertEqual(a["age_ticks"], tick - 6)
            self.assertAlmostEqual(
                a["forecasts"]["long"]["endpoints"]["5"][0], tick + 25
            )
        row = bank.step(11, [point(11)])
        self.assertEqual(row["pairs"], [])
        a, b = row["tracks"]
        self.assertEqual((a["id"], a["state"]), (1, "observed"))
        self.assertEqual(b["state"], "lost")
        self.assertIsNone(b["xy"])
        self.assertIsNone(b["forecasts"]["short"]["endpoints"])
        self.assertEqual(
            [r["id"] for r in bank.step(12, [point(12), point(-5)])["tracks"]], [1, 3]
        )

    def test_independent_fits_and_all_endpoints(self):
        bank = ct._Bank()
        for tick in range(11):
            row = bank.step(tick, [point(max(0, tick - 5), y=-2 * tick)])
            arms = row["tracks"][0]["forecasts"]
            for name, first in (("short", 2), ("long", 5)):
                self.assertEqual(arms[name]["reason"] is None, tick >= first)
        for arm, slope in (("short", 5), ("long", 2.5)):
            np.testing.assert_allclose(arms[arm]["velocity_mps"], [slope, -10])
            for h in (1, 2, 3, 5):
                np.testing.assert_allclose(
                    arms[arm]["endpoints"][str(h)], [5 + slope * h, -20 - 10 * h]
                )

    def test_handoff_projected_measurements(self):
        # Construct actual detector rows and pass both map+fuse and tracking.
        tr = ct.Tracking(fake, emit=lambda e: None)
        for request in islice(cs.schedule(), 8):
            t = request["tick"] - 300
            row = observation(request)
            for variant in row["variants"]:
                obs = variant["observations"]
                for source, seen in (("6", t <= 1), ("7", t >= 1)):
                    cam = camera(int(source))
                    det = cs._boxes(
                        [[38 + t, 20, 46 + t, 28]], [3], [0.9], cam, row["frame"]
                    )
                    obs[source], _ = locate(
                        cam, det if seen else [], variant["method"], variant["ground_m"]
                    )
                obs["fused"] = fuse(obs["6"], obs["7"])
            results = tr.step(row)
            (a,) = choose(results)["tracks"]
            self.assertEqual((a["id"], a["state"]), (1, "observed"))
            self.assertEqual(
                [m[0] for m in a["members"]], [["6"], ["6", "7"], ["7"], ["7"]][t]
            )
        self.assertEqual(choose(results, "6")["tracks"][0]["state"], "held")
        self.assertEqual(choose(results, "7")["tracks"][0]["born"], 301)
        self.assertAlmostEqual(
            a["forecasts"]["short"]["velocity_mps"][0], 9.45 / 40 * 5
        )

    def test_prefix_and_mutation(self):
        def run(n, offset):
            tr = ct.Tracking(fake, emit=lambda e: None)
            out = []
            for i, req in enumerate(islice(cs.schedule(), n)):
                result = choose(
                    tr.step(observation(req, x=i // 2 if i < 36 else offset))
                )
                del result["track_ns"], result["s6_ns"]
                out.append(result)
            return out[:36]

        self.assertEqual(run(36, 0), run(60, -50))
        bank = ct._Bank()
        for t in range(3):
            p = point(t)
            a = bank.step(t, [p])["tracks"][0]
            p["xy"][0] = 80
            a["xy"][0] = 90
            if t == 2:
                a["forecasts"]["short"]["velocity_mps"][0] = 999
        self.assertEqual(bank.step(3, [])["tracks"][0]["xy"], [3, 0])

    def test_clock_and_observation_validation(self):
        first = next(cs.schedule())
        for bad in (
            "clock",
            "frame",
            "t_us",
            "tick",
            "age_us",
            "missing",
            "duplicate",
            "nan",
            "member",
            "lost",
        ):
            row = observation(first)
            obs = row["variants"][0]["observations"]
            if bad == "missing":
                row["variants"].pop()
            elif bad == "duplicate":
                obs["6"] *= 2
            elif bad == "nan":
                obs["6"][0]["xy"][1] = np.nan
            elif bad == "member":
                obs["6"][0]["members"] = ["6/1801/0"]
            elif bad == "lost":
                obs["fused"] = []
            else:
                row[bad] = "metadata" if bad == "clock" else row[bad] + 1
            tr = ct.Tracking(fake, emit=lambda e: None)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tr.step(row)
            with self.assertRaises(ValueError):
                tr.finish()
        tr = ct.Tracking(fake, emit=lambda e: None)
        tr.step(observation(first))
        with self.assertRaises(ValueError):
            tr.step(observation(first))
        with self.assertRaises(ValueError):
            ct.Tracking(fake, emit=lambda e: None).finish()

    def test_learned_history_exact_with_recontact(self):
        for gap in (set(), {6}, {11, 12, 13, 14}, {15}):
            bank = ct._Bank()
            pred = Mock(side_effect=fake)
            for t in range(16):
                a = bank.step(t, [] if t in gap else [point(t)], predict=pred)[
                    "tracks"
                ][0]
            arm = a["forecasts"]["learned"]
            if gap in ({6}, {15}):
                pred.assert_not_called()
                self.assertEqual(
                    arm["reason"], "history" if gap == {6} else "no_contact"
                )
                continue
            pred.assert_called_once()
            x, p = pred.call_args.args
            self.assertEqual(set(x), {"frame_us", "start_us", "history"})
            self.assertEqual(x["history"].shape, (1, 11, 2))
            np.testing.assert_array_equal(x["history"][0, :, 0], range(11))
            np.testing.assert_array_equal(x["start_us"], [2_000_000])
            np.testing.assert_array_equal(x["frame_us"], [3_000_000])
            np.testing.assert_array_equal(p, [[15, 0]])
            self.assertEqual(arm["endpoints"]["3"], [18, 3])

    def test_synthetic_schedule_isolation_and_latency(self):
        events = []
        tr = ct.Tracking(fake, emit=events.append)
        times = []
        for req in cs.schedule():
            x = 50 if req["clock"] == "container" else 0
            row = observation(req, x=x)
            start = perf_counter_ns()
            rows = tr.step(row)
            times.append(perf_counter_ns() - start)
            self.assertEqual(len(rows), 18)
            self.assertEqual(
                sum(r["inferred"] for r in rows),
                int(
                    req["clock"] == "metadata" and req["tick"] - 5 * req["window"] >= 15
                ),
            )
            (a,) = choose(rows)["tracks"]
            self.assertEqual(a["born"], req["window"] * 5)
            self.assertEqual(a["xy"], [x, 0])
            self.assertEqual(
                (a["s4"]["value"], a["s5"]["value"]), ("unknown", "unknown")
            )
        tr.finish()
        json.dumps(rows, allow_nan=False)
        self.assertEqual(len(tr.banks), 36)
        self.assertTrue(all(len(b.active[0].samples) == 16 for b in tr.banks.values()))
        sub = [e for e in events if e["stage"] == "s6"]
        self.assertEqual(len(sub), 180)
        self.assertEqual(sum(e["cold"] for e in sub), 1)
        self.assertTrue(
            all(
                (e["clock"], e["method"], e["ground_m"], e["source"]) == ct.PRIMARY
                for e in sub
            )
        )
        self.assertLess(np.percentile(times, 95), 200_000_000)

    def test_cannot_fill_missing_ticks_or_mix_views(self):
        bank = ct._Bank()
        bank.step(0, [point(0)])
        for t in (0, 2, True):
            with self.assertRaises(ValueError):
                bank.step(t, [point(t)])
        row = observation(next(cs.schedule()))
        row["views"] = {
            "6": dict(index=row["frame"]),
            "7": dict(index=row["frame"] + 1),
        }
        with self.assertRaisesRegex(ValueError, "wrong camera frame"):
            ct.Tracking(fake, emit=lambda e: None).step(row)

    def test_pair_batch_and_stationarity(self):
        bank = ct._Bank()
        for t in range(16):
            # One moving actor reaches the stationary actor 3 s after the final tick.
            data = bank.step(t, [point(t), point(30), point(70)], predict=fake)
        self.assertEqual(data["inferred"], 3)
        self.assertEqual(len(data["pairs"]), 3)
        self.assertEqual(
            data["pairs"][0]["distance_3s_m"], dict(short=0, long=0, learned=15)
        )
        self.assertEqual([p["proximity"] for p in data["pairs"]], [True, False, False])
        self.assertEqual(
            data["tracks"][1]["forecasts"]["short"]["velocity_mps"], [0, 0]
        )
        self.assertTrue(
            all(
                p["decision"] == "abstain" and p["action"] is None
                for p in data["pairs"]
            )
        )

    def test_mock_release_contract(self):
        # Stand-in modules only. Never call Torch or restore weights here.
        import lab

        torch, motion = Mock(), Mock(HORIZONS=ct.HORIZONS)
        motion.forecast.side_effect = lambda model, x, p: fake(x, p)
        release = motion.Frozen.return_value
        release.synthetic = False
        release.selected = {"S6": 32}
        events = []
        with (
            patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0"),
            patch.dict("sys.modules", torch=torch),
            patch.object(lab, "motion_models", motion, create=True),
        ):
            tr = ct.Tracking.from_release("folder", "seal", emit=events.append)
            for req in islice(cs.schedule(), 32):
                tr.step(observation(req))
            motion.Frozen.assert_called_once_with("folder", "seal")
            release.load.assert_called_once_with("S6", device="mps", seed=7)
            motion.forecast.assert_called_once()
            self.assertIs(motion.forecast.call_args.args[0], release.load.return_value)
            self.assertEqual(events[0]["width"], 32)
            release.synthetic = True
            with self.assertRaisesRegex(ValueError, "synthetic training release"):
                ct.Tracking.from_release("folder", "seal", emit=events.append)
            release.load.assert_called_once()

    def test_model_failure_and_forbidden_fallback(self):
        events = []
        with patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"):
            with self.assertRaises(ValueError):
                ct.Tracking.from_release(None, None, emit=events.append)
        tr = ct.Tracking(lambda x, p: np.full((1, 4, 2), np.nan), emit=events.append)
        with self.assertRaisesRegex(ValueError, "invalid learned output"):
            for req in islice(cs.schedule(), 32):
                tr.step(observation(req))
        self.assertEqual(events[-1]["error"], "ValueError")
        with self.assertRaises(ValueError):
            tr.finish()


class Signals(unittest.TestCase):
    def test_time_validity_address_and_disagreement(self):
        for channel, yes, no in (("s4", "on", "off"), ("s5", "permitted", "veto")):
            for cues, expected in (
                ([], "missing"),
                ([{"value": yes}], "malformed"),
                ([cue(yes, tick=1)], "stale"),
                ([cue(yes, tick=4)], "clock"),
                ([cue(yes, tick=True)], "clock"),
                ([cue(yes, valid=1)], "abstain"),
                ([cue("maybe")], "abstain"),
                ([cue(yes, actor=2)], "address"),
                ([cue(yes, movement="right")], "address"),
                ([cue(yes), cue(no)], "conflict"),
            ):
                signal = ct.signals(
                    1, 3, {"s4": [cue("on")], "s5": [cue("permitted")], channel: cues}
                )
                self.assertEqual(
                    signal[channel], dict(value="unknown", reason=expected, tick=None)
                )
                self.assertEqual(signal["context"], "unknown")

    def test_prebirth_or_inapplicable_cue(self):
        for kind in ("motor", "person"):
            cues = {1: dict(s4=[cue("on", tick=2)], s5=[cue("permitted")])}
            row = ct._Bank().step(3, [point(0, kind=kind)], cues=cues)["tracks"][0]
            self.assertEqual(row["context"], "unknown")
            self.assertEqual(
                row["s4"]["reason"], "clock" if kind == "motor" else "missing"
            )

    def test_context_never_suppresses_proximity_or_issues_control(self):
        for value, status in (
            ("permitted", "indicated"),
            ("veto", "veto"),
            ("unknown", "unknown"),
        ):
            bank = ct._Bank()
            cues = {1: dict(s4=[cue("on", tick=2)], s5=[cue(value)])}
            for t in range(4):
                data = bank.step(t, [point(0), point(2)], cues=cues)
            (pair,) = data["pairs"]
            self.assertEqual(pair["context"], [status, "unknown"])
            self.assertEqual(
                pair["distance_3s_m"], dict(short=2, long=None, learned=None)
            )
            self.assertTrue(pair["proximity"])
            self.assertIsNone(pair["action"])
            self.assertEqual(pair["decision"], "abstain")
            held = bank.step(4, [], cues=cues)["tracks"][0]
            self.assertEqual(held["context"], "unknown")
        self.assertEqual(
            ct.signals(1, 3, dict(s4=[cue("off")], s5=[cue("permitted")]))["context"],
            "unknown",
        )
