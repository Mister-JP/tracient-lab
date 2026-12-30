"""Invented inputs only. No files, clocks, hardware or learned weights."""

from dataclasses import replace
from sys import float_info
import unittest
from unittest.mock import Mock, patch

import numpy as np

from lab import camera_tracks as tracks
from lab.camera_admission import Arrival, Projection, replay
from lab.camera_geometry import fuse
from lab.camera_service import PERIOD


def frame(tick, *positions, age_ns=0):
    def view(camera):
        return [
            dict(kind="motor", xy=[x, 0], members=[f"{camera}/{tick}/{i}"],
                 disagreement_m=None, score=0.9)
            for i, x in enumerate(positions)
        ]

    return Projection(tick, tick, fuse(view(6), view(7)), age_ns)


def job(p, duration=0):
    return Arrival(p.tick, duration, lambda: p)


def run(jobs, **kwargs):
    return list(replay(jobs, ticks=range(len(jobs)), source="fused", **kwargs))


def cues(tick):
    def signal(value):
        return dict(actor=1, tick=tick, movement="left", valid=True, value=value)

    return {1: dict(s4=[signal("on")], s5=[signal("permitted")])}


def forecast(x, contacts):
    return contacts[:, None, :] + np.arange(4)[None, :, None]


class Admission(unittest.TestCase):
    def test_idle_parity_all_arms_cues_pairs_and_deadline_equality(self):
        bank = tracks._Bank()
        data = [replace(frame(t, t, 30), cues=cues(t)) for t in range(17)]
        actual = run([job(p, PERIOD) for p in data], predict=forecast)
        for p, record in zip(data, actual, strict=True):
            expected = bank.step(p.tick, p.observations, cues=p.cues, predict=forecast)
            self.assertEqual(record["result"], expected)
            self.assertEqual(record["finish_ns"], (p.tick + 1) * PERIOD)
            self.assertEqual(record["outcome"], "completed")
            self.assertEqual(record["evidence"][1]["eligible"], dict(
                short=p.tick >= 2, long=p.tick >= 5, learned=p.tick >= 15
            ))
        self.assertEqual(expected["inferred"], 2)
        self.assertEqual(expected["pairs"][0]["context"], ["indicated", "unknown"])
        self.assertIsNone(expected["pairs"][0]["action"])

    def test_offline_filter_invents_third_contact(self):
        data = [frame(t, t) for t in range(3)]
        offline = tracks._Bank()
        for p in data:
            raw = offline.step(p.tick, p.observations)
        fit = raw["tracks"][0]["forecasts"]["short"]
        self.assertEqual(fit["ticks"], [0, 1, 2])
        self.assertEqual(fit["endpoints"]["3"], [17, 0])
        late, drop, done = run([job(data[0], 201_000_000), job(data[1]), job(data[2])])
        self.assertEqual([late["outcome"], drop["outcome"]], ["late", "dropped"])
        self.assertIsNone(drop["result"])
        self.assertIsNone(drop["finish_ns"])
        self.assertEqual(drop["evidence"], {})
        fit = done["result"]["tracks"][0]["forecasts"]["short"]
        self.assertEqual((fit["ticks"], fit["reason"]), ([0, 2], "history"))
        self.assertIsNone(fit["endpoints"])
        self.assertFalse(any(done["evidence"][1]["eligible"].values()))

    def test_drop_mutation_and_poison_leave_all_later_outputs_identical(self):
        jobs = [job(frame(t, t, 30)) for t in range(24)]
        jobs[5] = replace(jobs[5], service_ns=PERIOD + 1)
        expected = run(jobs, predict=forecast)
        jobs[6] = job(replace(frame(6, -90, 900, 1000), cues=cues(6)))
        self.assertEqual(run(jobs, predict=forecast), expected)
        poison = Mock(side_effect=AssertionError("dropped payload"))
        jobs[6] = Arrival(6, 0, poison)
        pred = Mock(side_effect=forecast)
        self.assertEqual(run(jobs, predict=pred), expected)
        poison.assert_not_called()
        self.assertEqual(pred.call_count, 2)  # Gap leaves learned history at 22.
        self.assertFalse(expected[21]["evidence"][1]["eligible"]["learned"])
        self.assertTrue(expected[22]["evidence"][1]["eligible"]["learned"])
        self.assertEqual([r["id"] for r in expected[7]["result"]["tracks"]], [1, 2])
        self.assertTrue(expected[7]["evidence"][1]["eligible"]["short"])
        jobs[6] = Arrival(6, 90 * PERIOD, poison)
        self.assertEqual(run(jobs, predict=forecast)[7:], expected[7:])
        poison.assert_not_called()

    def test_consecutive_drops_expire_and_window_restarts_idle(self):
        jobs = [job(frame(t, 0), 6 * PERIOD) for t in range(7)]
        records = run(jobs)
        self.assertEqual([r["outcome"] for r in records],
                         ["late"] + ["dropped"] * 5 + ["late"])
        self.assertEqual(records[-1]["finish_ns"], 12 * PERIOD)
        self.assertEqual(records[-1]["result"]["tracks"][0]["id"], 2)
        fresh, = replay([job(frame(7, 0))], ticks=range(7, 8), source="fused")
        self.assertEqual(fresh["finish_ns"], 7 * PERIOD)
        self.assertEqual(fresh["result"]["tracks"][0]["id"], 1)
        self.assertFalse(any(fresh["evidence"][1]["eligible"].values()))

    def test_late_fit_and_empty_contact_are_never_eligible(self):
        jobs = [job(frame(0, 0)), job(frame(1, 1)),
                job(frame(2, 2, age_ns=7), PERIOD + 1), job(frame(3, 3)),
                job(frame(4), 8), job(frame(5, 5))]
        rows = run(jobs)
        self.assertEqual(rows[2]["measured_ns"], 2 * PERIOD - 7)
        self.assertEqual(rows[2]["evidence"][1]["age_ns"], PERIOD + 8)
        self.assertEqual(rows[4]["evidence"][1]["age_ns"], 2 * PERIOD + 15)
        self.assertEqual(rows[4]["result"]["tracks"][0]["state"], "held")
        for i in (2, 4):
            fit = rows[i]["result"]["tracks"][0]["forecasts"]["short"]
            self.assertIsNotNone(fit["endpoints"])
            self.assertFalse(rows[i]["evidence"][1]["eligible"]["short"])
        self.assertEqual(rows[5]["result"]["tracks"][0]["forecasts"]["short"]["ticks"],
                         [0, 1, 2, 5])
        self.assertTrue(rows[5]["evidence"][1]["eligible"]["short"])

    def test_interleaved_streams_and_prefix(self):
        jobs = [job(frame(t, t)) for t in range(4)]
        one = replay(jobs, ticks=range(4), source="fused")
        first = next(one)
        self.assertEqual(run([job(frame(0, 50), PERIOD * 3)])[0]["outcome"], "late")
        self.assertEqual([first, *one], run(jobs))
        self.assertEqual(run(jobs[:3]), run(jobs[:3] + [job(frame(3, -100))])[:3])

    def test_single_views_and_lost_track_keep_original_measurement_age(self):
        for source in ("6", "7"):
            p = frame(1, 0, age_ns=50)
            p.observations[0].update(members=[f"{source}/1/0"], disagreement_m=None)
            jobs = [job(p)] + [job(frame(t)) for t in range(2, 8)]
            rows = list(replay(jobs, ticks=range(1, 8), source=source))
            self.assertEqual(rows[5]["result"]["tracks"][0]["state"], "lost")
            self.assertEqual(rows[5]["evidence"][1]["age_ns"], 5 * PERIOD + 50)
            self.assertEqual(rows[6]["evidence"], {})
            with self.assertRaises(ValueError):
                list(replay(jobs, ticks=range(1, 8), source="7" if source == "6" else "6"))

    def test_invalid_metadata_overflow_and_predictor_abort_window(self):
        for fields in (dict(members=["6/0/100"]), dict(members=["6/0/0"]),
                       dict(disagreement_m=-1), dict(score=True), dict(xy=[True, 0])):
            p = frame(0, 0)
            p.observations[0].update(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                run([job(p)])
        jobs = []
        for t in range(3):
            p = frame(t, 0, 10)
            for item, x in zip(p.observations, (1e308, -1e308), strict=True):
                item["xy"][0] = x
            jobs.append(job(p))
        with self.assertRaisesRegex(ValueError, "invalid pair distance"):
            run(jobs)
        with self.assertRaisesRegex(ValueError, "invalid learned output"):
            run([job(frame(t, 0)) for t in range(16)],
                predict=lambda x, p: np.full((1, 4, 2), np.nan))

    def test_integer_fit_cannot_overflow_behind_a_finite_pair_or_singleton(self):
        # These integers match as identical doubles but differ during fitting.
        # The unguarded pair overflows only at 5 s, the singleton at all horizons.
        maximum = int(float_info.max)
        for power, pair in ((966, True), (968, False)):
            projections = []
            for t in range(3):
                p = frame(t, 0, 10) if pair else frame(t, 0)
                p.observations[0]["xy"][0] = maximum - (2 - t) * (1 << power)
                if pair:
                    p.observations[1].update(kind="person", xy=[0, 0])
                projections.append(p)
            with self.subTest(power=power), self.assertRaises(ValueError):
                run(list(map(job, projections)))
            for p in projections:
                p.observations[0]["xy"][0] = float(p.observations[0]["xy"][0])
            row = run(list(map(job, projections)))[-1]
            self.assertTrue(row["evidence"][1]["eligible"]["short"])
            points = row["result"]["tracks"][0]["forecasts"]["short"]["endpoints"]
            self.assertEqual(list(points.values()), [[float_info.max, 0]] * 4)

    def test_exact_conversion_at_integer_boundaries(self):
        jobs = [job(frame(t, 0)) for t in range(16)]
        for v in (2**53 + 1, -(2**53 + 1), 2**64 - 1, 1 << 1024):
            p = frame(0, 0)
            p.observations[0]["xy"][1] = v
            with self.subTest(v=v), self.assertRaises(ValueError):
                run([job(p)])
            if v < 2**64:
                output = np.full((1, 4, 2), v, dtype=np.int64 if v < 0 else np.uint64)
                with self.subTest(v=v), self.assertRaisesRegex(ValueError, "learned"):
                    run(jobs, predict=Mock(return_value=output))
        for v in (2**53, 2**53 + 2, -(2**63), 2**63):
            p = frame(0, 0)
            p.observations[0]["xy"][1] = v
            self.assertEqual(run([job(p)])[0]["result"]["tracks"][0]["xy"], [0, v])
            output = np.full((1, 4, 2), v, dtype=np.int64 if v < 0 else np.uint64)
            track = run(jobs, predict=Mock(return_value=output))[-1]["result"]["tracks"][0]
            self.assertEqual(track["forecasts"]["learned"]["endpoints"]["5"], [v, v])

    def test_corrupt_bank_result_aborts_before_yield(self):
        step = tracks._Bank.step
        jobs = [job(frame(t, t)) for t in range(16)]

        def corrupt(bank, tick, *args, **kwargs):
            result = step(bank, tick, *args, **kwargs)
            if tick == 15:
                target = result["tracks"][0]
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = bad
            return result

        late = job(frame(15, 15), PERIOD + 1)
        for last, path, bad in (
            (jobs[-1], ("xy", 0), np.inf),
            (jobs[-1], ("prior_xy", 1), -np.inf),
            (jobs[-1], ("residual_m",), np.nan),
            (jobs[-1], ("forecasts", "short", "velocity_mps", 1), np.inf),
            (jobs[-1], ("forecasts", "short", "endpoints", "5", 0), np.inf),
            (job(frame(15)), ("forecasts", "long", "endpoints", "2", 1), np.nan),
            (late, ("forecasts", "learned", "endpoints", "1", 0), -np.inf),
            (jobs[-1], ("forecasts", "long", "endpoints", "3"), [0]),
            (None, ("forecasts", "short", "endpoints", "5", 1), np.inf),
        ):
            with self.subTest(path=path), patch.object(tracks._Bank, "step", corrupt):
                stream = jobs[:-1] + [last] if last else jobs.copy()
                if last is None:  # Tick 15 is a dropped gap.
                    stream[14] = replace(stream[14], service_ns=PERIOD + 1)
                rows = replay(stream, ticks=range(16), source="fused", predict=forecast)
                for _ in range(15):
                    next(rows)
                with self.assertRaises(ValueError):
                    next(rows)
                with self.assertRaises(StopIteration):
                    next(rows)

    def test_masked_forecast_aborts_before_emitting_eligible_row(self):
        jobs = [job(frame(t, 0)) for t in range(17)]
        data = np.full((1, 4, 2), 37.0)
        partial = np.zeros(data.shape, dtype=bool)
        partial[0, 2, 1] = True
        for mask in (True, partial, False):
            with self.subTest(mask=mask):
                predict = Mock(return_value=np.ma.array(data, mask=mask))
                rows = replay(jobs, ticks=range(17), source="fused", predict=predict)
                for tick in range(15):
                    self.assertEqual(next(rows)["tick"], tick)
                predict.assert_not_called()
                with self.assertRaisesRegex(ValueError, "invalid learned output"):
                    next(rows)
                predict.assert_called_once()
                with self.assertRaises(StopIteration):
                    next(rows)

    def test_predictor_rejects_implicit_conversions_shape_and_nonfinite_entries(self):
        class ArrayLike:
            def __array__(self, *args, **kwargs):
                raise AssertionError("conversion before validation")

        jobs = [job(frame(t, 0)) for t in range(16)]
        data = np.ones((1, 4, 2))
        invalid = {
            "array-like": ArrayLike(),
            "list": data.tolist(), "bool": data.astype(bool), "text": data.astype(str),
            "bytes": data.astype("S4"), "object": data.astype(object),
            "complex": data + 1j, "structured": data.view([("x", "f8")]),
            "timedelta": data.astype("timedelta64[s]"),
            "batch": np.ones((2, 4, 2)), "axes": data.transpose(0, 2, 1),
            "infinity": np.full_like(data, np.inf),
        }
        if np.finfo(np.longdouble).max > np.finfo(float).max:
            invalid["float overflow"] = np.full(data.shape, np.finfo(np.longdouble).max)
            invalid["float underflow"] = np.full(data.shape, np.finfo(np.longdouble).tiny)
        if np.finfo(np.longdouble).nmant > np.finfo(float).nmant:
            invalid["float rounding"] = np.full(data.shape, np.longdouble(2**53 + 1))
        for case, value in invalid.items():
            with (
                self.subTest(case=case),
                self.assertRaisesRegex(ValueError, "invalid learned output"),
            ):
                run(jobs, predict=Mock(return_value=value))

    def test_real_array_controls_and_overflow_in_learned_pair_distance(self):
        jobs = [job(frame(t, 0, 10)) for t in range(16)]
        values = np.arange(16).reshape(2, 4, 2)
        for dtype in (np.int32, np.uint64, np.float16, np.float32, np.float64, np.longdouble):
            with self.subTest(dtype=dtype):
                row = run(jobs, predict=Mock(return_value=values.astype(dtype)))[-1]
                for track, expected in zip(row["result"]["tracks"], values, strict=True):
                    self.assertTrue(row["evidence"][track["id"]]["eligible"]["learned"])
                    points = track["forecasts"]["learned"]["endpoints"]
                    self.assertEqual(list(points.values()), expected.tolist())
        extreme = values.astype(float)
        extreme[:, 2, 0] = [1e308, -1e308]
        with self.assertRaisesRegex(ValueError, "invalid pair distance"):
            run(jobs, predict=Mock(return_value=extreme))

    def test_clock_coverage_and_duration_fail_closed_even_while_busy(self):
        for indices in ([0, 0, 1], [0, 1, 0], [1, 2], [0, 2], [0, 1],
                        [0, 1, 2, 3], [0, True, 2], []):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                list(replay([job(frame(t)) for t in indices], ticks=range(3), source="6"))
        for bad in (-1, True, 0.1, float("nan"), float("inf"), None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run([job(frame(0), 3 * PERIOD), job(frame(1), bad)])

    def test_corrupt_projection_and_cue_from_rejected_tick_abort_window(self):
        p = frame(2, 0)
        wrong = frame(2, 0)
        wrong.observations[0]["xy"][0] = float("nan")
        wrong_member = frame(2, 0)
        wrong_member.observations[0]["members"][0] = "6/1/0"
        wrong_actor = cues(2)
        wrong_actor[1]["s4"][0]["actor"] = 2
        for bad in (None, wrong, frame(1, 0), replace(p, frame=0),
                    wrong_member, replace(p, cues=wrong_actor),
                    replace(p, age_ns=-1), replace(p, age_ns=PERIOD),
                    replace(p, observations=p.observations * 2),
                    replace(p, cues=cues(1)), replace(frame(2), cues=cues(2))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run([job(frame(0, 0), 2 * PERIOD), job(frame(1, 0)),
                     Arrival(2, 0, lambda: bad)])
        poison = Mock(side_effect=RuntimeError("admitted payload"))
        it = replay([Arrival(0, 0, poison), job(frame(1))], ticks=range(2), source="6")
        with self.assertRaises(RuntimeError):
            next(it)
        with self.assertRaises(StopIteration):
            next(it)
