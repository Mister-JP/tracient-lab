"""Known answers, censoring, paired accounting and archive integrity."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lab import benchmark as bm
from lab import transfer as t


def line(speed=2, at=0, offset=0, end=7):
    times = np.arange(0, end * t.SECOND + 1, 200000, dtype=np.int64)
    pos = np.column_stack(
        [at + speed * (times / t.SECOND - 2), np.full(len(times), offset)]
    )
    return t.segments(times, pos, False, 200000)[0]


class TestTransfer(unittest.TestCase):
    def test_velocity_and_local_frame(self):
        xy = np.c_[np.full(11, 40.0), np.arange(11) * 2.0]
        xy[0, 0] = 1_000  # irrelevant to the velocity fit
        x, v, r = t.features(xy, xy + [3, 4], True)
        np.testing.assert_allclose(v, [0, 10])
        np.testing.assert_allclose(r, [[0, -1], [1, 0]])
        np.testing.assert_allclose(x[-1], [10, 0, 0, 0, 1, 4, -3, 0, 0, 1])
        self.assertTrue((t.features(xy, None, False)[0][:, 4:] == 0).all())
        self.assertTrue((t.motion(np.zeros((11, 2)))[1] == np.eye(2)).all())

    def test_prefix_and_missing_target(self):
        full = list(t.cases([line(), line(-2, 10)], cutoff=2 * t.SECOND))
        cut = list(t.cases([line(end=2), line(-2, 10, end=2)], cutoff=2 * t.SECOND))
        self.assertEqual(len(cut), 2)
        for (x, y, s, vr, pair), (u, z, a, cls, other) in zip(full, cut, strict=True):
            np.testing.assert_array_equal(x, u)
            self.assertEqual((s, vr), (a, cls))
            np.testing.assert_allclose(y, 0, atol=1e-12)
            self.assertTrue(np.isnan(z).all())
            np.testing.assert_array_equal(pair[0], other[0])
            self.assertEqual(pair[1:], (1, 1))
            self.assertEqual(other[1], 1)
            self.assertTrue(np.isnan(other[2]))
        self.assertEqual(len(list(t.cases([line(end=1)]))), 0)

    def test_proximity_boundaries_and_ties(self):
        a = line(0)
        for spacing, seen, paired in (
            (4, True, False),
            (25, True, True),
            (25.01, False, False),
        ):
            x, _, _, _, pair = next(t.cases([a, line(0, spacing)]))
            self.assertEqual(bool(x[0, -1]), seen)
            self.assertEqual(pair is not None, paired)
            if paired:
                self.assertEqual(pair[1:], (0, 0))
        self.assertIsNone(next(t.starts([a, line(0, 6), line(0, -6)]))[-1])
        self.assertIsNone(next(t.starts([a, line(0, 6)], context=False))[-1])
        self.assertEqual(t.near_target(a, line(-2, 10), 2 * t.SECOND), 1)
        self.assertEqual(t.near_target(a, line(-2, 10.01), 2 * t.SECOND), 0)

    def test_time_and_sample_rules(self):
        for bad in ([1, 1], [3, 1], [1.0, 2.0]):
            with self.assertRaises(ValueError):
                t.segments(bad, np.zeros((2, 2)), False, 1)
        a = line()
        keep = a.times != 3 * t.SECOND
        split = t.segments(a.times[keep], a.xy[keep], False, 200000)
        self.assertEqual(len(split), 2)
        self.assertTrue(np.isnan(next(t.cases(split))[1]).all())
        self.assertEqual(
            [r[0] for r in t.starts(split)], [2 * t.SECOND, 6 * t.SECOND, 7 * t.SECOND]
        )

    def test_score_thresholds_and_bad_predictions(self):
        y = np.array([[2, 0], [0, 2.001], [np.nan, np.nan]])
        z = t.scores(y, np.zeros_like(y))
        self.assertEqual((z["rate"], z["known"], z["missing"]), (0.5, 2, 1))
        self.assertAlmostEqual(z["mean_m"], 2.0005)
        z = t.scores([1, 0, np.nan], [0.5, 0.6, 0])
        self.assertEqual((z["positive"], z["tp"], z["fp"]), (1, 1, 1))
        self.assertAlmostEqual(z["brier"], 0.305)
        self.assertNotIn("brier", t.scores([np.nan], [0.9]))
        for bad in ([2], [np.nan]):
            with self.assertRaises(ValueError):
                t.scores([np.nan], bad)
        with self.assertRaises(ValueError):
            t.scores([[np.nan, 0]], [[0, 0]])

    def test_paired_seed_average_and_clusters(self):
        y = np.zeros((20, 2))
        a = y + [3, 0]
        b = y + [-3, 0]
        z = bm.paired(y, y, [a, b], np.repeat(np.arange(10), 2))
        self.assertEqual(
            z["gain"], -1
        )  # an ensemble of coordinates would score zero gain
        self.assertEqual(z["interval"], [-1, -1])
        self.assertEqual(z["switches_in_trial_order"][0], dict(gained=0, lost=20))
        z = bm.paired(
            np.array([1.0, 0, np.nan]),
            np.zeros(3),
            [np.ones(3), np.zeros(3)],
            np.arange(3),
        )
        self.assertEqual(z["gain"], 0)
        self.assertIsNone(z["interval"])
        self.assertEqual(z["by_scene"], [(1, 0.5), (1, -0.5)])

    def test_class_slices_partition_moving_starts(self):
        y = np.array([[0.0, 0.0], [5.0, 0.0], [np.nan, np.nan]])
        configs = [
            dict(width=w, fraction=f, seed=s, selected=(w == 32 and f == 1))
            for w in [0, 16, 32]
            for f in [0.5, 1]
            for s in [7, 41]
        ]
        pred = [(tuple(c.values()), np.zeros_like(y)) for c in configs]
        with patch.object(t, "infer", return_value=pred):
            row = bm.evaluate(
                None,
                {"S6_1s": {"manifest": "digest", "configs": configs}},
                "S6_1s",
                "cpu",
                None,
                y,
                np.zeros_like(y),
                np.arange(3),
                np.array([False, True, True]),
                np.array([True, True, False]),
            )
        self.assertEqual(row["moving"]["selected"]["starts"], 2)
        self.assertEqual(row["moving_vr"]["selected"]["hit"], 0)
        self.assertEqual(row["moving_other"]["selected"]["missing"], 1)
        self.assertNotIn("rate", row["moving_other"]["selected"])

    def test_unconfigured_lock_stops_before_reading_archive(self):
        with patch.object(bm, "LOCK", None), patch.object(t.records, "digest") as digest:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                bm.origins(Path("."))
            digest.assert_not_called()

    def test_fail_closed_before_restore(self):
        with (
            patch.object(bm, "LOCK", "b" * 64),
            patch.object(t.records, "digest", return_value="bad"),
            self.assertRaisesRegex(ValueError, "origin lock mismatch"),
        ):
            bm.origins(Path("."))
        with (
            patch.object(
                t.records, "verify", side_effect=ValueError("changed")
            ) as check,
            patch.object(t.engine, "restore") as restore,
        ):
            with self.assertRaisesRegex(ValueError, "changed"):
                list(t.infer(Path("."), "S6_1s", "pin", np.zeros((1, 10, 10)), "cpu"))
            check.assert_called_once_with(Path("S6_1s"), "pin")
            restore.assert_not_called()


def recount(data, receipt):
    """Opt-in local audit, sharing only readers and issue roster with the CLI."""
    from lab.traffic_data import scenes

    def interpolate(track, q):
        # Interpolate between explicit brackets with time in integer microseconds.
        hi = np.searchsorted(track.times, q)
        lo = np.maximum(0, hi - 1)
        span = np.maximum(1, track.times[hi] - track.times[lo])
        alpha = (q - track.times[lo]) / span
        return track.xy[lo] + alpha[:, None] * (track.xy[hi] - track.xy[lo])

    seconds = np.array([1, 2, 3, 5])
    grid = np.arange(15) * 200000 + 200000
    times = np.arange(-5, 1) * 0.2
    slope = np.linalg.pinv(np.c_[times, np.ones(6)])[0]
    for source, row in t.records.read(receipt)["sources"].items():
        ends = []
        moving = []
        pairs = []
        for _, tracks, cutoff, context in scenes(data, source):
            for now, j, xy, _, other in t.starts(tracks, cutoff, context):
                a = tracks[j]
                # Fit in world coordinates without the benchmark's local rotation.
                vel = slope @ (xy[-6:] - xy[-1])
                moving.append(np.linalg.norm(vel) >= 1)
                q = now + seconds * 1000000
                good = q <= a.times[-1]
                truth = interpolate(a, q[good])
                pred = xy[-1] + np.outer(seconds[good], vel)
                error = np.full(4, np.nan)
                error[good] = np.linalg.norm(truth - pred, axis=1)
                ends.append(error)
                if other is None:
                    continue
                k, peer, _ = other
                sep = peer[-1] - xy[-1]
                if np.linalg.norm(sep) <= 4:
                    continue
                b = tracks[k]
                if min(a.times[-1], b.times[-1]) < now + 3000000:
                    pairs.append((np.nan, np.nan))
                    continue
                d = interpolate(a, now + grid) - interpolate(b, now + grid)
                close = np.min(np.sum(d * d, axis=1)) <= 16
                drift = slope @ (peer[-6:] - peer[-1]) - vel
                tm = (
                    0
                    if np.dot(drift, drift) == 0
                    else -np.dot(drift, sep) / np.dot(drift, drift)
                )
                projected = sep + min(3, max(0, tm)) * drift
                pairs.append((close, np.dot(projected, projected) <= 16))
        for key, mask in (
            ("all", np.ones(len(ends), bool)),
            ("moving", np.array(moving)),
        ):
            for h, dist in zip(seconds, np.array(ends)[mask].T, strict=True):
                expected = row["s6"][str(h)][key]["velocity"]
                np.testing.assert_equal(
                    [len(dist), np.isfinite(dist).sum(), (dist <= 2).sum()],
                    [expected["starts"], expected["known"], expected["hit"]],
                )
                np.testing.assert_allclose(
                    np.nanmean(dist), expected["mean_m"], atol=1e-7
                )
        np.testing.assert_equal(len(pairs), row["pairs"])
        if pairs:
            ref, base = np.array(pairs).T
            expected = row["s7"]["all"]["closest"]
            np.testing.assert_equal(
                [
                    np.isfinite(ref).sum(),
                    np.nansum(ref),
                    np.nansum(ref * base),
                    np.nansum((1 - ref) * base),
                ],
                [expected[k] for k in ("known", "positive", "tp", "fp")],
            )
        print(source, len(ends), len(pairs), "recounted", flush=True)
