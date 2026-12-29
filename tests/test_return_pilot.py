"""Synthetic histories and frames. No real data required."""

import io
import unittest

import numpy as np
import pandas as pd

from lab.return_pilot import lumpi_rows, metrics, scene


def example(future, hidden=None):
    # Exactly one eligible start, stationary at t=2.0. Coexistence of other
    # actors at t=2.8 does not imply that they had history at t=2.0.
    past = [(j * 100_000, "A", 1, 0, j != hidden) for j in range(21)]
    df = pd.DataFrame(past + future, columns=["t", "id", "kind", "x", "visible"])
    xy = np.column_stack([df.x, np.zeros(len(df))])
    return scene(df, df.t.to_numpy(), xy, 100_000, "id", "kind", df.visible.to_numpy())


class ReturnTests(unittest.TestCase):
    def test_gap_identity_and_strict_challenger(self):
        rows, x, info = example(
            [(2_800_000, "B", 1, 1, True), (2_800_000, "A", 1, 2, True)]
        )
        self.assertEqual(info["segments"], 3)
        self.assertEqual(rows, [(False, "returned", 1, True, 1.0, 2.0)])
        np.testing.assert_allclose(x[1], np.tile([2, 0, 2, 0, 2, 0.8], (10, 1)))
        result = metrics(rows)
        self.assertEqual(result["moving"]["starts"], 0)
        gate = result["all"]
        self.assertEqual(gate["candidate"]["correct"], 1)
        self.assertEqual(gate["closer_wrong_in_two"], 1)
        self.assertEqual(gate["wrong"], 1)
        model = metrics(rows, [0.3, 0.5])["all"]
        self.assertEqual(model["gained"], 1)
        self.assertEqual(model["closer_correct"], 1)
        self.assertEqual(model["candidate"]["correct"], 2)

    def test_identity_and_future_have_no_effect_on_features(self):
        left = [(2_800_000, "A", 1, -1, True), (2_800_000, "B", 1, 1, True)]
        right = [
            (2_800_000, "A", 1, 1, True),
            (2_800_000, "B", 1, -1, True),
            (2_900_000, "A", 2, 1e4, True),
        ]
        a, x, _ = example(left)
        b, y, _ = example(right)
        self.assertNotEqual(a, b)
        np.testing.assert_array_equal(x, y)
        for p in [None, [0.5, 0.5]]:
            s = metrics(a, p)["all"]
            self.assertEqual(s["score_ties"], 1)
            self.assertEqual(s["abstain"], 1)
            self.assertEqual(s["closer"], 0)

    def test_clock_boundary_and_first_frame_only(self):
        for end in [[], [(3_150_001, "A", 1, 0, True)]]:
            rows, x, _ = example(end)
            self.assertEqual(x, [])
            self.assertEqual(metrics(rows)["all"]["no_frame"], 1)
        rows, x, _ = example(
            [(2_799_999, "A", 1, 0, True), (3_150_000, "A", 1, 2, True)]
        )
        self.assertEqual(x[0][0, -1], 1.15)
        self.assertEqual(metrics(rows)["all"]["correct"], 1)
        rows, x, _ = example(
            [(2_800_000, "B", 2, 0, True), (2_900_000, "A", 1, 0, True)]
        )
        self.assertEqual(x, [])
        self.assertEqual(metrics(rows)["all"]["no_candidates"], 1)
        self.assertEqual(metrics(rows)["all"]["absent"], 1)

    def test_concealed_actor_or_changed_class_is_not_absent(self):
        for target, flag in [
            ((2_800_000, "A", 1, 1, False), "invisible"),
            ((2_800_000, "A", 2, 1, True), "changed_class"),
        ]:
            rows, x, _ = example([target, (2_800_000, "B", 1, 0, True)])
            self.assertEqual(len(x), 1)
            s = metrics(rows)["all"]
            self.assertEqual(s[flag], 1)
            self.assertEqual(s["absent_links"], 0)
            self.assertEqual(s["ineligible_links"], 1)
        self.assertEqual(example([], hidden=7)[0], [])

    def test_absent_and_retrieval_miss_are_distinct(self):
        distractors = [(2_800_000, k, 1, x, True) for k, x in [("B", 1), ("C", 2)]]
        a, x, _ = example(distractors)
        b, y, _ = example(distractors + [(2_800_000, "A", 1, 3, True)])
        np.testing.assert_array_equal(x, y)
        s = metrics(a + b)["all"]
        self.assertEqual(s["starts"], 2)
        for key in ["returned", "retrieval_miss", "wrong", "absent", "absent_links"]:
            self.assertEqual(s[key], 1)
        self.assertEqual(s["candidate"]["positive"], 0)
        self.assertEqual(s["in_two"], 0)

    def test_reject_ambiguous_or_invalid_inputs(self):
        duplicate = [(2_800_000, "A", 1, 1, True)] * 2
        with self.assertRaisesRegex(ValueError, "clock"):
            example(duplicate)
        with self.assertRaisesRegex(ValueError, "boundary"):
            example([(2_800_000, k, 1, 1, True) for k in "ABC"])
        rows, _, _ = example(duplicate[:1])
        for bad in [[], [np.nan], [2]]:
            with self.assertRaises(ValueError):
                metrics(rows, bad)

    def test_exclude_whole_id_before_score_filter(self):
        header = "time,object id,score,class_id,visibility,3D box: center x,y\n"
        values = "0,4,4,0,2,1,2\n.1,4,4,0,5,3,4\n.1,4,0,0,0,5,6\n0,2,4,1,1,7,8\n0,3,0,1,1,9,10"
        df, t, xy, gap, info = lumpi_rows(io.StringIO(header + values))
        self.assertEqual(
            info, dict(rows=5, duplicate_ids=1, excluded_rows=3, uncorrected=1)
        )
        self.assertEqual(df["object id"].tolist(), [2])
        self.assertEqual(t.tolist(), [0])
        self.assertEqual(gap, 100_000)
        self.assertEqual(xy.tolist(), [[7, 8]])


def recount(data, report):
    """Private check on the four regular exports using fixed frame offsets.

    On these exports every 200 ms grid point exists exactly, each ID has one
    class, and a full history spans 20 or 60 consecutive frame steps. Recount
    directly using row offsets and a regression fit without segmented Tracks.
    """
    import json
    from collections import Counter
    from lab import traffic_data

    result = json.loads(report.read_text())["sources"]
    spec = [
        ("VIS2", "Label.csv", "object id", "class_id", 10),
        ("WRN3", "lank.csv", "vehicle_id", "v_class", 10),
        ("FUT2", "D1_AM1_F2.csv", "track_id", "type", 30),
        ("FUT2", "D1_AM2_F1.csv", "track_id", "type", 30),
    ]
    totals = {s: Counter() for s in result}
    for source, name, key, kind, hz in spec:
        file = data / source / name
        if source == "VIS2":
            table = pd.read_csv(
                file,
                usecols=[
                    key,
                    kind,
                    "time",
                    "score",
                    "visibility",
                    "3D box: center x",
                    "y",
                ],
            )
            bad = (
                table.groupby([key, "time"])
                .size()
                .loc[lambda s: s > 1]
                .index.get_level_values(0)
                .unique()
            )
            assert len(bad) == 1
            table = table.loc[
                ~table[key].isin(bad) & table.score.eq(4) & table.visibility.gt(0)
            ]
            t = (table.time.to_numpy() * 1e6).round().astype("int64")
            xy = table[["3D box: center x", "y"]].to_numpy()
        else:
            reader = (
                traffic_data.roundabout_rows
                if hz == 30
                else traffic_data.lankershim_rows
            )
            table, t, xy, _ = reader(file)
        assert table.groupby(key)[kind].nunique().max() == 1
        ids, classes = table[key].to_numpy(), table[kind].to_numpy()
        order = np.lexsort((t, ids))
        ids, classes, t, xy = ids[order], classes[order], t[order], xy[order]
        clock = np.unique(t)
        assert np.all(clock[hz:] - clock[:-hz] == 1_000_000)
        starts = np.arange(2 * hz, len(t))
        starts = starts[
            (t[starts] % 1_000_000 < 30_000)
            & (ids[starts] == ids[starts - 2 * hz])
            & (t[starts] - t[starts - 2 * hz] == 2_000_000)
        ]
        past = starts[:, None] - np.arange(5, -1, -1) * (hz // 5)
        assert np.all(np.diff(t[past], axis=1) == 200_000)
        slope = np.linalg.pinv(np.vander(np.arange(6) / 5, 2))[0]
        v = np.einsum("j,ijk->ik", slope, xy[past] - xy[starts, None])
        frames = table.iloc[order].assign(clock=t).groupby(["clock", kind]).indices
        c = totals[source]
        c["starts"] += len(starts)
        fragmented = 0
        for i, velocity in zip(starts, v):
            end = t[i] + 800_000
            if end > clock[-1]:
                c["no_frame"] += 1
                continue
            group = frames.get((end, classes[i]), [])
            d = np.linalg.norm(xy[group] - (xy[i] + velocity * 0.8), axis=1)
            top = np.argsort(d)[:2]
            same = ids[group] == ids[i]
            linked = len(top) > 0 and d[top[0]] <= 2
            if same.any():
                c["returned"] += 1
                c["retrieval_miss"] += int(not same[top].any())
                c["closer"] += int(d[top[0]] < d[same][0])
                c["correct"] += int(linked and same[top[0]])
                fragmented += int(np.asarray(group)[same][0] - i != hz * 4 // 5)
            else:
                c["absent"] += 1
                c["absent_links"] += int(linked)
        print(source, name, "fragmented returns", fragmented)
    for source, c in totals.items():
        saved = result[source]["gate"]["all"]
        for key, value in c.items():
            assert saved[key] == value, (source, key, saved[key], value)
        print(source, dict(c))
