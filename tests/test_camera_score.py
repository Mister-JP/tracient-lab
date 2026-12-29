"""Invented geometry, labels and frozen estimates only."""

from collections import Counter
from copy import deepcopy
from itertools import islice
import json
from pathlib import Path
from io import StringIO
import unittest
from unittest.mock import patch

from lab import camera_score as s, camera_stream as cs, camera_tracks as ct
from tests.test_camera_stream import camera
from tests.test_camera_tracks import observation, point, fake

HEADER = "time,object id,x0,y0,w,h,score,class_id,visibility,3D box: center x,y,z,l,w,h,yaw,extra\n"


def label(i, actor=10, x=1, cls=1, quality=4, points=1):
    return (
        f"{i / 10:.3f},{actor},0,0,0,0,{quality}.000,{cls},{points},{x},0,0,1,1,1,0\n"
    )


def run_rows(requests, make):
    tracker = ct.Tracking(fake, emit=lambda _: None)
    rows = []
    for req in requests:
        rows.extend(tracker.step(make(req)))
    tracker.finish()
    return rows


def primary(result, window=60, source="fused"):
    return next(
        r
        for r in result["results"]
        if r["window"] == window
        and tuple(r[k] for k in s.KEYS) == (*ct.PRIMARY[:-1], source)
    )


class Scoring(unittest.TestCase):
    def setUp(self):
        self.cameras = [camera(6), camera(7)]
        self.events = []

    def evaluate(self, labels, make=observation, count=8, edit=None):
        requests = list(islice(cs.schedule(), 2 * count))
        with patch.object(cs, "schedule", side_effect=lambda: iter(requests)):
            rows = run_rows(requests, make)
            if edit:
                edit(rows)
            with patch.object(
                Path, "open", return_value=StringIO(HEADER + "".join(labels))
            ):
                answer = s.score(
                    iter(rows), self.cameras, "reference.csv", emit=self.events.append
                )
            json.dumps((answer, self.events), allow_nan=False)
            return answer

    def test_gated_not_nearest_and_held_priority(self):
        refs = {i: dict(xyz=[x, 0, 0], kind="motor") for i, x in enumerate([0, 4])}
        tracks = {
            i: dict(xy=[x, 0], kind="motor", state="observed")
            for i, x in enumerate([0, -4])
        }
        self.assertEqual(s._match(refs, tracks), {0: (1, 4), 1: (0, 4)})
        tracks[1]["state"] = "held"
        tracks[1]["xy"] = [0, 0]
        tracks[0]["xy"] = [5, 0]
        self.assertEqual(s._match({0: refs[0]}, tracks), {0: (0, 5)})
        tracks[0]["xy"] = [5.0001, 0]
        self.assertEqual(s._match({0: refs[0]}, tracks), {0: (1, 0)})

    def test_all_arms_and_control(self):
        result = self.evaluate((label(i) for i in range(600, 770)), count=60)
        r = primary(result)
        self.assertEqual(r, primary(result, "pooled") | {"window": 60})
        self.assertEqual(r["localization"]["continuous_1s"], 55)
        for h in s.HZ:
            g = r["horizons"][h]
            self.assertEqual((g["known"], g["unknown"], g["common"]), (60, 0, 45))
            self.assertEqual(g["follow_continuous"], 60 - int(h) * 5)
            for arm, issued in zip(
                ["reference", *s.ARMS], [58, 58, 55, 45], strict=True
            ):
                self.assertEqual(g[arm]["issued"], issued)
                if arm != "learned":
                    self.assertEqual(g[arm]["conditional"], 1)
                    self.assertEqual(g[arm]["unconditional"], issued / 60)
                    self.assertEqual(g[arm]["same_support"], 1)
                else:
                    self.assertEqual(g[arm]["hit"], 45 if h == "1" else 0)
        self.assertNotIn("learned", primary(result, source="6")["horizons"]["1"])

    def test_unknown_native_gaps_duplicate_class_and_jumps(self):
        labels = [label(i) for i in range(600, 661) if i != 609]
        labels.extend(
            [
                label(600, 11),
                label(600, 11),
                label(600, 12, quality=0),
                label(600, 13, points=0),
                label(600, 14, cls=93),
                label(600, 15, x=50),
            ]
        )
        labels.extend(
            label(i, 16, x=7 if i == 601 else 1, cls=2 if i < 611 else 1)
            for i in range(600, 660)
        )
        result = self.evaluate(labels, count=1)
        roster = result["roster"]["60"]
        for key in (
            "uncorrected",
            "no_points",
            "unsupported",
            "out_of_view",
            "jump_next_5s",
        ):
            self.assertEqual(roster[key], 1)
        self.assertEqual((roster["duplicate"], roster["eligible"]), (2, 2))
        h = primary(result)["horizons"]
        self.assertEqual(
            (h["1"]["known"], h["1"]["unknown"], h["1"]["jump"]), (1, 1, 1)
        )
        self.assertEqual(h["2"]["unknown"], 2)
        self.assertIsNone(h["2"]["short"]["unconditional"])
        self.assertEqual(
            [e["break_reason"] for e in self.events if e.get("status") == "eligible"],
            ["absent", "class_change"],
        )

    def test_same_union_and_no_hidden_missing_denominators(self):
        # Camera 6 rejects one centre. Both single-camera scores use the union.
        self.cameras[0].t[0] = 500

        def make(req):
            return observation(req, views=("7",))

        result = self.evaluate((label(i, cls=0) for i in range(600, 670)), make)
        self.assertEqual(result["roster"]["60"]["view_7"], 8)
        for source in ("6", "7", "fused"):
            r = primary(result, source=source)
            self.assertEqual(r["localization"]["roster"], 8)
            self.assertEqual(r["localization"]["typed_person"], 0)
        six = primary(result, source="6")
        self.assertEqual(six["localization"]["miss"], 8)
        self.assertEqual(six["horizons"]["3"]["short"]["unconditional"], 0)
        self.assertIsNone(six["horizons"]["3"]["short"]["conditional"])
        self.assertEqual(primary(result)["localization"]["class_disagree"], 8)

    def test_unknown_class_allows_untyped_only_and_rejects_negative_identity(self):
        for cls in (6, 7):
            result = self.evaluate([label(600, cls=cls)], count=1)
            local = primary(result)["localization"]
            self.assertEqual(result["roster"]["pooled"]["unknown_class"], 1)
            self.assertEqual(local["within_1m"], 1)
            self.assertEqual(local["typed_unknown"], 0)
            self.assertEqual(local["class_disagree"], 0)
        for cls in (-1, 8):
            result = self.evaluate([label(600, cls=cls)], count=1)
            self.assertEqual(result["roster"]["pooled"]["unsupported_class"], 1)
        for bad in (label(600, actor=-1), label(600, quality=3)):
            with self.assertRaisesRegex(ValueError, "reference values"):
                self.evaluate([bad], count=1)

    def test_origin_actor_fixed_even_at_exact_rival_endpoint(self):
        # Only A is measured. The other actor moves onto its forecast by +1 s.
        def rows():
            for i in range(600, 660):
                yield label(i, 10, x=1 if i <= 604 else 6)
                yield label(i, 11, x=6 if i <= 604 else 1)

        r = primary(self.evaluate(rows(), count=3))
        g = r["horizons"]["1"]
        self.assertEqual(
            (g["known"], g["short"]["issued"], g["short"]["hit"]), (6, 1, 0)
        )
        self.assertEqual(r["pairs"]["short.no_answer"], 3)

    def test_held_expiry_and_false(self):
        def make(req):
            t = req["tick"] - 300
            return observation(
                req, views=("6", "7") if t < 3 or t == 8 else (), x=1 if t != 8 else 90
            )

        r = primary(self.evaluate((label(i) for i in range(600, 670)), make, count=9))
        g = r["localization"]
        self.assertEqual(
            [
                g[k]
                for k in (
                    "born",
                    "matched_held",
                    "lost",
                    "miss",
                    "unmatched_observed",
                    "missed_measurement",
                )
            ],
            [2, 4, 1, 2, 1, 6],
        )
        self.assertEqual(r["horizons"]["3"]["short"]["held_hit"], 4)

    def test_intervening_id_swap_breaks_strict_score(self):
        def make(req):
            row = observation(req)
            for v in row["variants"]:
                for source, pts in v["observations"].items():
                    extra = point(4, member=f"7/{req['frame']}/1")
                    extra["members"] = [m[:-1] + "1" for m in pts[0]["members"]]
                    pts.append(extra)
            return row

        def labels():
            for i in range(600, 675):
                swapped = i == 606
                yield label(i, 10, x=4 if swapped else 1)
                yield label(i, 11, x=1 if swapped else 4)

        r = primary(self.evaluate(labels(), make, count=10))
        self.assertEqual(r["localization"]["within_1m"], 20)
        self.assertEqual(r["localization"]["actor_switch"], 4)
        self.assertEqual(r["localization"]["track_switch"], 4)
        g = r["horizons"]["1"]
        self.assertEqual((g["follow_known"], g["follow_continuous"]), (10, 2))
        # Of 16 issued, both origins at the swapped tick miss their own futures.
        self.assertEqual(
            (g["short"]["issued"], g["short"]["hit"], g["short"]["continuous_hit"]),
            (16, 14, 4),
        )
        self.assertEqual((r["pairs"]["known"], r["pairs"]["short.tn"]), (10, 8))

    def test_pair_proxy_held_unknown_false_near_and_common(self):
        bank = ct._Bank()
        c = Counter()
        refs = {10: {"future": {"3": [0, 0]}}, 11: {"future": {"3": [5, 0]}}}
        links = {10: (1, 0), 11: (2, 0)}
        for i in range(7):
            row = bank.step(i, [point(0)] + ([point(2, "7/0/0")] if i < 6 else []))
            tracks = {tr["id"]: tr for tr in row["tracks"]}
            s._pairs(c, s._pair_base(refs), refs, links, tracks, row, ct.WINDOWS)
        self.assertEqual(
            [c[k] for k in ("known", "held", "common", "short.fp", "long.common_fp")],
            [7, 1, 2, 5, 2],
        )
        refs[11]["future"]["3"] = None
        s._pairs(c, s._pair_base(refs), refs, links, tracks, row, ct.WINDOWS)
        self.assertEqual(c["unknown_matched"], 1)
        row["pairs"][0]["distance_3s_m"]["long"] = 5
        with self.assertRaisesRegex(ValueError, "distance"):
            s._pairs(c, s._pair_base(refs), refs, links, tracks, row, ct.WINDOWS)

    def test_incomplete_or_inconsistent_frozen_inputs(self):
        def duplicate_id(rows):
            rows[0]["tracks"] *= 2

        def evidence(rows):
            second = deepcopy(rows[0]["tracks"][0])
            second["id"] = 2
            rows[0]["tracks"].append(second)

        def horizon(rows):
            rows[-1]["tracks"][0]["forecasts"]["short"]["endpoints"].pop("3")

        for edit in (
            duplicate_id,
            evidence,
            horizon,
            lambda x: x.pop(),
            lambda x: x.append(x[-1]),
            lambda x: x[0].update(frame=1000),
            lambda x: x[1].update(x[0]),
        ):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.evaluate([], count=3, edit=edit)

    def test_pooled_real_schedule_and_reference_velocity(self):
        def make(req):
            return observation(req, views=("6",) if req["window"] == 60 else (), x=1)

        labels = [label(i) for i in range(600, 770)]
        # 2 m/s from the second window start. No camera output there.
        labels += [label(i, x=1 + 0.2 * (i - 2400)) for i in range(2400, 2570)]
        answer = self.evaluate(labels, make, count=240)
        self.assertEqual(len(answer["results"]), 180)
        self.assertEqual(sum(e["type"] == "origin" for e in self.events), 8640)
        second = primary(answer, 240)
        h = second["horizons"]["5"]
        self.assertGreater(h["moving"], 0)
        self.assertEqual(h["reference"]["conditional"], 1)
        self.assertEqual(h["short"]["unconditional"], 0)
        pooled = primary(answer, "pooled")
        self.assertEqual(pooled["localization"]["ticks"], 240)
        self.assertEqual(
            pooled["localization"]["within_2m_rate"], 60 / (60 + h["known"])
        )
        self.assertEqual(
            pooled["horizons"]["5"]["short"]["unconditional"], 58 / (60 + h["known"])
        )
        self.assertIsNone(primary(answer, 440)["localization"]["within_2m_rate"])

    def test_future_duplicate_cannot_erase_origin(self):
        labels = [label(i) for i in range(600, 660)]
        a = primary(self.evaluate(labels, count=3))
        b = primary(self.evaluate(labels + [label(625)], count=3))
        self.assertEqual(a["localization"], b["localization"])
        self.assertEqual(a["horizons"]["2"], b["horizons"]["2"])
        self.assertEqual(b["horizons"]["3"]["unknown"], 3)

    def test_bad_table_clock_width_nonfinite(self):
        for line in [
            label(600).replace("60.000", "60.001"),
            label(600).strip() + ",0\n",
            label(600, x="NaN"),
        ]:
            with self.assertRaises(ValueError):
                self.evaluate([line], count=1)
