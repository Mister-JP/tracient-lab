"""In-memory checks on clocks, class bits, prefixes and archive boundaries."""

import io
import json
from pathlib import Path
import tarfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import polars as pl

from lab import traffic_data as td
from lab.transfer import starts


def av2_archive(*, bad_mask=False, cut=False, label="pedestrian"):
    uid = "11111111-2222-3333-4444-555555555555"
    # Anchor all timestamps with a static track, plus a dynamic track whose
    # future may disappear. Neither focal metadata nor velocities are supplied.
    times = list(range(110)) + list(range(50 if cut else 110))
    n = len(times)
    table = pl.DataFrame(
        {
            "scenario_id": [uid] * n,
            "track_id": ["anchor"] * 110 + ["actor"] * (n - 110),
            "timestep": times,
            "observed": [t <= (50 if bad_mask else 49) for t in times],
            "object_type": ["static"] * 110 + ["vehicle"] * 50 + [label] * (n - 160),
            "position_x": times,
            "position_y": [0] * n,
        }
    )
    parquet, archive = io.BytesIO(), io.BytesIO()
    table.write_parquet(parquet)
    with tarfile.open(fileobj=archive, mode="w") as tf:
        member = tarfile.TarInfo(f"train/{uid}/scenario_{uid}.parquet")
        member.size = parquet.tell()
        parquet.seek(0)
        tf.addfile(member, parquet)
    archive.seek(0)
    return archive


class TrafficDataTest(unittest.TestCase):
    def test_nashville_prefix_and_overlap(self):
        row = dict(
            object_id=2,
            intersection_id=1,
            classification="BICYCLE",
            ts=[1.1, 1.2, 1.4],
            utm_x=[0, 1, 3],
            utm_y=[4, 4, 4],
        )
        other = dict(row, classification="VEHICLE", utm_x=[1, 2, 4])
        raw = json.dumps([row, other]).encode()[:-1] + b',{"ts":[3'
        with patch.object(Path, "read_bytes", return_value=raw):
            ((_, tracks, cutoff, peers),) = td.scenes(Path("."), "FUT1")
        self.assertFalse(peers)
        self.assertIsNone(cutoff)
        a, b = tracks
        np.testing.assert_array_equal(a.times, [1100000, 1200000])
        self.assertEqual(a.xy[1, 0], 1)
        self.assertTrue(a.vulnerable.all())
        self.assertEqual(b.times.tolist(), [1400000])
        for bad in [
            b"[{",
            b"[{},bad,{}]",
            json.dumps([row, dict(other, intersection_id=2)]).encode(),
        ]:
            with self.assertRaises(ValueError):
                td._nashville(bad)

    def test_roundabout_ellipsoid_clock_and_file_boundary(self):
        def file():
            return io.StringIO(
                "time,track_id,lon,lat,type\n"
                "01:00:00.000,1,0,0,Car\n01:00:00.040,1,0.00001,0.00001,Car\n"
                "01:00:00.100,1,1,1,Truck\n"
            )

        read = td._roundabout
        with (
            patch.object(Path, "glob", return_value=[Path("D2.csv"), Path("D1.csv")]),
            patch.object(td, "_roundabout", side_effect=lambda _: read(file())),
        ):
            scenes = list(td.scenes(Path("."), "FUT2"))
        self.assertEqual([s[0] for s in scenes], ["D1", "D2"])
        for _, (a, b), _, _ in scenes:
            np.testing.assert_allclose(a.xy[1], [1.113195, 1.105743], atol=1e-6)
            self.assertEqual(a.times.tolist(), [3600000000, 3600040000])
            self.assertEqual(len(b.times), 1)

    def test_dlr_uses_current_frame_and_removes_filled_rows(self):
        header = "timestamp,id,center_easting,center_northing,interpolated," + ",".join(
            "classifications_" + c
            for c in ["pedestrian", "bicycle", "motorbike", "car", "van", "truck"]
        )
        rows = [
            f"2023-01-01 00:00:00.{i * 50000:06}+00:00,2,{i},0,{i == 2},{i == 0:d},0,0,{i != 0:d},0,0"
            for i in range(4)
        ]
        a, b = td._dlr(io.StringIO("\n".join([header, *rows])))
        self.assertEqual(a.times.tolist(), [1672531200000000, 1672531200050000])
        self.assertEqual(a.vulnerable.tolist(), [True, False])
        self.assertEqual(b.xy.tolist(), [[3, 0]])
        with self.assertRaises(ValueError):
            td._dlr(io.StringIO(header + "\n" + rows[0].replace("False", "maybe")))

    def test_varied_seconds_classes_and_bad_data(self):
        header = "trackID,type,time,x_c,y_c\n"
        first = "8,Bicycle,0,1,2\n"
        (a,) = td._varied(io.StringIO(header + first + "8,Motorcycle,0.033367,2,3"))
        self.assertEqual(a.vulnerable.tolist(), [True, False])
        self.assertEqual(a.times.tolist(), [0, 33367])
        for row in [
            first,
            "8,Car,0.1,NaN,2",
            ",Car,0.1,2,3",
            "8,Car,NaN,3,4",
            "8,Car,-1,2,3",
        ]:
            with self.assertRaises(ValueError):
                td._varied(io.StringIO(header + first + row))

    def test_av2_past_invariant_to_future_class_or_loss(self):
        for stream in [av2_archive(), av2_archive(label="bus"), av2_archive(cut=True)]:
            _, tracks, cutoff, peers = next(td._av2(stream))
            self.assertEqual(len(tracks), 1)
            self.assertEqual(cutoff, 4900000)
            ((now, _, xy, vr, peer),) = starts(tracks, cutoff, peers)
            self.assertEqual(now, cutoff)
            self.assertFalse(vr)
            self.assertIsNone(peer)
            np.testing.assert_array_equal(xy[:, 0], np.arange(29, 50, 2))

    def test_av2_rejects_invalid_mask_or_short_archive(self):
        with self.assertRaisesRegex(ValueError, "mask"):
            next(td._av2(av2_archive(bad_mask=True)))
        with self.assertRaisesRegex(ValueError, "fewer"):
            list(td._av2(av2_archive()))

    def test_lankershim_location_units(self):
        (a,) = td._lankershim(
            io.StringIO(
                "vehicle_id,global_time,global_x,global_y,location,v_class\n"
                "1,1000,1,2,other,2\n1,1000,0,0,lankershim,2\n1,1100,3937,0,lankershim,2"
            )
        )
        np.testing.assert_allclose(a.xy[1], [1200, 0])
        self.assertEqual(a.times.tolist(), [1000000, 1100000])

    def test_fluid_exact_member_and_real_only(self):
        f = io.BytesIO()
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("other/20250529_video-1_Traj.csv", "garbage")
            z.writestr(
                "derived_data/traj/20250529_video-1_Traj.csv",
                "id,time,type,isReal,cx_m,cy_m,smooth_cx\n"
                "1,0.1,moped,1,1,2,77\n1,0.2,moped,0,2,3,88\n1,0.3,pedestrian,1,3,4,99",
            )
        a, b = td._fluid(f)
        self.assertEqual(a.xy.tolist(), [[1, 2]])
        self.assertFalse(a.vulnerable[0])
        self.assertEqual(b.times.tolist(), [300000])
        self.assertTrue(b.vulnerable[0])

    def test_lumpi_excluded_from_scoring(self):
        with self.assertRaises(ValueError):
            list(td.scenes(Path("."), "VIS2"))
