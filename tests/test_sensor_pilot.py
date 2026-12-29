"""Invented clocks and archive fragments, with no recordings."""

import csv
import gzip
import io
import tarfile
import unittest
from zipfile import ZipFile

import numpy as np

from lab import sensor_pilot as sp


def sample_states(rows):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        header = "signal_group_id,start_timestamp_ms,end_timestamp_ms,signal_state\n"
        z.writestr("signal_states.csv.gz", gzip.compress((header + rows).encode()))
    buf.seek(0)
    return buf


def report(day="1 day, ", rx="2025/01/02 00:00:01.070"):
    buf = io.StringIO()
    writer = csv.writer(buf)
    header = [""] * 20
    header[0], header[7], header[9], header[16] = (
        "Sig Grp# 1",
        "Msg Timestamp",
        "Msg RX Timestamp",
        "Msg TS",
    )
    writer.writerow(header)
    row = [""] * 20
    row[0], row[7], row[9], row[11], row[16] = (
        "1",
        day + "00:00:01.100",
        rx,
        "Prot-Yellow",
        "30.0",
    )
    writer.writerow(row)
    writer.writerow(["Sig Grp# 2"])
    row[0] = "2"
    writer.writerow(row)
    row[9] = ""
    writer.writerow(row)
    return buf.getvalue()


class SensorTests(unittest.TestCase):
    def test_unavailable_is_not_zero(self):
        f = io.StringIO(
            "stationId,timestamp,latitude,longitude,speedValue\n1,2,0,0,0\n2,2,0,0,16383\n2,3,0,1,\n"
        )
        first, second = sp.aveiro(f)
        self.assertEqual(first["zero"], 1)
        self.assertEqual(second["zero"], 0)
        self.assertEqual(second["unavailable"], 1)
        self.assertEqual(second["invalid"], 1)
        self.assertEqual(second["distinct_positions"], 2)

    def test_incomplete_payload_and_different_station(self):
        def member(name):
            m = tarfile.TarInfo("train/1-2/" + name)
            m.size = 512
            return m.tobuf() + bytes(512)

        raw = (
            member("1/1_camera1.jpg")
            + member("2/1_radar.pcd")
            + member("1/1_radar.pcd")
        )
        stats = sp.frame_counts(raw[:-1])
        self.assertEqual(
            (stats["files"], stats["frame_keys"], stats["camera_and_radar"]), (2, 2, 0)
        )
        self.assertEqual(sp.frame_counts(raw)["camera_and_radar"], 1)
        with self.assertRaises(tarfile.InvalidHeaderError):
            sp.frame_counts(b"x" + raw[1:])

    def test_sign_and_repeated_pairs(self):
        rows, values = sp.yellow_pairs(report())
        self.assertEqual(values, [-30])
        self.assertEqual(
            (
                rows["rows"],
                rows["missing"],
                rows["negative"],
                rows["absolute_agreement"],
            ),
            (3, 1, 2, 2),
        )
        self.assertEqual(sp.yellow_pairs(report("1d - "))[1], values)
        with self.assertRaises(ValueError):
            sp.yellow_pairs(report("22d - "))

    def test_half_open_intervals_and_group_boundary(self):
        buf = sample_states(
            "A,0,3000,green\nA,3000,6000,red-yellow\nB,6000,7000,green\n"
        )
        row = sp.salzburg(buf)["by_exclusive_cap_s"][300]
        self.assertEqual(
            (row["starts"], row["green_other"], row["other_green"]), (7, 3, 0)
        )

    def test_gap_unknown_and_long_exclusion(self):
        # Tiny gaps and unknowns break continuity even if no grid point hits them.
        for mid in ("", "A,1500,1501,unknown\n"):
            row = sp.salzburg(
                sample_states(
                    "A,0,1500,green\n" + mid + "A,1501,4000,red\nA,4000,304000,green\n"
                )
            )
            counts = row["by_exclusive_cap_s"][300]
            self.assertEqual(
                (
                    counts["starts"],
                    counts["other_green"],
                    counts["green_other"],
                    counts["excluded_long"],
                ),
                (4, 0, 0, 1),
            )
        with self.assertRaises(ValueError):
            sp.salzburg(sample_states("A,0,1500,green\nA,1499,1800,red\n"))

    def test_persistence_against_explicit_millisecond_grid(self):
        rng = np.random.default_rng(81)
        for _ in range(30):
            lengths = rng.integers(1, 5000, 20)
            b = np.cumsum(lengths + rng.choice([0, 0, 0, 1], 20))
            a = b - lengths
            c = rng.choice([-1, 0, 1, 1, 0], 20)
            timeline = np.full(b[-1], -1)
            for left, right, state in zip(a, b, c):
                if right - left < 4000:
                    timeline[left:right] = state
            counts = sp.persistence(a, b, c, 4)
            ref = [0] * 4
            for t in range(0, len(timeline) - 3000, 1000):
                if min(timeline[t : t + 3001]) >= 0:
                    ref[2 * timeline[t] + timeline[t + 3000]] += 1
            self.assertEqual(
                [
                    counts[k]
                    for k in (
                        "other_other",
                        "other_green",
                        "green_other",
                        "green_green",
                    )
                ],
                ref,
            )

    def test_unknown_open_end_and_invalid_state(self):
        data = sample_states("A,0,4500,unknown\nA,4500,5000,green\nA,5000,,red\n")
        stats = sp.salzburg(data)
        self.assertEqual((stats["open_end"], stats["unknown_ms"]), (1, 4500))
        with self.assertRaises(ValueError):
            sp.salzburg(sample_states("A,0,5000,missing\n"))

    def test_indicators_separate(self):
        header = "Safety Indicator Type,Safety Indicator Value(seconds),Date\n"
        data = io.StringIO(header + "PET,1,A\nTTC,2,A\n")
        self.assertEqual(sp.gyor(data)["indicators"]["PET"]["median_s"], 1)
        with self.assertRaises(ValueError):
            sp.gyor(io.StringIO(header + "PET,,A\nTTC,2,B\n"))
