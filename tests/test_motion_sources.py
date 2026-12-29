"""Standalone adapter tests using only made-up tracks, clocks and receipts."""

from contextlib import chdir, closing, redirect_stdout
from io import StringIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from lab import motion_sources as m, records


def tracks():
    return pd.DataFrame(
        [(i * 200_000, k, "Car", i + k * 20.0, 0.0) for i in range(41) for k in (1, 2)],
        columns=["t", "actor", "kind", "x", "y"],
    )


def prepare(df):
    return m.roster("tune", 5, df, np.unique(df.t), {})


def receipt(paths):
    p = Path("receipt.json")
    p.write_text(records.encode({str(path): records.digest(path) for path in paths}))
    return p


def fixture_database(path, site):
    with closing(sqlite3.connect(path)) as db:
        for n in (10, 11):
            db.execute(
                f"CREATE TABLE {site}_{n} (ID INTEGER PRIMARY KEY, TIMESTAMP INTEGER, OBJID INTEGER, CLASS TEXT, UTM_X REAL, UTM_Y REAL, TRAILER_ID STRING)"
            )
            db.executemany(
                f"INSERT INTO {site}_{n} VALUES(NULL,?,?,?,?,?,?)",
                [
                    (
                        round(i * 1001 / 30_000, 6),
                        actor,
                        "Car" if actor <= 2 else "Trailer",
                        i + actor * 100,
                        n,
                        "3, 4" if actor == 1 else None,
                    )
                    for actor in range(1, 5)
                    for i in range(220)
                ],
            )
        db.commit()


class MotionTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(directory))
        self.enterContext(redirect_stdout(StringIO()))

    def test_leakage_and_exact_visits(self):
        df = tracks()
        x, y, _, counts = prepare(df)
        self.assertEqual(counts["starts"], 14)
        self.assertEqual(x["start_us"][0], 2_000_000)
        self.assertEqual(x["frame_us"][0], 2_800_000)
        np.testing.assert_equal(y["future"][0, 2], [49.0, 0.0])
        # Change a hidden answer at contact without changing observed positions.
        swap = df.t >= 2_800_000
        df.loc[swap, "actor"] = 3 - df.loc[swap, "actor"]
        df.loc[df.t > 2_800_000, "x"] += 111.0
        after, target, _, _ = prepare(df)
        for k in x:
            np.testing.assert_equal(after[k][:2], x[k][:2])
        self.assertEqual((y["truth"][0], target["truth"][0]), (0, 1))
        self.assertNotEqual(y["future"][0, 2, 0], target["future"][0, 2, 0])
        self.assertTrue(x.keys().isdisjoint(y))

    def test_discontinuities_absence_class_and_collisions(self):
        df = tracks()
        own = df.actor == 1
        _, y, _, counts = prepare(df[~(own & (df.t == 2_800_000))])
        self.assertEqual(y["status"][0], 1)
        self.assertEqual(counts["absent_with_candidate"], 1)
        _, y, _, _ = prepare(df[~(own & (df.t == 2_400_000))])
        self.assertTrue(y["broken"][0])
        _, y, q, _ = prepare(df[df.t != 4_000_000])
        self.assertEqual(q["clock_gaps"], 1)
        np.testing.assert_equal(y["known"][0], [True, False, False, False])
        self.assertTrue(np.isnan(y["future"][0, 2]).all())
        df.loc[own & (df.t == 2_800_000), "kind"] = "Bus"
        self.assertEqual(prepare(df)[1]["status"][0], 3)
        df = tracks()
        df.loc[df.t == 2_800_000, "x"] = 0.0
        x, y, q, _ = prepare(df)
        self.assertEqual(q["coincident_rows"], 2)
        self.assertEqual(x["pool"][0], 0)
        self.assertEqual(y["status"][0], 2)
        self.assertEqual(prepare(df.head(1))[3]["starts"], 0)

    def test_invalid_ids_class_or_order(self):
        df = tracks()
        for bad in (
            pd.concat([df, df.head(1)]),
            df.iloc[::-1],
            df.assign(kind="Unknown"),
        ):
            with self.assertRaises(ValueError):
                prepare(bad)

    def test_fractional_clocks(self):
        path = Path("clock")
        path.write_text(
            "frame_id,timestamp\n0,1716820347.0000005\n1,1716820347.8000004\n"
        )
        clock, sensitivity = m.tune_clock(path)
        np.testing.assert_equal(clock, [1716820347000001, 1716820347800000])
        self.assertEqual(sensitivity["800000"], 0)
        path.write_text("frame_id,timestamp\n0,1.0000004\n1,1.8000001\n")
        self.assertEqual(m.tune_clock(path)[1]["800000"], 1)
        path.write_text("frame_id,timestamp\n0,1.0000004\n1,1.0000004\n")
        with self.assertRaises(ValueError):
            m.tune_clock(path)

    def test_invalid_cadence_and_trailer_alias(self):
        p = Path("rdb1.sqlite")
        fixture_database(p, "rdb1")
        with closing(sqlite3.connect(p)) as db:
            db.execute("UPDATE rdb1_10 SET TIMESTAMP=TIMESTAMP*1000")
            db.execute("UPDATE rdb1_11 SET TRAILER_ID=2")
            db.commit()
        with closing(m.database(p)) as db:
            with self.assertRaisesRegex(ValueError, "cadence"):
                m.fit_rows(db, "rdb1_10")
            with self.assertRaisesRegex(ValueError, "trailer class"):
                m.fit_rows(db, "rdb1_11")

    def test_fit_integrity_clock_and_private_outputs(self):
        paths = [Path(site + ".sqlite") for site in m.DATABASES]
        for p in paths:
            fixture_database(p, p.stem)
        manifest = receipt(paths)
        with closing(m.database(paths[0])) as db:
            self.assertEqual(db.execute("PRAGMA query_only").fetchone(), (1,))
            self.assertEqual(db.execute("PRAGMA trusted_schema").fetchone(), (0,))
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM rdb1_10")
            self.assertEqual(len(m.tables(db, "rdb1", 23, 0)[1]), 2)
            with self.assertRaises(ValueError):
                m.fit_rows(db, 'rdb1_10"')
        out = Path("fit")
        index = m.build("fit", manifest, out, limit=1)
        self.assertEqual(index, m.build("fit", manifest, Path("repeat"), limit=1))
        self.assertEqual(out.stat().st_mode & 0o777, 0o700)
        self.assertEqual(len(index["recordings"]), 7)
        self.assertEqual(index["recordings"][0]["quality"]["trailer_rows"], 440)
        x = m.combine(out, "fit", "x")
        y = m.combine(out, "fit", "y")
        self.assertEqual(x["frame_us"][0], 2_802_800)
        self.assertEqual(len(x["scene"]), len(y["truth"]))
        np.testing.assert_equal(np.unique(x["scene"]), np.arange(7))
        with self.assertRaises(ValueError):
            m.combine(out, "tune", "x")
        with self.assertRaises(FileExistsError):
            m.build("fit", manifest, out, limit=1)
        truncated = {**index, "recordings": index["recordings"][:-1]}
        (out / "index.json").write_text(records.encode(truncated))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            m.combine(out, "fit", "x")
        (out / "index.json").write_text(records.encode(index))
        (out / "000000-y.npz").write_bytes(b"stale")
        m.combine(out, "fit", "x")
        with self.assertRaisesRegex(ValueError, "archive mismatch"):
            m.combine(out, "fit", "y")
        paths[0].write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "invalid receipt"):
            m.sources(manifest, "fit")
        with self.assertRaisesRegex(ValueError, "unexpected members"):
            m.sources(manifest, "tune")

    @patch.object(m, "SEQUENCES", ("0059", "0060", "0061"))
    def test_tune_group_and_scope(self):
        for folder in ("combined", "labels", "timestamps"):
            Path(folder).mkdir()
        Path(m.MAPPING).write_text(
            "lidar_seq_id,rgbt_seq_id\n0059,R1\n0060,R1\n0061,R2\n"
        )
        xml = Path("sequences.xml")
        xml.write_text(
            "<sequences>"
            + "".join(
                f"<seq><lidar_seq_id>{k}</lidar_seq_id><location>3</location></seq>"
                for k in m.SEQUENCES
            )
            + "</sequences>"
        )
        for key, start in zip(m.SEQUENCES, (0, 50, 66), strict=True):
            Path(f"timestamps/{key}.txt").write_text(
                "frame_id,timestamp\n"
                + "".join(f"{i},{start + i / 5:.1f}\n" for i in range(41))
            )
            Path(f"labels/{key}.txt").write_text(
                "".join(
                    f"{i} {k} Car 0 0 0 0 0 0 0 0 0 0 {i + k * 20} 0 0 0 0\n"
                    for i in range(41)
                    for k in (1, 2)
                )
            )
        files = [xml, Path(m.MAPPING), *Path().glob("*/*.txt")]
        manifest = receipt(files)
        result = m.build("tune", manifest, Path("tune"))
        self.assertEqual({r["group"] for r in result["recordings"]}, {"visit-0059"})
        self.assertEqual(result["totals"]["starts"], 42)
        self.assertEqual(len(m.combine(Path("tune"), "tune", "x")["pool"]), 42)
        last = Path("timestamps/0061.txt")
        original = last.read_text()
        last.write_text(original.replace("0,66.0", "0,58.0"))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            m.visits(Path())
        last.write_text(original)
        with self.assertRaisesRegex(ValueError, "subsampling"):
            m.build("tune", manifest, Path("smaller"), limit=1)
        xml.write_text(xml.read_text().replace("<location>3", "<location>2"))
        with self.assertRaisesRegex(ValueError, "location"):
            m.build("tune", receipt(files), Path("wrong"))
        manifest.write_text('{"labels/0058.txt":"forbidden"}')
        with patch.object(
            records, "digest", side_effect=AssertionError("opened a forbidden file")
        ):
            with self.assertRaisesRegex(ValueError, "members"):
                m.sources(manifest, "tune")
