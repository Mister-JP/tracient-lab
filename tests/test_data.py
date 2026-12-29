"""Synthetic data-contract tests. All archives live in a temporary directory."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from lab import data


def fixture(tag="a", offset=0):
    x = np.arange(24, dtype=np.float32).reshape(6, 2, 2) + offset
    x[[1, 5]] = 0
    return dict(
        x=x,
        y=np.array([[0], [1], [0], [1], [0], [0]], np.float32),
        case=np.array([f"{tag}{i}" for i in range(6)]),
        group=np.array([tag + s for s in "112233"]),
        site=np.array([tag + s for s in "北北北北南南"]),
        known=np.array([True, True, True, True, False, False]),
        available=np.array([True, False, True, True, True, False]),
        night=np.array([False, True, False, True, False, True]),
        time=np.tile([10, 20], (6, 1)).astype(np.int64),
        arrival=np.tile([25, 20], (6, 1)).astype(np.int64),
        issue=np.full(6, 25, np.int64),
        concept=np.array([1, 1, 0, 0, 1, 0], np.float32),
        nuisance=np.array([0, 1, 1, 0, 0, 1], np.float32),
    )


class DataTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "cases.npz"

    def digest(self):
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def load(self, split, task="binary"):
        np.savez_compressed(self.path, **split)
        return data.load(self.path, self.digest(), task)

    def test_roundtrip_and_arrival_reordering(self):
        split = fixture()
        np.savez(self.path, **split)
        loaded = data.load(str(self.path), self.digest(), "binary")
        for key, array in split.items():
            np.testing.assert_array_equal(loaded[key], array, strict=True)
        single = {k: v[:1] for k, v in split.items()}
        self.assertEqual(self.load(single)["x"].shape, (1, 2, 2))

    def test_digest_checked_before_parsing(self):
        self.path.write_bytes(b"broken")
        with patch("lab.data.zipfile.ZipFile") as parser:
            with self.assertRaisesRegex(ValueError, "digest"):
                data.load(self.path, "0" * 64, "binary")
            parser.assert_not_called()
        with self.assertRaisesRegex(ValueError, "NPZ"):
            data.load(self.path, self.digest(), "binary")

    def test_archive_members(self):
        split = fixture()
        for change in ({"extra": split["x"]}, {"site": split["site"].astype(object)}):
            with self.subTest(field=list(change)), self.assertRaises(ValueError):
                self.load(split | change)
        with self.assertRaises(ValueError):
            self.load({k: v for k, v in split.items() if k != "issue"})
        self.load(split)
        with zipfile.ZipFile(self.path, "a") as archive, self.assertWarns(UserWarning):
            archive.writestr("x.npy", b"")
        with self.assertRaisesRegex(ValueError, "exactly once"):
            data.load(self.path, self.digest(), "binary")

    def test_size_limits(self):
        self.load(fixture() | {"x": np.zeros((6, 2, 1000), np.float32)})
        with (
            patch("lab.data._LIMIT", 1),
            self.assertRaisesRegex(ValueError, "file exceeds"),
        ):
            data.load(self.path, self.digest(), "binary")
        with (
            patch("lab.data._LIMIT", self.path.stat().st_size),
            self.assertRaisesRegex(ValueError, "unpacked"),
        ):
            data.load(self.path, self.digest(), "binary")

    def test_header_size_checked_before_allocation(self):
        np.savez(self.path, **fixture())
        with zipfile.ZipFile(self.path) as archive:
            parts = {name: archive.read(name) for name in archive.namelist()}
        parts["x.npy"] = parts["x.npy"][:-1]
        with zipfile.ZipFile(self.path, "w") as archive:
            for name, payload in parts.items():
                archive.writestr(name, payload)
        with self.assertRaisesRegex(ValueError, "byte count"):
            data.load(self.path, self.digest(), "binary")

    def test_schema(self):
        split = fixture()
        for name, array in split.items():
            wrong = (
                array.astype(np.float64)
                if name not in ("case", "site", "group")
                else np.arange(6)
            )
            for invalid in (wrong, array[:-1], array[..., None]):
                with (
                    self.subTest(name=name, shape=invalid.shape),
                    self.assertRaises(ValueError),
                ):
                    self.load(split | {name: invalid})
        for key, invalid in (
            ("x", split["x"][:, :1]),
            ("x", split["x"][:, :, :1]),
            ("time", split["time"][:, :1]),
            ("y", np.tile(split["y"], (1, 2))),
            ("y", split["y"][:, :0]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load(split | {key: invalid})
        with self.assertRaises(ValueError):
            self.load(split, "unknown")

    def test_invalid_values(self):
        limit = np.iinfo(np.int64)
        for key, index, value in (
            ("case", 0, "a1"),
            ("site", 0, "a南"),
            ("group", 0, " "),
            ("case", 0, "x "),
            ("x", 0, np.inf),
            ("concept", 0, np.nan),
            ("nuisance", 0, 2),
            ("y", 0, np.nan),
            ("y", 0, 0.2),
            ("y", 4, 1),
            ("x", 1, 2),
            ("time", 0, [10, 10]),
            ("time", 0, [limit.max, limit.min]),
            ("arrival", 0, [9, 20]),
            ("arrival", 0, [26, 20]),
            ("issue", 0, 24),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                split = fixture()
                split[key][index] = value
                self.load(split)
        with self.assertRaisesRegex(ValueError, "usable"):
            self.load({k: v[[1, 4, 5]] for k, v in fixture().items()})

    def test_leakage(self):
        a, b, c = fixture(), fixture("b", 30), fixture("c", 60)
        data.disjoint(a, b, c)  # All have identical unavailable placeholders.
        for key in ("site", "group", "case"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                data.disjoint(a, b, c | {key: a[key]})
        for key in ("x", "y"):
            with self.assertRaisesRegex(ValueError, "dimensions"):
                data.disjoint(a, b | {key: b[key].repeat(2, axis=-1)})
        c["x"][4] = a["x"][0]  # Unknown label, changed clocks and signed zero.
        c["x"][4, 0, 0] = -0.0
        c["time"][4] -= 3
        with self.assertRaisesRegex(ValueError, "history"):
            data.disjoint(a, b, c)
        c["x"][4, 0, 0] = 0.01
        data.disjoint(a, b, c)

    def test_health(self):
        report = data.health(self.load(fixture()), "binary")
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["max_arrival_delay_ms"], 15)
        self.assertEqual(report["max_latest_capture_age_ms"], 5)
        totals = dict(
            cases=6,
            groups=3,
            sites=2,
            known=4,
            unknown=2,
            available=4,
            unavailable=2,
            usable=3,
            known_unavailable=1,
            positive=2,
            negative=2,
        )
        self.assertEqual({k: report[k] for k in totals}, totals)
        self.assertEqual(report["by_light"]["night"]["known_unavailable"], 1)
        self.assertEqual(report["by_site"]["a南"]["unknown"], 2)
        for dimension in ("by_site", "by_light"):
            for k in totals.keys() - {"groups", "sites"}:
                self.assertEqual(
                    sum(row[k] for row in report[dimension].values()), totals[k]
                )

    def test_clock_span(self):
        split = fixture()
        split["issue"][0] = np.iinfo(np.int64).max
        split["time"][0] = [np.iinfo(np.int64).min, -1]
        split["arrival"][0, 0] = split["issue"][0]
        report = data.health(self.load(split), "binary")
        self.assertEqual(report["max_arrival_delay_ms"], 2**64 - 1)
        self.assertEqual(report["max_latest_capture_age_ms"], 2**63)

    def test_regression_health(self):
        split = fixture()
        split["y"] = np.hstack([split["y"] * 3, split["y"] * -0.5])
        report = data.health(self.load(split, "regression"), "regression")
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["target_mean"], [1.5, -0.25])
        self.assertEqual(report["target_std"], [1.5, 0.25])
        self.assertIsNone(report["by_site"]["a南"]["target_mean"])

    def test_whole_groups(self):
        split = fixture()
        split["known"][:] = True
        reverse = {k: v[::-1] for k, v in split.items()}
        for seed in range(6):
            small = data.subset(split, 0.2, seed)
            half = data.subset(reverse, 0.5, seed)
            self.assertEqual(len(small["case"]), 2)
            self.assertEqual(len(set(small["group"])), 1)
            self.assertEqual(len(half["case"]), 4)
            self.assertLess(set(small["case"]), set(half["case"]))
            self.assertEqual(
                list(data.subset(split, 0.5, seed)["case"]), list(half["case"][::-1])
            )
        for k, v in data.subset(split, 1, 0).items():
            np.testing.assert_array_equal(v, split[k])
        split["known"][split["group"] == small["group"][0]] = False
        with self.assertRaisesRegex(ValueError, "usable"):
            data.subset(split, 0.2, seed)

    def test_bad_samples(self):
        for fraction in [0, -1, 1.1, np.inf, np.nan, True, "1"]:
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                data.subset(fixture(), fraction, 0)
        for seed in [-1, 0.5, None, True]:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                data.subset(fixture(), 1, seed)
