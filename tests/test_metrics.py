import unittest
import numpy as np
from lab import fixtures, metrics


class Scoring(unittest.TestCase):
    def setUp(self):
        self.s = dict(
            y=np.array([[1], [1], [0], [0], [0]]),
            known=np.array([True] * 4 + [False]),
            available=np.array([True, False, True, True, True]),
            night=np.array([False] * 4 + [True]),
            site=np.array(["x"] * 5),
            group=np.array(list("aabbc")),
        )
        self.p = np.array([[0.5], [1], [0.99], [0], [0]])

    def test_no_input_and_unknown(self):
        m = metrics.score(self.s, self.p, None)
        self.assertEqual(
            (m["score"], m["coverage"], m["conditional"]), (0.5, 0.75, 2 / 3)
        )
        self.assertEqual(
            (m["positive"]["recall"], m["missed_positive"], m["confident_errors"]),
            (0.5, 1, 1),
        )
        self.assertEqual(sum(b["count"] for b in m["calibration"]), 3)
        self.assertIsNone(m["by_light"]["night"]["score"])
        self.assertIsNone(m["by_light"]["night"]["positive"]["precision"])

    def test_distance_and_paired(self):
        p = np.repeat(self.s["y"], 2, axis=1)
        self.s["y"] = p.copy()
        p[0] += np.array([3, 4])
        m = metrics.score(self.s, p, 5)
        self.assertEqual((m["hits"], m["known"], m["median"]), (3, 4, 0))
        d = metrics.paired(self.s, p, p + 10, 5)
        self.assertEqual(
            (d["wins"], d["losses"], d["ties"], d["case_gain"]), (3, 0, 1, 0.75)
        )
        self.assertEqual(d["groups"], 2)

    def test_invalid(self):
        for p in [self.p[1:], self.p + 1, self.p * np.nan]:
            with self.assertRaises(ValueError):
                metrics.score(self.s, p, None)

    def test_future_is_not_in_fixture(self):
        s = fixtures.sample("S6", "val")
        self.assertTrue((s["arrival"] < s["issue"][:, None]).all())
        self.assertEqual(s["y"].shape[1], 2)
        self.assertFalse(s["available"][13])
        self.assertTrue(s["known"][13])
