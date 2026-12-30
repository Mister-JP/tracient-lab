import unittest

import numpy as np

from lab.scene_samples import examples, scene_inputs


class SceneSamples(unittest.TestCase):
    def make(self, drop=(), invalid=(), outlier=0, length=61):
        i = np.r_[np.arange(length), np.arange(11)]
        a = np.r_[np.full(length, 3), np.full(11, 1)]
        k = np.where(np.isin(i, invalid) & (a == 3), 3, 0)
        xy = np.stack([i * 0.1 + 1e6 + (i > 10) * outlier, a], -1)
        take = ~np.isin(i, drop)
        return examples(
            i[take] * 100_000,
            a[take],
            k[take],
            xy[take],
            np.array([1_000_000]),
            100_000,
        )

    def test_short_neighbor_does_not_need_future(self):
        d, m = self.make()
        self.assertEqual(m["starts"], 2)
        self.assertEqual(m["eligible"], 1)
        np.testing.assert_array_equal(d["kind"], [[0, 0, 3]])
        np.testing.assert_allclose(d["x"][0, 1, -1], [0, -2])
        np.testing.assert_allclose(d["x"][0, 0, :, 0], np.linspace(-1, 0, 6))
        np.testing.assert_allclose(d["y"][0, :, 0], [1, 2, 3, 5])
        self.assertTrue(d["known"].all())
        changed, _ = self.make(outlier=200)
        np.testing.assert_array_equal(changed["x"], d["x"])

    def test_broken_history_and_future(self):
        for gap in [(5,), (15,)]:
            self.assertFalse(self.make(drop=gap)[1]["eligible"])
            self.assertFalse(self.make(invalid=gap)[1]["eligible"])
        out, _ = self.make(length=41)
        np.testing.assert_array_equal(out["known"], [[True, True, True, False]])
        np.testing.assert_array_equal(out["y"][0, -1], [0, 0])

    def test_jittered_clock_and_reset(self):
        t = np.arange(62) * 100100
        xy = np.column_stack((t * 1e-6, np.zeros_like(t)))
        us = np.tile(t, 2)
        a = np.repeat([0, 1], len(t))
        d, _ = examples(us, a, a, np.tile(xy, (2, 1)), np.array([t[10]]), 100100)
        np.testing.assert_allclose(d["x"][:, 0, 0, 0], -1)
        np.testing.assert_allclose(d["y"][:, :, 0], [[1, 2, 3, 5]] * 2)
        with self.assertRaises(ValueError):
            examples(us, a * 0, a, np.tile(xy, (2, 1)), np.array([t[10]]), 100100)

    def test_order_distance_and_mask(self):
        h = np.zeros((5, 6, 2))
        h[:, :, 0] = np.array([12, -2, 2, 41, 0])[:, None]
        x, k = scene_inputs(h, [0, 1, 2, 0, 0])
        np.testing.assert_array_equal(k[-1], [0, 1, 2])
        np.testing.assert_array_equal(k[3], [0, 0, 3])
        np.testing.assert_array_equal(x[3, 2], 0)
        with self.assertRaises(ValueError):
            scene_inputs(h, [0, 1, 0, 0, 3])
