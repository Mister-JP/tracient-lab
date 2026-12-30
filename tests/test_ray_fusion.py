"""Invented distorted cameras and boxes only."""

from copy import deepcopy
from math import dist
import unittest

import numpy as np

from lab.camera_geometry import Camera, GATE, ROAD, fuse, locate
from lab.camera_tracks import _Bank, _check
from lab.ray_fusion import fuse_rays


def camera(name, x):
    # Oblique cameras looking down the y axis. Different off-axis distortion
    # and non-square pixels expose rotation, lens and focal-length mistakes.
    origin = np.array([x, -12.0, 6.0])
    c, s = np.cos(0.5), np.sin(0.5)
    rotation = np.array([[1, 0, 0], [0, -s, -c], [0, c, -s]])
    k = np.array([[880.0, 0, 640], [0, 960, 360], [0, 0, 1]])
    d = np.array([[-0.2 if name == "6" else 0.1, 0.01, 0.004, -0.002, 0]])
    return Camera(name, 1280, 720, k, d, rotation, -rotation @ origin, origin)


def scene(baseline=10.0):
    return {"6": camera("6", -baseline / 2), "7": camera("7", baseline / 2)}


def box(cam, xyz, ordinal=0, coco=3, size=50):
    x, y = cam.project(xyz)
    r = size / 2
    return dict(
        id=f"{cam.name}/0/{ordinal}",
        box=[x - r, y - r, x + r, y + r],
        coco=coco,
        score=0.83 if cam.name == "6" else 0.92,
    )


def control(cams, views, ground=-2.2):
    return fuse(*(locate(cams[k], views[k], "center", ground)[0] for k in ("6", "7")))


class RayFusion(unittest.TestCase):
    def setUp(self):
        self.cams = scene()
        self.xyz = [1.2, 3.0, -1.15]
        self.views = {k: [box(c, self.xyz)] for k, c in self.cams.items()}

    def test_recovers_height_error_in_either_direction(self):
        for ground in (-2.2, -1.9, -2.5):
            for offset in (-0.25, 0.25):
                xyz = [1.2, 3.0, ground + ROAD[3][1] + offset]
                views = {k: [box(c, xyz)] for k, c in self.cams.items()}
                initial = control(self.cams, views, ground)[0]
                result = fuse_rays(self.cams, views, ground)[0]
                error = dist(initial["xy"], xyz[:2])
                self.assertGreater(error, 0.4)
                self.assertLess(dist(result["xy"], xyz[:2]), 0.25 * error)

    def test_exact_plane_and_view_symmetry(self):
        for coco, (_, h) in ROAD.items():
            xyz = [0.8, 3.0, -2.2 + h]
            views = {k: [box(c, xyz, coco=coco)] for k, c in self.cams.items()}
            xy = fuse_rays(self.cams, views)[0]["xy"]
            np.testing.assert_allclose(xy, xyz[:2], atol=1e-8)

        def reverse(values):
            return {"6": values["7"], "7": values["6"]}

        a = fuse_rays(self.cams, self.views)
        b = fuse_rays(reverse(self.cams), reverse(self.views))
        np.testing.assert_allclose(a[0]["xy"], b[0]["xy"], atol=1e-9)

    def test_preserves_matching_metadata_rejections_and_singletons(self):
        a, b = self.cams.values()
        views = {
            "6": [
                box(a, self.xyz),
                box(a, [2.1, 3, -1.45], 1),
                box(a, [0, 3, -1], 2, 1),
            ],
            "7": [
                box(b, [2.1, 3, -1.45]),
                box(b, self.xyz, 1),
                box(b, [0, 3, -1], 2, 2),
            ],
        }
        views["6"].append(box(a, self.xyz, 3, 99))
        views["7"].append(dict(box(b, self.xyz, 3), box=[2000, 2000, 2010, 2010]))
        original = deepcopy(views)
        before = control(self.cams, views)
        after = fuse_rays(self.cams, views)
        self.assertEqual(views, original)
        self.assertEqual(len(after), 4)
        self.assertEqual(after[0]["members"], ["6/0/0", "7/0/1"])
        self.assertEqual(len(_check(after, "fused", 0)), 6)
        self.assertEqual(len(_Bank().step(0, after)["tracks"]), 4)
        for old, new in zip(before, after, strict=True):
            if len(old["members"]) == 2:
                old["xy"] = new["xy"]
            self.assertEqual(old, new)
        for key in self.views:
            single = {**self.views, key: []}
            self.assertEqual(fuse_rays(self.cams, single), control(self.cams, single))
        self.assertEqual(fuse_rays(self.cams, {"6": [], "7": []}), [])

    def test_degenerate_or_conflicting_geometry(self):
        for baseline in (0.0, 1e-5):
            cams = scene(baseline)
            views = {k: [box(c, self.xyz)] for k, c in cams.items()}
            self.assertEqual(fuse_rays(cams, views), control(cams, views))
        self.views["6"][0]["coco"] = 4
        before = control(self.cams, self.views)
        self.assertEqual(len(before), 1)
        self.assertEqual(fuse_rays(self.cams, self.views), before)

    def test_diverging_rays_keep_the_matched_control(self):
        for baseline in (0.0, 0.3):
            cams = scene(baseline)
            views = {
                "6": [box(cams["6"], [-0.6, 3.0, -1.45])],
                "7": [box(cams["7"], [0.5, 3.1, -1.45])],
            }
            before = control(cams, views)
            self.assertEqual(len(before), 1)
            self.assertEqual(fuse_rays(cams, views), before)

    def test_crop_falls_back_on_all_sides(self):
        for key, axis, border, y in (
            ("6", 0, 1280, 3),
            ("7", 0, 0, 3),
            ("6", 1, 0, 3),
            ("7", 1, 720, -1),
        ):
            xyz = [1.2, y, -1.15]
            views = {k: [box(c, xyz)] for k, c in self.cams.items()}
            edges = views[key][0]["box"]
            centre = (edges[axis] + edges[axis + 2]) / 2
            radius = abs(centre - border)
            edges[axis], edges[axis + 2] = centre - radius, centre + radius
            before = control(self.cams, views)
            self.assertEqual(len(before), 1)
            self.assertEqual(fuse_rays(self.cams, views), before)

    def test_uncertainty_and_inconsistent_rays_reduce_correction(self):
        movements = []
        for size, shift in ((25, 0), (250, 0), (25, 30)):
            views = {k: [box(c, self.xyz, size=size)] for k, c in self.cams.items()}
            edges = views["7"][0]["box"]
            edges[1] += shift
            edges[3] += shift
            before = control(self.cams, views)
            self.assertEqual(len(before), 1)
            movements.append(
                dist(before[0]["xy"], fuse_rays(self.cams, views)[0]["xy"])
            )
        self.assertGreater(movements[0], movements[1])
        self.assertLess(movements[2], 0.2 * movements[0])

    def test_bounded_correction(self):
        for dx in range(-80, 81, 10):
            for dy in range(-35, 36, 10):
                views = deepcopy(self.views)
                edges = views["7"][0]["box"]
                edges[:] = [x + d for x, d in zip(edges, [dx, dy, dx, dy], strict=True)]
                before = control(self.cams, views)
                after = fuse_rays(self.cams, views)
                for a, b in zip(before, after, strict=True):
                    self.assertLessEqual(dist(a["xy"], b["xy"]), GATE / 2 + 1e-10)
