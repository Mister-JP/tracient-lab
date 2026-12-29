"""Known answers from invented cameras and tiny local synthetic MP4s only."""

from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
import json
import os
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from lab import camera_stream as cs
from lab.camera_geometry import fuse, locate

NAME = next(iter(cs.vision_pilot.WEIGHTS))


def metadata(device=1):
    # A downward camera 8 m above zero, displaced along x.
    return dict(
        deviceId=device,
        sessionId=10,
        experimentId=4,
        type="camera",
        fps=30.005,
        intrinsic=[[40, 0, 32], [0, 40, 24], [0, 0, 1]],
        distortion=[[0.0] * 5],
        rvec=[[pi], [0], [0]],
        tvec=[[-2], [0], [8]],
        extrinsic=[[1, 0, 0, 2], [0, -1, 0, 0], [0, 0, -1, 8], [0, 0, 0, 1]],
    )


def camera(device=1, **changes):
    return cs.calibration(metadata(device) | changes, device, 10, width=64, height=48)


class Geometry(unittest.TestCase):
    def test_fallback_refused_before_loading(self):
        with patch.dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1"):
            with self.assertRaisesRegex(ValueError, "fallback forbidden"):
                cs._load(None, NAME)

    def test_distorted_off_axis(self):
        # Independent hand projection with a normalized ray (1/4, 1/8, 1).
        cam = camera(distortion=[[0.1, 0, 0.01, -0.02, 0]])
        x, y = 0.25, 0.125
        r = x * x + y * y
        u = 32 + 40 * (x * (1 + 0.1 * r) + 0.02 * x * y - 0.02 * (r + 2 * x * x))
        v = 24 + 40 * (y * (1 + 0.1 * r) + 0.01 * (r + 2 * y * y) - 0.04 * x * y)
        np.testing.assert_allclose(cam.project([4, -1, 0]), [u, v], atol=1e-9)
        np.testing.assert_allclose(cam.intersect([u, v], 0)[0], [4, -1], atol=1e-8)

    def test_invalid_geometry(self):
        for change in (
            dict(sessionId=1),
            dict(type="lidar"),
            dict(fps=30),
            dict(extrinsic=np.eye(4)),
            dict(tvec=[-2, 0, 8]),
            dict(distortion=[[float("nan")] * 5]),
            dict(intrinsic=np.eye(3)),
        ):
            with self.assertRaises(ValueError):
                camera(**change)
        cam = camera()
        for point in ([2, 0, 8], [2, 0, 9], [18, 0, 0]):
            self.assertIsNone(cam.project(point))
        self.assertEqual(cam.visibility([2, 0, 9])[1], "behind")
        self.assertEqual(cam.visibility([18, 0, 0])[1], "outside")
        # Extreme ray folds right back to the principal point with k1 = -1.
        self.assertIsNone(camera(distortion=[[-1, 0, 0, 0, 0]]).project([10, 0, 0]))
        self.assertEqual(cam.intersect([64, 24], 0)[1], "outside")
        self.assertEqual(cam.intersect([32, 24], 9)[1], "behind")
        side = camera(
            rvec=[[pi / 2], [0], [0]],
            tvec=[[-2], [8], [0]],
            extrinsic=[[1, 0, 0, 2], [0, 0, 1, 0], [0, -1, 0, 8], [0, 0, 0, 1]],
        )
        self.assertEqual(side.intersect([32, 24], 0)[1], "parallel")
        # 30 cm plane error magnified to 6 m near the horizon.
        a, b = (side.intersect([32, 26], z)[0] for z in (-2.2, -1.9))
        self.assertAlmostEqual(a[1] - b[1], 6.0)

    def test_box_targets(self):
        cam = camera()
        detections = cs._boxes(
            [[38, 20, 46, 28], [1, 2, 6, 48], [3, 3, 5, 5], [2, 2, 4, 4]],
            [3, 1, 17, 3],
            [0.5, 0.7, 0.8, 0.49],
            cam,
            11,
        )
        self.assertEqual(len(detections), 3)
        bottom, rejected = locate(cam, detections, "bottom", -2.2)
        self.assertEqual([r["reason"] for r in rejected], ["outside", "other_class"])
        np.testing.assert_allclose(bottom[0]["xy"], [2 + 10.2 / 4, -1.02])
        center, _ = locate(cam, detections, "center", -2.2)
        np.testing.assert_allclose(
            center[0]["xy"], [2 + (10.2 - 0.75) / 4, 0], atol=1e-9
        )
        for box, label, p in (
            ([1, 2, 65, 8], 3, 0.1),
            ([1, 1, 1, 1], 2, 0.4),
            ([1, 1, 2, 2], 0, 0.9),
            ([1, 1, 2, 2], 2, float("nan")),
        ):
            with self.assertRaises(ValueError):
                cs._boxes([box], [label], [p], cam, 11)
        with self.assertRaises(ValueError):
            cs._boxes([], [], [0.2], cam, 11)

    def test_fusion_assignment(self):
        def a(i, x, k="person"):
            return dict(members=[i], kind=k, xy=[x, 0], score=0.7, disagreement_m=None)

        left = [a("a", 0), a("b", 1.5), a("c", 7)]
        right = [a("x", 0.4), a("y", -2), a("z", 7, "motor"), a("w", 9.001)]
        both = fuse(left, right)
        self.assertEqual(
            [o["members"] for o in both], [["a", "y"], ["b", "x"], ["c"], ["z"], ["w"]]
        )
        self.assertEqual(both[0]["xy"], [-1.0, 0.0])
        self.assertEqual(fuse([], right), right)
        self.assertEqual(fuse([], []), [])
        with self.assertRaises(ValueError):
            fuse(left, left)
        self.assertEqual(
            fuse(left[:1], [a("x", 1), a("y", -1)])[0]["members"], ["a", "x"]
        )


def movie(folder, device):
    path = folder / f"{device}.mp4"
    writer = cv.VideoWriter(
        str(path), cv.CAP_FFMPEG, cv.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48)
    )
    try:
        if not writer.isOpened():
            raise RuntimeError("synthetic MP4 encoder unavailable")
        for n in range(18):
            # Make camera and frame number independently legible after compression.
            image = np.empty((48, 64, 3), np.uint8)
            image[:] = [20, device * 65, 12 * n]
            writer.write(image)
    finally:
        writer.release()
    return cs.Clip(camera(device), path, sha256(path.read_bytes()).hexdigest(), 18)


class Stream(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.clips = [movie(self.folder, device) for device in (1, 2)]
        self.events = []
        self.requests = [
            dict(window=0, tick=t, t_us=t * 200_000, clock=clock, frame=index)
            for t, values in enumerate(((0, 0), (6, 7), (12, 13)))
            for clock, index in zip(("container", "metadata"), values)
        ]
        self.seen = []

        def fake(rgb):
            r, g, b = rgb[0, 0]
            self.assertLess(abs(int(b) - 20), 8)
            self.seen.append((round(int(g) / 65), round(int(r) / 12)))
            if r < 10:
                return [], [], []
            return [[24, 16, 40, 32]], [3], [0.9]

        self.loader = self.enterContext(patch.object(cs, "_load", return_value=fake))

    def rows(self, clips=None):
        with patch.object(cs, "schedule", return_value=self.requests):
            yield from cs.observe(
                clips or self.clips, self.folder, NAME, emit=self.events.append
            )

    def test_calendar(self):
        entries = list(cs.schedule())
        self.assertEqual(len(entries), 480)
        self.assertEqual(len({row["frame"] for row in entries}), 420)
        self.assertEqual(
            [entries[i]["frame"] for i in (0, 1, 121, 241, 361, 479)],
            [1800, 1800, 7201, 13202, 21603, 21957],
        )
        for r in entries:
            milli_fps = 30005 if r["clock"] == "metadata" else 30000
            self.assertEqual(r["frame"], r["t_us"] * milli_fps // 1_000_000_000)
            self.assertAlmostEqual(
                r["age_us"], r["t_us"] - r["frame"] * 1e9 / milli_fps, places=5
            )
            self.assertGreaterEqual(r["age_us"], 0)

    def test_causal_decode_and_reuse(self):
        rows = self.rows()
        first = next(rows)
        self.assertEqual(self.seen, [(1, 0), (2, 0)])
        self.assertEqual(first["views"]["1"]["missing"], "none_at_threshold")
        first["views"].clear()
        shared = next(rows)
        self.assertTrue(shared["reused"])
        self.assertEqual(len(shared["views"]), 2)
        self.assertEqual(len(self.seen), 2)
        more = list(rows)
        self.assertEqual(self.seen, [(d, i) for i in (0, 6, 7, 12, 13) for d in (1, 2)])
        self.assertEqual(len(more[-1]["variants"]), 6)
        self.assertEqual(
            more[-1]["variants"][0]["observations"]["fused"][0]["members"],
            ["1/13/0", "2/13/0"],
        )
        self.assertEqual(sum(e.get("cold", False) for e in self.events), 1)
        self.assertEqual(self.events[-1]["unique_pairs"], 5)
        self.assertTrue(all(e["elapsed_ns"] >= 0 for e in self.events))
        json.dumps([more, self.events], allow_nan=False)

    def test_bad_timestamp_is_fatal_before_inference(self):
        with ExitStack() as stack:
            reader = cs._Reader(self.clips[0], stack)
            real = reader.cap

            class WrongClock:
                def grab(self):
                    return real.grab()

                def get(self, key):
                    return 1 if key == cv.CAP_PROP_PTS else real.get(key)

            reader.cap = WrongClock()
            with self.assertRaisesRegex(ValueError, "timing or frame index"):
                reader.advance(0)
            self.assertEqual(reader.index, -1)

    def test_prefix_independent_of_future_requests(self):
        def states(rows):
            return [
                (
                    r["clock"],
                    r["frame"],
                    [v["observations"] for v in r["variants"]],
                    [v["rgb_sha256"] for v in r["views"].values()],
                )
                for r in rows
            ]

        long = states(self.rows())
        self.requests = self.requests[:3]
        self.assertEqual(states(self.rows()), long[:3])

    def test_reject_changed_and_duplicate(self):
        a, b = self.clips
        for bad in (
            replace(b, frames=19),
            replace(b, sha256="0" * 64),
            replace(a, camera=b.camera),
        ):
            with self.assertRaises(ValueError):
                list(self.rows([a, bad]))
        self.loader.assert_not_called()
        rows = self.rows()
        next(rows)
        with b.path.open("ab") as f:
            f.write(b"extra")
        with self.assertRaisesRegex(ValueError, "changed video"):
            list(rows)

    def test_decoder_and_failure_evidence(self):
        with ExitStack() as stack:
            reader = cs._Reader(self.clips[0], stack)
            reader.advance(2)
            with self.assertRaises(ValueError):
                reader.advance(2)
            with self.assertRaises(ValueError):
                reader.advance(18)
        self.requests = self.requests[-1:]
        self.loader.return_value = lambda x: ([], [3], [])
        with self.assertRaises(ValueError):
            list(self.rows())
        self.assertEqual(self.events[-3]["stage"], "preroll")
        self.assertEqual(self.events[-1]["stage"], "infer")
        self.assertEqual(self.events[-1]["error"], "ValueError")
        self.assertGreaterEqual(self.events[-1]["elapsed_ns"], 0)


if __name__ == "__main__":
    unittest.main()
