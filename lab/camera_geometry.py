"""Native distorted pinhole geometry and two-view baseline in metres."""

from dataclasses import dataclass
from math import dist

import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment

from .vision_pilot import require

# COCO class -> coarse matching family and assumed box centre height (m).
ROAD = {
    1: ("person", 0.85),
    2: ("bicycle", 0.55),
    3: ("motor", 0.75),
    4: ("motor", 0.60),
    6: ("motor", 1.5),
    8: ("motor", 1.5),
}
GROUND = (-2.2, -2.5, -1.9)
GATE = 2.0


def matrix(value, shape):
    a = np.asarray(value)
    require(
        a.shape == shape and a.dtype.kind in "iuf" and np.isfinite(a).all(),
        "invalid calibration or point",
    )
    return a.astype(np.float64)


def calibration(record, device, session, experiment=4, width=1640, height=1232):
    """Validate a single sensor record selected by the locked manifest."""
    for field, value in (
        ("deviceId", device),
        ("sessionId", session),
        ("experimentId", experiment),
    ):
        require(type(record[field]) is int and record[field] == value, "wrong sensor")
    require(record["type"] == "camera" and record["fps"] == 30.005, "sensor or clock")
    K = matrix(record["intrinsic"], (3, 3))
    D = matrix(record["distortion"], (1, 5))
    R = cv.Rodrigues(matrix(record["rvec"], (3, 1)))[0]
    t = matrix(record["tvec"], (3, 1)).ravel()
    inverse = matrix(record["extrinsic"], (4, 4))
    require(
        type(width) is int
        and type(height) is int
        and 0 < K[0, 2] < width
        and 0 < K[1, 2] < height
        and min(K[0, 0], K[1, 1]) > 0
        and K[0, 1] == K[1, 0] == 0
        and np.array_equal(K[2], [0, 0, 1]),
        "intrinsics",
    )
    direct = np.eye(4)
    direct[:3, :3], direct[:3, 3] = R, t
    require(
        np.allclose(direct @ inverse, np.eye(4), atol=1e-9, rtol=0),
        "transform direction",
    )
    return Camera(str(device), width, height, K, D, R, t, -R.T @ t)


@dataclass(frozen=True)
class Camera:
    name: str
    width: int
    height: int
    K: np.ndarray
    D: np.ndarray
    R: np.ndarray
    t: np.ndarray
    origin: np.ndarray

    def _inside(self, uv):
        return 0 <= uv[0] < self.width and 0 <= uv[1] < self.height

    def _pixel(self, ray):
        zero = np.zeros(3)
        return cv.projectPoints(ray, zero, zero, self.K, self.D)[0].reshape(2)

    def _ray(self, uv):
        # Reject non-convergence and points on a folded outer distortion branch.
        xy = cv.undistortPoints(
            uv.reshape(1, 1, 2),
            self.K,
            self.D,
            criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 60, 1e-9),
        )
        ray = np.append(xy, 1.0)
        if np.isfinite(ray).all() and dist(uv, self._pixel(ray)) <= 1e-4:
            return ray

    def project(self, xyz):
        return self.visibility(xyz)[0]

    def visibility(self, xyz):
        """Return (pixel, rejection reason). In-frame does not imply unoccluded."""
        position = self.R @ matrix(xyz, (3,)) + self.t
        if position[2] <= 1e-8:
            return None, "behind"
        direction = position / position[2]
        uv = self._pixel(direction)
        if not self._inside(uv):
            return None, "outside"
        ray = self._ray(uv)
        if ray is None or dist(direction, ray) > 1e-6:
            return None, "lens_inverse"
        return uv.tolist(), None

    def intersect(self, pixel, z):
        uv = matrix(pixel, (2,))
        require(np.isfinite(z), "plane")
        if not self._inside(uv):
            return None, "outside"
        ray = self._ray(uv)
        if ray is None:
            return None, "lens_inverse"
        direction = self.R.T @ ray
        if abs(direction[2]) <= 1e-8:
            return None, "parallel"
        depth = (z - self.origin[2]) / direction[2]
        if depth <= 1e-8:
            return None, "behind"
        xy = self.origin[:2] + depth * direction[:2]
        require(np.isfinite(xy).all(), "nonfinite intersection")
        return xy.tolist(), None


def locate(camera, detections, method, ground_m):
    """Return usable proposals and a reason for each rejected box."""
    require(method in ("center", "bottom") and ground_m in GROUND, "projection choice")
    observations, rejected = [], []
    for d in detections:
        ident = d["id"]
        if d["coco"] not in ROAD:
            rejected.append(dict(id=ident, reason="other_class"))
            continue
        kind, offset = ROAD[d["coco"]]
        x, y, u, v = d["box"]
        center = method == "center"
        pixel = [(x + u) / 2, (y + v) / 2 if center else v]
        xy, reason = camera.intersect(pixel, ground_m + (offset if center else 0))
        if reason:
            rejected.append(dict(id=ident, reason=reason))
        else:
            observations.append(
                dict(
                    xy=xy,
                    kind=kind,
                    score=d["score"],
                    members=[ident],
                    disagreement_m=None,
                )
            )
    return observations, rejected


def fuse(left, right):
    """Maximum cardinality then minimum distance for compatible pairs, keep singles."""
    ids = [row["members"][0] for row in left + right]
    require(
        len(set(ids)) == len(ids)
        and all(len(row["members"]) == 1 for row in left + right),
        "nonunique detections",
    )
    n, m = len(left), len(right)
    if not n or not m:
        return left + right
    # A dummy costs more than all possible real matches combined.
    costs = np.full((n, m + n), (min(n, m) + 1) * GATE)
    costs[:, :m] = np.inf
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            delta = dist(a["xy"], b["xy"])
            require(np.isfinite(delta), "nonfinite distance")
            if a["kind"] == b["kind"] and delta <= GATE:
                costs[i, j] = delta
    rows, cols = linear_sum_assignment(costs)
    fused = []
    for i, j in zip(rows, cols, strict=True):
        a = left[i]
        if j >= m:
            fused.append(a)
            continue
        b = right[j]
        fused.append(
            dict(
                xy=[(x + y) / 2 for x, y in zip(a["xy"], b["xy"], strict=True)],
                kind=a["kind"],
                score=min(a["score"], b["score"]),
                members=a["members"] + b["members"],
                disagreement_m=float(costs[i, j]),
            )
        )
    used = set(cols)
    return fused + [row for j, row in enumerate(right) if j not in used]
