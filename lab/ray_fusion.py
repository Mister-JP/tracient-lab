"""Two-view position refinement with the centre-plane control's assignments."""

from math import hypot

import cv2 as cv
import numpy as np

from .camera_geometry import GATE, ROAD, fuse, locate

_VIEWS = ("6", "7")
_ZERO = np.zeros(3)


def _margin(camera, box):
    """Fade out over the last tenth of a box before a frame edge."""
    x, y, u, v = box
    return min(
        1.0,
        (min(x, camera.width - u) - 1) / max(1, 0.1 * (u - x)),
        (min(y, camera.height - v) - 1) / max(1, 0.1 * (v - y)),
    )


def _normals(camera, box, point):
    # The two image derivatives are normals to the calibrated centre ray.
    # Evaluate at the original plane depth, including local lens magnification.
    local = camera.R @ (point - camera.origin)
    _, jac = cv.projectPoints(local, _ZERO, _ZERO, camera.K, camera.D)
    normals = jac[:, 3:6] @ camera.R  # translation derivatives, px/world metre
    x, y, u, v = box
    sigma = np.hypot(2.0, 0.05 * np.array([u - x, v - y]))
    return normals / sigma[:, None]


def _refine(cameras, detections, points, control, ground):
    heights = [ROAD[d["coco"]][1] for d in detections]
    if heights[0] != heights[1]:
        return control  # same coarse family, conflicting centre-height assumptions
    boxes = [d["box"] for d in detections]
    edge = min(_margin(c, b) for c, b in zip(cameras, boxes, strict=True))
    if edge <= 0:
        return control

    height = heights[0]
    z = ground + height
    anchor = np.array([*control, z])
    # locate() has already inverted the lens and rotation. Origin -> plane hit
    # is the exact 3D ray, so no second inverse-distortion iteration is needed.
    hits = np.array([[*xy, z] for xy in points])
    origins = np.array([c.origin for c in cameras])
    directions = hits - origins
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    cosine = float(directions[0] @ directions[1])
    sine_sq = 1 - cosine**2
    if sine_sq <= 1e-8:
        return control
    # The closest points of the two infinite lines must lie on forward rays.
    left, right = directions @ (origins[1] - origins[0])
    if min(left - cosine * right, cosine * left - right) <= 1e-8 * sine_sq:
        return control

    normals = [_normals(c, b, p) for c, b, p in zip(cameras, boxes, hits, strict=True)]
    # Each view contributes two signed, uncertainty-scaled distances to its
    # ray. Solve for an offset from the control, in local metre coordinates.
    a = np.vstack(normals)
    b = np.concatenate([n @ (p - anchor) for n, p in zip(normals, hits, strict=True)])
    prior = np.array([0.65, 0.65, min(0.45, 0.4 * height)])
    system = np.vstack((a, np.diag(1 / prior)))
    delta = np.linalg.lstsq(system, np.append(b, _ZERO), rcond=None)[0]
    if not np.isfinite(delta).all():
        return control

    # Downweight poor parallax and incompatible rays. The residual includes
    # tension against the height prior, which can also signal a bad match.
    residual = a @ delta - b
    weight = edge * sine_sq / (sine_sq + 0.1**2)
    weight /= 1 + float(residual @ residual) / 9
    limit = max(1.0, hypot(*delta[:2]) / (GATE / 2), abs(delta[2]) / (height / 2))
    estimate = anchor + delta * (weight / limit)
    if any((c.R @ (estimate - c.origin))[2] <= 1e-8 for c in cameras):
        return control
    return estimate[:2].tolist()


def fuse_rays(cameras, views, ground=-2.2):
    """Refine only xy of paired centre observations, preserving order and IDs.

    cameras and already-filtered detection lists use the string keys '6', '7'.
    As in camera_geometry.locate, ground must be a supported plane in metres.
    """
    pair = [cameras[key] for key in _VIEWS]
    projected = [locate(cameras[k], views[k], "center", ground)[0] for k in _VIEWS]
    rows = fuse(*projected)
    raw = {d["id"]: d for k in _VIEWS for d in views[k]}
    xy = {r["members"][0]: r["xy"] for side in projected for r in side}
    for row in rows:
        ids = row["members"]
        if len(ids) == 2:
            row["xy"] = _refine(
                pair, [raw[i] for i in ids], [xy[i] for i in ids], row["xy"], ground
            )
    return rows
