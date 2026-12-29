"""Two local videos to causal, clock-indexed observations. No reference input."""

from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from time import perf_counter_ns
import warnings

import cv2 as cv
import numpy as np

from . import vision_pilot
from .camera_geometry import Camera, calibration, fuse, locate, GROUND
from .vision_pilot import require

__all__ = ["calibration", "Clip", "observe", "schedule"]


@dataclass(frozen=True)
class Clip:
    camera: Camera
    path: Path
    sha256: str
    frames: int


def schedule():
    """Zero-based floor on integer global 5 Hz ticks, no floating seek."""
    for start in (60, 240, 440, 720):
        for tick in range(start * 5, start * 5 + 60):
            for clock, milli_fps in (("container", 30000), ("metadata", 30005)):
                # residual / 5000 is the fractional age in frames.
                frame, residual = divmod(tick * milli_fps, 5000)
                yield dict(
                    window=start,
                    tick=tick,
                    t_us=tick * 200_000,
                    clock=clock,
                    frame=frame,
                    age_us=residual * 200_000 / milli_fps,
                )


def _snapshot(path):
    require(path.is_file() and not path.is_symlink(), "expected local regular file")
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _verify(clip):
    require(type(clip.frames) is int and clip.frames > 0, "invalid frame count")
    key = _snapshot(clip.path)
    with clip.path.open("rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == clip.sha256, "video digest"
        )
    require(key == _snapshot(clip.path), "changed file")
    return key


class _Reader:
    """Only advance from frame zero. Check every decoded ordinal and its time."""

    def __init__(self, clip, stack):
        self.clip, self.index = clip, -1
        cam = clip.camera
        cap = cv.VideoCapture(
            str(clip.path.resolve()),
            cv.CAP_FFMPEG,
            [
                cv.CAP_PROP_HW_ACCELERATION,
                cv.VIDEO_ACCELERATION_NONE,
                cv.CAP_PROP_N_THREADS,
                1,
            ],
        )
        stack.callback(cap.release)
        require(
            cap.isOpened() and cap.getBackendName() == "FFMPEG", "decoder unavailable"
        )
        for prop, expected in (
            (cv.CAP_PROP_FRAME_WIDTH, cam.width),
            (cv.CAP_PROP_FRAME_HEIGHT, cam.height),
            (cv.CAP_PROP_FPS, 30),
            (cv.CAP_PROP_FRAME_COUNT, clip.frames),
            (cv.CAP_PROP_POS_FRAMES, 0),
            (cv.CAP_PROP_HW_ACCELERATION, cv.VIDEO_ACCELERATION_NONE),
        ):
            require(cap.get(prop) == expected, f"stream mismatch property {prop}")
        self.cap = cap

    def advance(self, target):
        require(self.index < target < self.clip.frames, "frame order or exhaustion")
        cap = self.cap
        while self.index < target:
            i = self.index + 1
            require(cap.grab(), f"decode failure at {i}")
            require(
                cap.get(cv.CAP_PROP_POS_FRAMES) == i + 1
                and cap.get(cv.CAP_PROP_PTS) == i
                and abs(cap.get(cv.CAP_PROP_POS_MSEC) - i * 1000 / 30) < 0.1,
                f"stream timing or frame index at {i}",
            )
            self.index = i

    def rgb(self):
        ok, bgr = self.cap.retrieve()
        cam = self.clip.camera
        require(
            ok and bgr.dtype == np.uint8 and bgr.shape == (cam.height, cam.width, 3),
            "decoded frame shape",
        )
        return cv.cvtColor(bgr, cv.COLOR_BGR2RGB)


def _boxes(boxes, labels, scores, camera, frame):
    detections = []
    for i, (box, label, score) in enumerate(zip(boxes, labels, scores, strict=True)):
        x, y, u, v = vision_pilot.box(box)
        require(
            u <= camera.width
            and v <= camera.height
            and type(label) is int
            and 1 <= label <= 90
            and 0 <= score <= 1,
            "invalid detector output",
        )
        if score >= 0.5:
            detections.append(
                dict(id=f"{camera.name}/{frame}/{i}", box=box, coco=label, score=score)
            )
    return detections


def _load(root, name):
    require(os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0", "fallback forbidden")
    import torch
    from torchvision.transforms.functional import to_tensor

    require(torch.backends.mps.is_available(), "native MPS required")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    _snapshot(root / "TV1" / vision_pilot.WEIGHTS[name][0])
    model = vision_pilot.model_for(root, name).to("mps")
    require(
        not model.training and all(p.device.type == "mps" for p in model.parameters()),
        "unexpected model state",
    )
    torch.mps.synchronize()

    @torch.inference_mode()
    def predict(image):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="(?i).*fall.*back.*cpu.*")
            (prediction,) = model([to_tensor(image).to("mps")])
            data = [prediction[key] for key in ("boxes", "labels", "scores")]
            require(all(x.device.type == "mps" for x in data), "detector fallback")
            result = [x.cpu().tolist() for x in data]
            torch.mps.synchronize()
            return result

    return predict


@contextmanager
def _measure(emit, stage, **fields):
    start = perf_counter_ns()
    event = dict(stage=stage, start_ns=start, **fields)
    try:
        yield event
    except BaseException as exc:
        event["error"] = type(exc).__name__
        raise
    finally:
        event["elapsed_ns"] = perf_counter_ns() - start
        emit(event)


def _pair(readers, predict, emit, info, first):
    frame = info["frame"]
    # Finish both offline traversals before processing the first view of a window.
    for reader in readers:
        if frame - reader.index > 6:
            with _measure(emit, "preroll", **info, camera=reader.clip.camera.name) as e:
                e["skipped"] = frame - reader.index - 1
                reader.advance(frame - 1)

    views = {}
    for i, reader in enumerate(readers):
        camera = reader.clip.camera
        key = dict(**info, camera=camera.name)
        with _measure(emit, "decode", **key) as decode:
            decode["skipped"] = frame - reader.index - 1
            start = perf_counter_ns()
            reader.advance(frame)
            decode["advance_ns"] = perf_counter_ns() - start
            rgb = reader.rgb()
            decode["index"] = reader.index
            decode["pts_ms"] = reader.cap.get(cv.CAP_PROP_POS_MSEC)
            decode["rgb_sha256"] = hashlib.sha256(rgb).hexdigest()
        with _measure(emit, "infer", **key, cold=first and i == 0) as infer:
            raw = predict(rgb)
            detected = _boxes(*raw, camera, frame)
            infer["raw_count"] = len(raw[0])
            infer["count"] = len(detected)
        views[camera.name] = dict(
            index=reader.index,
            pts_ms=decode["pts_ms"],
            rgb_sha256=decode["rgb_sha256"],
            decode_ns=decode["elapsed_ns"],
            advance_ns=decode["advance_ns"],
            raw_count=infer["raw_count"],
            infer_ns=infer["elapsed_ns"],
            detections=detected,
            missing=None if detected else "none_at_threshold",
        )

    variants = []
    for method in ("bottom", "center"):
        for ground in GROUND:
            params = dict(method=method, ground_m=ground)
            with _measure(emit, "map", **info, **params) as mapping:
                obs, rejected = {}, {}
                for reader in readers:
                    camera = reader.clip.camera
                    obs[camera.name], rejected[camera.name] = locate(
                        camera, views[camera.name]["detections"], method, ground
                    )
            with _measure(emit, "fuse", **info, **params) as fusion:
                obs["fused"] = deepcopy(fuse(*obs.values()))
            variants.append(
                dict(
                    **params,
                    observations=obs,
                    rejected=rejected,
                    map_ns=mapping["elapsed_ns"],
                    fuse_ns=fusion["elapsed_ns"],
                )
            )
    return dict(views=views, variants=variants)


def observe(clips, weight_root, name, *, emit):
    """Yield both clocks in order. Exhaust and verify completion before sealing."""
    clips = tuple(clips)
    model = dict(model=name)
    with ExitStack() as stack:
        with _measure(emit, "verify", **model):
            names = [clip.camera.name for clip in clips]
            require(
                len(clips) == len(set(names)) == 2 and "fused" not in names,
                "two distinct views",
            )
            require(name in vision_pilot.WEIGHTS, "unknown detector")
            keys = [_verify(clip) for clip in clips]
            require(
                len({k[:2] for k in keys}) == len({c.sha256 for c in clips}) == 2,
                "duplicate streams",
            )
        with _measure(emit, "open", **model):
            readers = [_Reader(clip, stack) for clip in clips]
        with _measure(
            emit,
            "load",
            **model,
            device="mps",
            fallback=False,
            weight_sha256=vision_pilot.WEIGHTS[name][1],
        ):
            predict = _load(weight_root, name)
        previous, unique, rows = None, 0, 0
        for request in schedule():
            info = {**model, **request}
            reused = request["frame"] == previous
            if not reused:
                data = _pair(readers, predict, emit, info, unique == 0)
                previous = request["frame"]
                unique += 1
            rows += 1
            yield dict(**info, reused=reused, **deepcopy(data))
        with _measure(emit, "finish", **model, rows=rows, unique_pairs=unique):
            require(keys == [_snapshot(clip.path) for clip in clips], "changed video")
