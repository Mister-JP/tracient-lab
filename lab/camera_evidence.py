"""Local, single-writer camera artifacts. Custodian retains seal hashes separately."""

from contextlib import ExitStack
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
import os
import platform
import resource
import sys
from time import perf_counter_ns

from . import camera_stream as cs, records
from .vision_pilot import WEIGHTS, require

SENSORS = ((6, 68, 24580), (7, 75, 24581))
MODELS = ("mobilenet_v3_large_fpn", "resnet50_fpn_v2")
PREDICTIONS = {"run.json", "progress.jsonl", "events.jsonl", "delivery.jsonl"} | {
    f"{m}.{role}.jsonl" for m in MODELS for role in ("observations", "estimates")
}


def _distinct(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def _number(value):
    x = float(value)
    require(isfinite(x), "nonfinite JSON value")
    return x


def rows(file):
    with file.open("rb") as stream:
        for line in stream:
            row = json.loads(
                line,
                object_pairs_hook=_distinct,
                parse_constant=_number,
                parse_float=_number,
            )
            require(type(row) is dict and line.endswith(b"\n"), "invalid row")
            yield row


class Inputs:
    def __init__(self):
        self.files = {}

    def pin(self, path, digest):
        records.check_hash(digest)
        before = cs._snapshot(path)
        require(
            before[:2] not in {s[:2] for s in self.files.values()}, "aliased inputs"
        )
        require(
            records.digest(path) == digest and cs._snapshot(path) == before,
            "changed input",
        )
        self.files[path] = before

    def read(self, a):
        self.pin(a.manifest, a.manifest_sha256)
        doc = records.read(a.manifest)
        self.code = records.fingerprint()
        self.release = doc["release_sha256"]
        records.check_hash(self.release)
        require(
            set(doc)
            == {"schema", "code_sha256", "cameras", "detectors", "release_sha256"}
            and doc["schema"] == "camera-1"
            and doc["code_sha256"] == self.code
            and list(WEIGHTS) == list(MODELS)
            and doc["detectors"] == {m: WEIGHTS[m][1] for m in MODELS},
            "manifest schema or code",
        )
        self.clips = []
        for item, (device, session, frames) in zip(
            doc["cameras"], SENSORS, strict=True
        ):
            require(
                set(item)
                == {"device", "session", "frames", "record_sha256", "video_sha256"}
                and all(
                    item[k] == v and type(item[k]) is int
                    for k, v in dict(
                        device=device, session=session, frames=frames
                    ).items()
                ),
                "sensor order or frame count",
            )
            path = a.data / f"camera{device}.json"
            self.pin(path, item["record_sha256"])
            camera = cs.calibration(records.read(path), device, session)
            records.check_hash(item["video_sha256"])
            self.clips.append(
                cs.Clip(
                    camera, a.data / f"camera{device}.mp4", item["video_sha256"], frames
                )
            )
        require(len({clip.sha256 for clip in self.clips}) == 2, "repeated video")
        if a.phase == "predict":
            for clip in self.clips:
                self.pin(clip.path, clip.sha256)
            require(not (a.weights / "TV1").is_symlink(), "indirect weight folder")
            for filename, digest in WEIGHTS.values():
                self.pin(a.weights / "TV1" / filename, digest)
            self.pin(a.release / "manifest.json", self.release)
        self.check()

    def check(self):
        require(
            records.fingerprint() == self.code
            and all(cs._snapshot(p) == s for p, s in self.files.items()),
            "inputs or code changed",
        )


def verify_predictions(a, inputs):
    root = a.predictions
    inputs.pin(root / "manifest.json", a.predictions_sha256)
    require(
        {f.name for f in root.iterdir()} == PREDICTIONS | {"manifest.json"},
        "prediction inventory",
    )
    hashes = records.read(root / "manifest.json")
    require(set(hashes) == PREDICTIONS, "prediction seal inventory")
    for name, digest in hashes.items():
        inputs.pin(root / name, digest)
    state = records.read(root / "run.json")
    require(
        state["phase"] == "predict"
        and state["status"] == "complete"
        and state["code_sha256"] == inputs.code
        and state["manifest_sha256"] == a.manifest_sha256
        and state["completed"] == 2 * len(list(cs.schedule()))
        and [m["model"] for m in state["models"]] == list(MODELS),
        "invalid prediction receipt",
    )
    inputs.check()
    return state


def memory(on_device):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    values = dict(peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024)
    if on_device:
        from torch import mps

        for name in ("current_allocated_memory", "driver_allocated_memory"):
            if hasattr(mps, name):
                values[name] = getattr(mps, name)()
    return values


class Archive:
    """Hash original writes, then independently read and reconcile before issuing a seal."""

    def __init__(self, a):
        self.folder = a.out
        self.start = perf_counter_ns()
        self.stack = ExitStack()
        self.hashes = {}
        self.state = dict(
            phase=a.phase,
            status="running",
            started=datetime.now(timezone.utc).isoformat(),
            completed=0,
            models=[],
            manifest_sha256=a.manifest_sha256,
            peak={},
        )

    def writer(self, filename, flush=False):
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND
        fd = os.open(self.folder / filename, flags, 0o600)
        file = self.stack.enter_context(os.fdopen(fd, "ab"))
        h = self.hashes[filename] = sha256()

        def write(item):
            data = (
                json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n"
            ).encode()
            file.write(data)
            h.update(data)
            if flush:
                file.flush()

        return write

    def save(self, status):
        self.state.update(status=status, elapsed_ns=perf_counter_ns() - self.start)
        encoded = records.encode(self.state) + "\n"
        records.save(self.folder / "run.json", encoded)
        self.hashes["run.json"] = sha256(encoded.encode())

    def start_run(self):
        self.progress = self.writer("progress.jsonl", True)
        self.events = self.writer("events.jsonl", True)
        self.state.update(
            environment=records.environment(),
            platform=platform.platform(),
            processor=platform.processor(),
            cpus=os.cpu_count(),
            versions={
                name: version(name)
                for name in ("scipy", "torchvision", "opencv-python")
            },
            clock="perf_counter_ns",
        )
        self.save("running")

    def step(self, row):
        state = self.state
        sample = memory(state["phase"] == "predict")
        for name, v in sample.items():
            state["peak"][name] = max(state["peak"].get(name, 0), v)
        state["completed"] += 1
        self.progress(
            dict(
                completed=state["completed"],
                elapsed_ns=perf_counter_ns() - self.start,
                **sample,
                **{k: row[k] for k in ("model", "window", "tick", "clock")},
            )
        )
        print("PROGRESS", state["completed"], flush=True)

    def seal(self, inputs):
        self.stack.close()
        expected = (
            PREDICTIONS
            if self.state["phase"] == "predict"
            else {
                "run.json",
                "events.jsonl",
                "progress.jsonl",
                *(f"{m}.joins.jsonl" for m in MODELS),
            }
        )
        require(
            self.hashes.keys() == expected == {f.name for f in self.folder.iterdir()},
            "incomplete artifact inventory",
        )
        require(
            self.state["completed"] == len(MODELS) * len(list(cs.schedule()))
            and [m["model"] for m in self.state["models"]] == list(MODELS),
            "incomplete roster",
        )
        for name, h in self.hashes.items():
            path = self.folder / name
            require(
                not path.is_symlink() and records.digest(path) == h.hexdigest(),
                "changed output",
            )
        inputs.check()
        self.save("complete")
        require(
            records.digest(self.folder / "run.json")
            == self.hashes["run.json"].hexdigest(),
            "run receipt",
        )
        raw = (
            records.encode({k: h.hexdigest() for k, h in self.hashes.items()}) + "\n"
        ).encode()
        with (self.folder / "manifest.json").open("xb") as f:
            f.write(raw)
        return sha256(raw).hexdigest()
