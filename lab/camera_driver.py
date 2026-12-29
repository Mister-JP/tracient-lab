"""Two offline commands. No reference path, label reader or training in prediction."""

import argparse
from itertools import product
import os
from pathlib import Path
import signal
import sys
from time import perf_counter_ns

from . import camera_stream as cs, camera_tracks as ct, records
from .camera_evidence import Archive, Inputs, MODELS, rows, verify_predictions
from .camera_service import Service
from .vision_pilot import require

EXPECTED = 480, 420
VARIANTS = tuple(product(("bottom", "center"), cs.GROUND))


def same(row, expected):
    require(
        all(type(row[k]) is type(v) and row[k] == v for k, v in expected.items()),
        "unexpected slot",
    )


def check_slot(name, request, row, outputs, previous):
    same(row, dict(model=name, **request))
    reused = previous is not None and previous["frame"] == row["frame"]
    require(row["reused"] is reused and set(row["views"]) == {"6", "7"}, "view roster")
    if reused:
        require(
            row["views"] == previous["views"]
            and row["variants"] == previous["variants"],
            "inconsistent duplicate frame",
        )
    raw = {}
    for camera, view in row["views"].items():
        same(view, dict(index=row["frame"]))
        records.check_hash(view["rgb_sha256"])
        ids = [d["id"] for d in view["detections"]]
        require(
            len(set(ids)) == len(ids) <= view["raw_count"]
            and all(v.startswith(f"{camera}/{row['frame']}/") for v in ids),
            "wrong detector evidence",
        )
        raw[camera] = sorted(ids)
        require(abs(view["pts_ms"] - row["frame"] * 1000 / 30) < 0.1, "view timing")
    require(len(outputs) == 18, "incomplete outputs")
    it = iter(outputs)
    for (method, ground), variant in zip(VARIANTS, row["variants"], strict=True):
        params = dict(method=method, ground_m=ground)
        same(variant, params)
        for camera, ids in raw.items():
            used = [
                member
                for obs in variant["observations"][camera]
                for member in obs["members"]
            ]
            rejected = [v["id"] for v in variant["rejected"][camera]]
            require(sorted(used + rejected) == ids, "projection coverage")
        for source in ct.SOURCES:
            estimate = next(it)
            same(estimate, dict(model=name, **request, **params, source=source))
            claims = []
            for track in estimate["tracks"]:
                require(
                    track["born"] <= track["last"] <= request["tick"]
                    and all(
                        t <= track["last"]
                        for arm in track["forecasts"].values()
                        for t in arm["ticks"]
                    )
                    and track["s4"]["value"]
                    == track["s5"]["value"]
                    == track["context"]
                    == "unknown",
                    "future or injected evidence",
                )
                if track["state"] == "observed":
                    claims.append((track["members"], track["xy"], track["kind"]))
            expected = [
                (v["members"], v["xy"], v["kind"])
                for v in variant["observations"][source]
            ]
            require(sorted(claims) == sorted(expected), "unbacked measurement")
    return int(not reused)


def requests():
    schedule = tuple(cs.schedule())
    require(
        (len(schedule), len({r["frame"] for r in schedule})) == EXPECTED,
        "wrong schedule",
    )
    return schedule


def predict_one(name, a, inputs, archive, delivery):
    timings = Service(name, archive.events, delivery)
    observations = archive.writer(f"{name}.observations.jsonl")
    estimates = archive.writer(f"{name}.estimates.jsonl")
    tracker = ct.Tracking.from_release(a.release, inputs.release, emit=timings.record)
    stream = cs.observe(inputs.clips, a.weights, name, emit=timings.record)
    previous = None
    unique = 0
    start = perf_counter_ns()
    for request, row in zip(requests(), stream, strict=True):
        outputs = tracker.step(row)
        unique += check_slot(name, request, row, outputs, previous)
        previous = row
        observations(row)
        for estimate in outputs:
            estimates(estimate)
        timings.step(row, outputs)
        timings.record(
            dict(
                stage="row",
                **request,
                reused=row["reused"],
                start_ns=start,
                elapsed_ns=perf_counter_ns() - start,
            )
        )
        archive.step(row)
        start = perf_counter_ns()
    tracker.finish()
    require(unique == EXPECTED[1], "wrong unique count")
    return timings.summary(EXPECTED[0], unique, tracker.calls)


def predict(a, inputs, archive):
    archive.state.update(device="mps", fallback=False, threads=4)
    delivery = archive.writer("delivery.jsonl")
    for name in MODELS:
        inputs.check()
        result = predict_one(name, a, inputs, archive, delivery)
        archive.state["models"].append(result)
    records.verify(a.release, inputs.release)


def preflight(folder, name, progress, service):
    """Replay slot identities and accounting without running either model."""
    observations = rows(folder / f"{name}.observations.jsonl")
    estimates = rows(folder / f"{name}.estimates.jsonl")
    previous = None
    unique = calls = 0
    for request, row in zip(requests(), observations, strict=True):
        i, entry = next(progress, (None, None))
        require(entry is not None, "partial progress")
        same(
            entry,
            dict(
                completed=i,
                model=name,
                **{k: request[k] for k in ("window", "tick", "clock")},
            ),
        )
        outputs = [next(estimates, None) for _ in range(18)]
        require(None not in outputs, "partial estimates")
        unique += check_slot(name, request, row, outputs, previous)
        calls += sum(output["inferred"] > 0 for output in outputs)
        service.step(row, outputs)
        previous = row
    require(
        next(estimates, None) is None and unique == EXPECTED[1], "wrong output count"
    )
    return service.summary(EXPECTED[0], unique, calls)


def score(a, inputs, archive):
    state = verify_predictions(a, inputs)
    progress = enumerate(rows(a.predictions / "progress.jsonl"), 1)
    delivery = rows(a.predictions / "delivery.jsonl")
    events = rows(a.predictions / "events.jsonl")

    def compare(expected):
        require(next(delivery, None) == expected, "inconsistent delivery")

    for name, summary in zip(MODELS, state["models"], strict=True):
        service = Service(name, lambda event: None, compare)
        for event in events:
            service.record(event)
            if service.finish is not None:
                break
        require(
            preflight(a.predictions, name, progress, service) == summary,
            "timing summary drift",
        )
    require(
        all(next(it, None) is None for it in (progress, delivery, events)),
        "extra audit rows",
    )
    inputs.check()
    require(a.reference.name == "Label.csv", "expected designated Label.csv")
    inputs.pin(a.reference, a.reference_sha256)
    archive.state.update(
        predictions_sha256=a.predictions_sha256, reference_sha256=a.reference_sha256
    )
    from .camera_score import score as evaluate

    cameras = [clip.camera for clip in inputs.clips]
    for name in MODELS:
        write = archive.writer(f"{name}.joins.jsonl")
        origins = 0

        def emit(row):
            nonlocal origins
            write(row)
            if row["type"] == "origin":
                origins += 1
                if origins % 18 == 0:
                    archive.step(row)

        with cs._measure(archive.events, "score", model=name):
            estimates = rows(a.predictions / f"{name}.estimates.jsonl")
            result = evaluate(estimates, cameras, a.reference, emit=emit)
        require(
            origins == EXPECTED[0] * 18 and result["model"] == name, "scoring roster"
        )
        if archive.state["models"]:
            require(
                result["roster"] == archive.state["models"][0]["roster"],
                "reference roster drift",
            )
        archive.state["models"].append(result)
        inputs.check()
    require(records.digest(a.reference) == a.reference_sha256, "changed reference")
    require(
        {f.name for f in a.predictions.iterdir()}
        == set(records.read(a.predictions / "manifest.json")) | {"manifest.json"},
        "extra artifact",
    )


class Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            parser.error("duplicate option " + option_string)
        setattr(namespace, self.dest, values)


def parse(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase, options in (
        ("predict", ["weights", "release"]),
        (
            "score",
            ["predictions", "predictions-sha256", "reference", "reference-sha256"],
        ),
    ):
        p = commands.add_parser(phase, allow_abbrev=False)
        for name in ["manifest", "manifest-sha256", "data", "out", *options]:
            p.add_argument(
                "--" + name,
                type=str if name.endswith("sha256") else Path,
                action=Once,
                required=True,
            )
    return parser.parse_args(argv)


def paths(a):
    roots = (
        [a.data, a.weights, a.release]
        if a.phase == "predict"
        else [a.data, a.predictions]
    )
    require(all(p.is_dir() and not p.is_symlink() for p in roots), "input folder")
    resolved = [p.resolve() for p in [*roots, a.out, records.ROOT]]
    for i, path in enumerate(resolved):
        for other in resolved[:i]:
            require(
                not path.is_relative_to(other) and not other.is_relative_to(path),
                "overlapping folders",
            )
    require(
        not a.manifest.resolve().is_relative_to(a.out.resolve()),
        "manifest under output",
    )
    if a.phase == "score":
        require(
            not a.reference.absolute().is_relative_to(a.out.absolute()),
            "reference under output",
        )


def main(argv=None):
    a = parse(argv)
    paths(a)
    a.out.mkdir(mode=0o700)
    inputs = Inputs()
    archive = Archive(a)
    try:
        archive.start_run()
        if a.phase == "predict":
            require(
                os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0",
                "fallback forbidden",
            )
        inputs.read(a)
        archive.state.update(code_sha256=inputs.code)
        (predict if a.phase == "predict" else score)(a, inputs, archive)
        return archive.seal(inputs)
    except BaseException as exc:
        archive.state["error"] = type(exc).__name__
        archive.stack.close()
        archive.save("failed")
        raise


if __name__ == "__main__":

    def interrupted(signum, frame):
        raise InterruptedError("terminated")

    signal.signal(signal.SIGTERM, interrupted)
    print("MANIFEST", main(sys.argv[1:]), flush=True)
