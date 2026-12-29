"""Frozen development replay. Complete all direct predictions before joining outcomes."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import scipy
import torch

from . import association as a, motion_decisions as d, motion_models as m
from . import motion_samples, motion_score, motion_window, records

LIMIT = 1800
WIDTHS, SEEDS = m.WIDTHS, m.SEEDS
DEMO = False
TABLES = ("links", "forecasts", "changes", "pairs", "probability", "variation")
# Freeze all three private mappings together before review. See docs/replay.md.
DATA = None
TRAINING = None
EXPECTED = None


class ReplayWindow(motion_window.Window):
    def required(self):
        return {
            f"{source}-{suffix}.npz"
            for source in a.FILES
            for suffix in ("x", "decisions", "predictions", "y", "diagnostic")
        } | {table + ".csv" for table in TABLES}

    def restore(self, name):
        path = self.folder / name
        if path.is_symlink() or records.digest(path) != self.writes[name]:
            raise ValueError("changed prediction archive")
        with np.load(path, allow_pickle=False) as archive:
            return dict(archive)

    def check(self):
        if monotonic() - self.start >= self.state["budget_seconds"]:
            raise TimeoutError("replay budget exhausted")

    def progress(self, item):
        self.check()
        self.state["completed"] += 1
        self.state["item"] = item
        self.emit(
            "progress",
            completed=self.state["completed"],
            item=item,
            source=self.state["source"],
            elapsed_s=monotonic() - self.start,
        )
        print("PROGRESS", self.state["completed"], flush=True)


def verify_data(root):
    expected = {
        f"{source}/{name}" for source, files in a.FILES.items() for name in files
    }
    if set(DATA) != expected or set(EXPECTED) != set(a.FILES):
        raise ValueError("unexpected input inventory")
    for name, sha in DATA.items():
        path = root / name
        if (
            root.is_symlink()
            or path.parent.is_symlink()
            or path.is_symlink()
            or not path.is_file()
            or records.digest(path) != sha
        ):
            raise ValueError(f"raw digest mismatch for {name}")


def read(root, source, targets=False):
    observations, outcomes = [], []
    for scene, name in enumerate(a.FILES[source]):
        path = root / source / name
        x, ref = a.read_scene(source, path, scene)
        if records.digest(path) != DATA[f"{source}/{name}"]:
            raise ValueError("raw file changed")
        if not np.all(x["scene"] == scene) or np.any(np.diff(x["start_us"]) < 0):
            raise ValueError("incorrect recording or start order")
        observations.append(x)
        if targets:
            outcomes.append(a.targets(x, ref))
        del ref
    return a._combine(observations), a._combine(outcomes) if targets else None


def validate(x):
    slot, n = x["slot"], len(x["pool"])
    valid = slot >= 0
    dt = x["frame_us"] - x["start_us"]
    frames = x["frame_us"] >= 0
    if (
        not n
        or x["history"].shape != (n, 11, 2)
        or slot.shape != (n, 4)
        or np.any((slot < -1) | (slot >= x["pool"][:, None]))
        or not np.array_equal(valid, x["pool"][:, None] > np.arange(4))
        or np.any((~frames) & (x["pool"] != 0))
        or np.any(frames & ((dt < 800_000) | (dt > 1_150_000)))
        or not np.isfinite(x["history"]).all()
        or not np.isfinite(x["velocity"]).all()
        or not np.isfinite(x["point"][valid]).all()
        or not np.isnan(x["point"][~valid]).all()
        or not np.isfinite(x["distance"][valid]).all()
        or not np.isposinf(x["distance"][~valid]).all()
        or np.any(x["distance"][:, 1:] < x["distance"][:, :-1])
    ):
        raise ValueError("invalid observation, candidates or delay")
    ordered = np.sort(slot, axis=1)
    if np.any((ordered[:, :-1] >= 0) & (ordered[:, :-1] == ordered[:, 1:])):
        raise ValueError("duplicate slot")


def support(x, y):
    motion_samples._validate(x, y)
    if (
        np.any(y["broken"] & (y["status"] != 4))
        or np.any(y["known"][:, 1:] & ~y["known"][:, :-1])
        or not np.isnan(y["future"][~y["known"]]).all()
        or not np.isnan(y["truth_xy"][y["status"] != 4]).all()
    ):
        raise ValueError("inconsistent support")
    rows = np.column_stack(
        [x["scene"], x["start_us"], y["actor"], x["frame_us"], y["truth"], y["status"]]
    )
    return dict(
        starts=len(rows),
        status=np.bincount(y["status"], minlength=5).tolist(),
        hard=int(y["hard"].sum()),
        broken=int(y["broken"].sum()),
        known=y["known"].sum(0).tolist(),
        order=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
    )


def diagnostic(x, y, load, selected):
    """Only after the direct pass. Substitute the true point even if outside four."""
    point = y["truth_xy"]
    results = d.controls(x, point)
    evaluate = d.regressor(x, point)
    for seed in SEEDS:
        width = selected["S6"]
        results[d.arm("S6", width, seed)] = evaluate(load("S6", width, seed))
    return {f"{d.CEILING}__{key}": pred for key, pred in results.items()}


def direct(win, root, source, load, selected):
    win.state.update(source=source, item="preparing")
    win.emit("preparing", source=source)
    x, _ = read(root, source)
    validate(x)
    if len(x["pool"]) != EXPECTED[source]["starts"]:
        raise ValueError("start count mismatch")
    win.archive(f"{source}-x.npz", **x)
    win.progress("prepared")
    edges, predictions = d.predict(x, load, selected, WIDTHS, SEEDS, win.progress)
    win.archive(f"{source}-decisions.npz", **edges)
    win.archive(f"{source}-predictions.npz", **predictions)


def score(win, root, source, load, selected):
    win.state.update(source=source, item="joining")
    win.emit("joining", source=source)
    x, y = read(root, source, targets=True)
    prior = win.restore(f"{source}-x.npz")
    if x.keys() != prior.keys() or any(
        not np.array_equal(x[k], prior[k], equal_nan=True) for k in x
    ):
        raise ValueError("prediction row mismatch")
    del prior
    counts = support(x, y)
    if counts != EXPECTED[source]:
        raise ValueError(f"changed roster or label support for {source}")
    win.state["support"][source] = counts
    win.archive(f"{source}-y.npz", **y)
    edges = win.restore(f"{source}-decisions.npz")
    predictions = win.restore(f"{source}-predictions.npz")
    diag = diagnostic(x, y, load, selected)
    win.archive(f"{source}-diagnostic.npz", **diag)
    win.check()
    return motion_score.analyse(source, x, y, edges, predictions, diag)


def append(path, rows, first):
    with path.open("x" if first else "a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if first:
            writer.writeheader()
        writer.writerows(rows)


def headline(tables, selected):
    links = {r["link"]: r for r in tables["links"] if r["slice"] == "all"}
    chosen = {
        (
            d.arm("S2", selected["S2"], seed) + "_joint",
            d.arm("S6", selected["S6"], seed),
        )
        for seed in SEEDS
    }
    for forecast in tables["forecasts"]:
        if forecast["slice"] != "all" or forecast["seconds"] != 3:
            continue
        key, rule = forecast["link"], forecast["rule"]
        fixed = key in ("gate_joint", "motion_joint", d.FIXED) and rule in (
            "incoming",
            "gap",
        )
        if fixed or (key, rule) in chosen:
            row = links[key]
            yield dict(
                source=row["source"],
                link=key,
                rule=rule,
                correct=row["correct"],
                returns=row["returns"],
                wrong=row["wrong"],
                absent_links=row["absent_links"],
                hit=forecast["hit"],
                known=forecast["known"],
            )


def replay(args):
    if not DATA or not TRAINING or not EXPECTED:
        raise ValueError("unconfigured motion study")
    if any(
        args.out.resolve().is_relative_to(p.resolve())
        for p in (args.models, args.data, records.ROOT)
    ):
        raise ValueError("keep output separate from inputs and code")
    with ReplayWindow(args.out, "replay") as win:
        state = win.state
        state.update(
            models_sha256=args.models_sha256,
            data=DATA,
            device=args.device,
            demo=DEMO,
            code=records.fingerprint(),
            budget_seconds=args.budget_seconds,
            environment=dict(
                **records.environment(), pandas=pd.__version__, scipy=scipy.__version__
            ),
            widths=WIDTHS,
            seeds=SEEDS,
            horizons=m.HORIZONS,
            tables=TABLES,
            support={},
            rows=[],
            total=len(a.FILES) * (2 + 2 * len(WIDTHS) * len(SEEDS)),
            completed=0,
        )
        if not 0 < args.budget_seconds <= LIMIT or args.device not in ("mps", "cpu"):
            raise ValueError("invalid replay device or budget")
        if args.device == "mps" and (
            os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
            or not torch.backends.mps.is_available()
        ):
            raise RuntimeError("native MPS required")
        if args.models.is_symlink():
            raise ValueError("unexpected model directory link")
        win.emit("verifying")
        frozen = m.Frozen(args.models, args.models_sha256)
        training = records.read(args.models / "run.json")
        if (
            frozen.synthetic is not DEMO
            or training["code"] != state["code"]
            or training["inputs"] != TRAINING
            or any(j["status"] != "complete" for j in frozen.queue)
            or (not DEMO and len(frozen.queue) != 112)
            or set(frozen.selected) != set(m.TASK)
            or any(w not in WIDTHS for w in frozen.selected.values())
        ):
            raise ValueError("incorrect or incomplete training release")
        state["selected"] = frozen.selected
        verify_data(args.data)

        def load(stage, width, seed):
            win.check()
            return frozen.load(
                stage, device=args.device, batch=1024, arm=width, seed=seed
            )

        for source in a.FILES:
            win.check()
            direct(win, args.data, source, load, frozen.selected)
        win.emit("predictions_saved", sha256=win.writes.copy())
        verify_data(args.data)
        overview = []
        for i, source in enumerate(a.FILES):
            win.check()
            tables = score(win, args.data, source, load, frozen.selected)
            for table, rows in tables.items():
                append(win.folder / (table + ".csv"), rows, not i)
            state["rows"].extend(headline(tables, frozen.selected))
            overview.extend(tables["links"])
            overview.extend(tables["forecasts"])
            del tables
            win.progress("scored")
        append(
            win.folder / "variation.csv", list(motion_score.variation(overview)), True
        )
        for table in TABLES:
            win.track(win.folder / (table + ".csv"))
        verify_data(args.data)
        if (
            state["completed"] != state["total"]
            or state["code"] != records.fingerprint()
        ):
            raise ValueError("incomplete run or code change")
        win.check()
    return records.digest(args.out / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("models", "data", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--models-sha256", required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--budget-seconds", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    replay(args)


if __name__ == "__main__":
    main()
