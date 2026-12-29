"""Serial, fresh development fits. No replay inputs or prior weights."""

import argparse
from itertools import groupby
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from . import device, engine, experiment, records
from . import motion_models as m, motion_samples as samples, motion_window as w
from .motion_sources import DATABASES

EPOCHS = 8
BATCH = 1024
LIMIT = 7200


def schedule():
    """Two seeded nested draws. All arms see the same seven pools at full size."""
    draws = (47, 71)
    orders = [np.random.default_rng(k).permutation(DATABASES).tolist() for k in draws]
    for stage in m.TASK:
        for fraction, n in [(0.1, 1), (0.25, 2), (0.5, 4), (1, 7)]:
            full = fraction == 1
            for draw, groups in enumerate(orders[:1] if full else orders):
                for width in m.WIDTHS if full else (0, 32):
                    for seed in m.SEEDS if full else m.SEEDS[:3]:
                        cfg = dict(
                            model="transformer" if width else "linear",
                            width=width,
                            heads=4,
                            layers=2,
                            seed=seed,
                            draw=draw,
                            group_seed=draws[draw],
                            epochs=EPOCHS,
                            batch=BATCH,
                            lr=0.003 if width else 0.01,
                        )
                        yield dict(
                            id=f"{stage}-{int(fraction * 100)}-{draw}-{width}-{seed}",
                            stage=stage,
                            fraction=fraction,
                            groups=sorted(groups[:n]),
                            status="queued",
                            config=cfg,
                        )


def select(queue):
    out, winners = {}, {}
    for stage in m.TASK:
        rows = [j for j in queue if j["stage"] == stage]
        if not rows or any(j["status"] != "complete" for j in rows):
            raise ValueError("incomplete comparison")
        summary, ids = experiment.compare(rows)
        out[stage] = summary
        winners[stage] = next(j["config"]["width"] for j in rows if j["id"] == ids[0])
    return out, winners


def _trial(win, job, train, val, stats, panels, anchors, check):
    stage = job["stage"]
    tol = None if stage == "S2" else 2.0
    cfg = job["config"]
    task = m.TASK[stage]
    recipe = dict(
        stage=stage,
        title=job["id"],
        tolerance_m=tol,
        motion=(
            "Candidate classification. The intervention removes log distance."
            if tol is None
            else "Residual displacement in metres at +3 s from a correct contact. The intervention removes longitudinal error."
        )
        + " Compare with lateral midpoint jitter. Epoch scores use fixed panels. Full validation selects weights. Lighting is unknown.",
    )
    row = dict(
        job, id="checkpoints", task=task, epochs=[], step={}, health=stats["train"]
    )
    win.state.update(
        plan=dict(recipe=recipe),
        device=cfg["device"],
        trials=[row],
        health=stats,
    )
    folder = win.folder / row["id"]
    folder.mkdir()
    np.save(folder / "membership.npy", train["case"], allow_pickle=False)
    win.track(folder / "membership.npy")
    win.emit("fitting", job=job["id"], config=cfg)
    reference = {}

    def initialized(model):
        nonlocal net
        net = model
        row["initial_sha256"] = win.track(folder / "initial.pt")
        _, grams = w.probe(win, row, model, *panels, 0, {})
        reference.update(grams)
        win.emit("initialized", sha256=row["initial_sha256"])
        check()

    def record(log):
        log.update(
            sha256=win.track(folder / f"epoch-{log['epoch']}.pt"),
            exposures=row["step"]["examples"],
            tokens=row["step"]["examples"] * m.SHAPE[0],
            seconds=monotonic() - win.start,
            skipped_steps=0,
            clipping_enabled=False,
            fit=w.curve(net, panels[0], cfg, tol),
            validation=w.curve(net, panels[1], cfg, tol),
        )
        row["epochs"].append(log)
        win.emit("epoch", **log)
        check()

    net = None
    try:
        best = engine.fit(
            train,
            val,
            task,
            cfg,
            folder,
            record,
            before=initialized,
            progress=row["step"],
        )
        if len(row["epochs"]) != cfg["epochs"]:
            raise ValueError("missing epoch")
        row.update(best=best, loss=row["epochs"][best - 1]["val_loss"])
        win.emit("diagnostics", best=best)
        w.diagnostics(win, row, train, val, panels, tol, reference, anchors, check)
        check()
        row.update(status="complete", elapsed_s=monotonic() - win.start)
        win.emit("scored", score=row["score"]["score"], runtime=row["runtime"])
        return dict(
            best=best,
            loss=row["loss"],
            sha256=row["epochs"][best - 1]["sha256"],
            score=dict(score=row["score"]["score"]),
            elapsed_s=row["elapsed_s"],
        )
    except BaseException:
        row["status"] = "failed"
        raise


def _matrix(win, splits, check):
    state = win.state
    tune_panel = {stage: w.panel(val) for stage, val in splits["tune"].items()}
    val_stats = {stage: samples.support(val) for stage, val in splits["tune"].items()}
    done = 0
    for (stage, pools), jobs in groupby(
        state["queue"], lambda j: (j["stage"], j["groups"])
    ):
        fit, val = splits["fit"][stage], splits["tune"][stage]
        train = w.subset(fit, np.isin(fit["group"], pools))
        stats = samples.support(train)
        if stats["groups"] != len(pools) or (
            stage == "S2" and np.unique(train["y"]).size != 2
        ):
            raise ValueError("unsupported training subset")
        stats = dict(train=stats, validation=val_stats[stage])
        panels = w.panel(train), tune_panel[stage]
        anchors = {}
        for job in jobs:
            check()
            job["status"] = "running"
            win.emit("fitting", trial=job["id"])
            try:
                with w.Window(win.folder / job["id"], "fit") as trial:
                    trial.state["demo"] = state["demo"]
                    result = _trial(
                        trial, job, train, val, stats, panels, anchors, check
                    )
                win.track(trial.folder / "manifest.json")
            except BaseException:
                job["status"] = "failed"
                raise
            job.update(result, status="complete")
            done += 1
            win.emit("scored", trial=job["id"], completed=done, **result)
            print("PROGRESS", done, flush=True)


def train(args):
    with w.Window(args.out, "motion") as win:
        s = win.state
        queue = list(schedule())
        s.update(
            queue=queue,
            features=m.VERSION,
            model_code=records.digest(Path(m.__file__)),
            engine_code=records.digest(Path(engine.__file__)),
            inputs=dict(fit=args.fit_sha256, tune=args.tune_sha256),
            code=records.fingerprint(),
            environment=records.environment(),
            devices=[],
            budget_seconds=args.budget_seconds,
            checks="UNKNOWN",
            data={},
            sampling=dict(
                seed=samples.SAMPLE_SEED,
                choices=samples.CHOICES,
                horizons=m.HORIZONS,
                forecasts=samples.FORECASTS,
            ),
        )
        if not 0 < args.budget_seconds <= LIMIT or args.fit_sha256 == args.tune_sha256:
            raise ValueError("invalid compute budget or repeated input")

        def check():
            if monotonic() - win.start >= args.budget_seconds:
                raise TimeoutError("training budget exhausted")

        splits = {}
        for role in ("fit", "tune"):
            check()
            win.emit("checking", role=role)
            split, audit = samples.build(getattr(args, role), role, s["inputs"][role])
            if "demo" in s and s["demo"] != audit["synthetic"]:
                raise ValueError("mixed fixture and study")
            s["demo"] = audit["synthetic"]
            splits[role] = split
            win.save(role + ".json", audit)
            data = dict(raw=audit["totals"])
            for stage, part in split.items():
                win.archive(f"{role}-{stage}.npz", **part)
                data[stage] = samples.support(part)
            s["data"][role] = data
            win.emit("health", role=role, **data)
        if not s["demo"] and len(queue) != 112:
            raise ValueError("incomplete planned matrix")
        for stage, task in m.TASK.items():
            check()
            fit, val = splits["fit"][stage], splits["tune"][stage]
            if set(fit["group"]) & set(val["group"]) or set(fit["site"]) & set(
                val["site"]
            ):
                raise ValueError("training and tuning overlap")
            cfgs = [(j["id"], j["config"]) for j in queue if j["stage"] == stage]
            selected = device.choose(
                s.get("device", args.device), m.shape(stage), task, cfgs, s["devices"]
            )
            s["device"] = selected
        for job in queue:
            job["config"]["device"] = s["device"]
        win.emit("ready", device=s["device"], trials=len(queue))
        _matrix(win, splits, check)
        check()
        if s["code"] != records.fingerprint():
            raise ValueError("training code changed")
        s["summary"], s["selected"] = select(queue)
        win.emit("selection", widths=s["selected"])
        check()
    return records.digest(args.out / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("fit", "tune"):
        parser.add_argument("--" + role, type=Path, required=True)
        parser.add_argument("--" + role + "-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], required=True
    )
    parser.add_argument("--budget-seconds", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args)


if __name__ == "__main__":
    main()
