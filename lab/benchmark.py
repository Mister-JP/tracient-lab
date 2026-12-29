"""Private development diagnostic. Never fit or select on these samples."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import records, traffic_data, transfer

# Private study configuration is intentionally absent. See docs/replay.md.
LOCK = None
SOURCES = ("FUT1", "FUT2", "FUT3", "FUT4", "FUT5", "WRN3", "WRN5")
TASKS = [f"S6_{h}s" for h in transfer.HORIZONS] + ["S7_near"]


def origins(archive):
    records.check_hash(LOCK)
    lock = archive / "lock.json"
    if lock.is_symlink() or records.digest(lock) != LOCK:
        raise ValueError("origin lock mismatch")
    digests = records.read(lock)["completed"]
    result = {}
    for name in TASKS:
        meta = records.verify(archive / name, digests[name])
        width = meta["locked_width"]
        configs = []
        for row in meta["trials"]:
            cfg = row["config"]
            selected = row["id"] in meta["selected"]
            if selected != (cfg["width"] == width and row["fraction"] == 1):
                raise ValueError("inconsistent origin selection")
            configs.append(
                dict(
                    id=row["id"],
                    epoch=row["best"],
                    fraction=row["fraction"],
                    seed=cfg["seed"],
                    width=cfg["width"],
                    selected=selected,
                    usable=row["health"]["usable"],
                    groups=row["health"]["groups"],
                )
            )
        result[name] = dict(
            manifest=digests[name], width=width, checks=meta["checks"], configs=configs
        )
    return result


def mean_scores(rows):
    # Average two runs' scores, never their output coordinates.
    if len(rows) != 2:
        raise ValueError("expected two seeds")
    return {
        key: value
        if key in ("starts", "known", "positive", "missing", "coverage")
        else (value + rows[1][key]) / 2
        for key, value in rows[0].items()
    }


def paired(y, baseline, selected, scene):
    """Positive is better for the selected model. Keep matched scene totals."""
    if y.ndim == 1:
        good = np.isfinite(y)
        gains = (baseline - y) ** 2 - np.mean([(p - y) ** 2 for p in selected], axis=0)
        metric = "baseline_minus_selected_brier"
    else:
        good = np.isfinite(y).all(axis=1)
        gains = np.mean([np.linalg.norm(p - y, axis=1) <= 2 for p in selected], axis=0)
        gains -= np.linalg.norm(baseline - y, axis=1) <= 2
        metric = "selected_minus_baseline_rate"
    out = dict(metric=metric, gain=None, by_scene=[], interval=None)
    if not np.any(good):
        return out
    if y.ndim == 2:
        base_hit = np.linalg.norm(baseline - y, axis=1) <= 2
        by_seed = []
        for p in selected:
            hit = np.linalg.norm(p - y, axis=1) <= 2
            by_seed.append(
                dict(
                    gained=int((good & hit & ~base_hit).sum()),
                    lost=int((good & ~hit & base_hit).sum()),
                )
            )
        out["switches_in_trial_order"] = by_seed
    vals = gains[good]
    _, groups = np.unique(scene[good], return_inverse=True)
    n = np.bincount(groups)
    sums = np.bincount(groups, weights=vals)
    out.update(gain=float(vals.mean()), by_scene=list(zip(n.tolist(), sums.tolist())))
    # Sensitivity to resampling whole scenes, not an independent-site interval.
    if len(n) >= 10:
        indices = np.random.default_rng(209).integers(len(n), size=(2000, len(n)))
        rep = sums[indices].sum(axis=1) / n[indices].sum(axis=1)
        out["interval"] = np.quantile(rep, [0.025, 0.975]).tolist()
    return out


def compare(y, base, scene, mask, predictions, ablated):
    binary = y.ndim == 1
    out = {"closest" if binary else "velocity": transfer.scores(y, base, mask)}
    trials = []
    selected = []
    for (width, fraction, seed, chosen), p in predictions.items():
        if chosen:
            selected.append(p[mask])
        trials.append(
            dict(
                width=width,
                fraction=fraction,
                seed=seed,
                selected=chosen,
                scores=transfer.scores(y, p, mask),
            )
        )
    out["trials"] = trials
    (w,) = {t["width"] for t in trials if t["selected"]}
    for key, width, f in (
        ("selected", w, 1),
        ("half", w, 0.5),
        ("linear", 0, 1),
        ("linear_half", 0, 0.5),
    ):
        out[key] = mean_scores(
            [t["scores"] for t in trials if t["width"] == width and t["fraction"] == f]
        )
    out["paired"] = paired(y[mask], base[mask], selected, scene[mask])
    if ablated:
        out["zero_peer"] = mean_scores(
            [transfer.scores(y, p, mask) for p in ablated.values()]
        )
    return out


def evaluate(archive, origin, name, device, x, y, base, scene, moving, vulnerable=None):
    def predict(inputs, selected_only=False):
        return dict(
            transfer.infer(
                archive,
                name,
                origin[name]["manifest"],
                inputs,
                device,
                selected_only=selected_only,
            )
        )

    pred = predict(x)
    expected = {
        (r["width"], r["fraction"], r["seed"], r["selected"])
        for r in origin[name]["configs"]
    }
    if len(expected) != 12 or set(pred) != expected:
        raise ValueError("incomplete prediction matrix")
    masks = {"all": np.ones(len(y), dtype=bool), "moving": moving}
    if vulnerable is not None:
        masks.update(moving_vr=moving & vulnerable, moving_other=moving & ~vulnerable)
    ablated = {}
    if name == "S6_3s":
        no_peer = x.copy()
        no_peer[:, :, 5:] = 0
        ablated = predict(no_peer, True)
        masks["with_peer"] = x[:, -1, -1] > 0
    return {
        key: compare(y, base, scene, mask, pred, ablated) for key, mask in masks.items()
    }


def benchmark(data, source, archive, origin, device):
    rows = []
    scene = []
    counts = []
    for idx, (_, tracks, cutoff, context) in enumerate(
        traffic_data.scenes(data, source)
    ):
        before = len(rows)
        rows.extend(transfer.cases(tracks, cutoff, context))
        counts.append(len(rows) - before)
        scene.extend([idx] * counts[-1])
    if not rows:
        raise ValueError(f"empty roster for {source}")
    x, y, speed, vr, pairs = zip(*rows)
    scene = np.asarray(scene)
    x, y = np.asarray(x), np.asarray(y)
    moving = np.asarray(speed) >= 1
    has_pair = np.array([v is not None for v in pairs])
    out = dict(
        starts=len(rows),
        by_scene=counts,
        moving=int(moving.sum()),
        vulnerable=int(sum(vr)),
        with_peer=int(x[:, -1, -1].sum()),
        pairs=int(has_pair.sum()),
        s6={},
        s7=None,
    )
    # Reproducible ordered hashes include missing outcomes, separate from inputs.
    inputs = hashlib.sha256(scene.tobytes() + x.tobytes() + np.asarray(speed).tobytes())
    targets = hashlib.sha256(y.tobytes())
    for i, h in enumerate(transfer.HORIZONS):
        out["s6"][str(h)] = evaluate(
            archive,
            origin,
            f"S6_{h}s",
            device,
            x,
            y[:, i],
            np.zeros_like(y[:, i]),
            scene,
            moving,
            np.asarray(vr, dtype=bool),
        )
    if has_pair.any():
        px, b, py = map(np.asarray, zip(*(v for v in pairs if v is not None)))
        inputs.update(has_pair.tobytes() + px.tobytes() + b.tobytes())
        targets.update(py.tobytes())
        out["s7"] = evaluate(
            archive,
            origin,
            "S7_near",
            device,
            px,
            py,
            b,
            scene[has_pair],
            moving[has_pair],
        )
    out.update(input_sha256=inputs.hexdigest(), target_sha256=targets.hexdigest())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    args = parser.parse_args()
    if args.out.exists() or len(set(args.sources)) != len(args.sources):
        parser.error("use a fresh output file and distinct sources")
    torch.set_num_threads(2)
    origin = origins(args.archive)
    files = (
        "benchmark.py",
        "transfer.py",
        "traffic_data.py",
        "engine.py",
        "records.py",
    )
    result = dict(
        origin=origin,
        lock=LOCK,
        device=args.device,
        environment=records.environment(),
        code={file: records.digest(Path(__file__).with_name(file)) for file in files},
        sources={},
    )
    for source in args.sources:
        print(source, "scoring", flush=True)
        row = benchmark(args.data, source, args.archive, origin, args.device)
        result["sources"][source] = row
        print(source, row["starts"], "starts", row["pairs"], "pairs", flush=True)
    records.save(args.out, records.encode(result) + "\n")
    print(records.digest(args.out), args.out, flush=True)


if __name__ == "__main__":
    main()
