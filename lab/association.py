"""Competing returns after artificial gaps. Frozen development replay, no fitting."""

import argparse
from dataclasses import dataclass
import hashlib
from math import fsum
import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
import torch

from . import records, return_pilot, traffic_data, transfer
from .benchmark import LOCK
from .transfer import HORIZONS, SECOND

FILES = {
    "WRN3": ("lank.csv",),
    "FUT2": ("D1_AM1_F2.csv", "D1_AM2_F1.csv"),
    "VIS2": ("Label.csv",),
}
STATUS = ("no_frame", "absent", "invisible", "changed_class", "returned")
SEEDS = (7, 41)
SCORERS = ("gate", "seed7", "seed41", "motion", "hybrid", "mixture")
BUDGETS = (1, 2, 4)
K = max(BUDGETS)


@dataclass
class Reference:
    """Private scene-local join. No model or assignment receives these arrays."""

    actor: np.ndarray
    kind: np.ndarray
    visible: np.ndarray
    segment: np.ndarray
    tracks: list
    starts: list
    frames: list
    ranked: list
    next_us: np.ndarray


def prepare(df, times, xy, gap, key, kind, visible=None, scene=0):
    """Pilot roster order. Only histories, clocks and current points cross to inference."""
    if df.empty or df[[key, kind]].isna().any().any() or (df[key] == "").any():
        raise ValueError("missing ID or class")
    times, xy = np.asarray(times), np.asarray(xy)
    if (
        times.shape != (len(df),)
        or times.dtype.kind != "i"
        or (times < 0).any()
        or xy.shape != (len(df), 2)
        or not np.isfinite(xy).all()
        or gap <= 0
    ):
        raise ValueError("invalid time or position")
    if visible is None:
        visible = np.ones(len(df), bool)
    if visible.shape != times.shape or visible.dtype != bool:
        raise ValueError("invalid visibility")

    ids, kinds = (pd.factorize(df[c])[0] for c in (key, kind))
    clock, frame = np.unique(times, return_inverse=True)
    order = frame.argsort(kind="stable")
    cuts = np.r_[0, np.bincount(frame).cumsum()]
    tracks, first = [], []
    segment = np.full(len(df), -1, int)
    for ix in df.groupby(key, sort=False).indices.values():
        if np.any(np.diff(times[ix]) <= 0):
            raise ValueError("non-increasing track clock")
        ix = ix[visible[ix]]
        if not len(ix):
            continue
        breaks = (
            (np.diff(frame[ix]) != 1)
            | (np.diff(kinds[ix]) != 0)
            | (np.diff(times[ix]) > gap)
        )
        for part in np.split(ix, np.flatnonzero(breaks) + 1):
            segment[part] = len(tracks)
            first.append(part[0])
            (track,) = transfer.segments(times[part], xy[part], False, gap)
            tracks.append(track)

    starts = list(transfer.starts(tracks, context=False))
    n = len(starts)
    ref = Reference(
        ids, kinds, visible, segment, tracks, [], [], [], np.full(n, -1, np.int64)
    )
    x = dict(
        scene=np.full(n, scene, int),
        kind=np.empty(n, int),
        start_us=np.empty(n, np.int64),
        frame_us=np.full(n, -1, np.int64),
        history=np.empty((n, 11, 2)),
        velocity=np.empty((n, 2)),
        moving=np.empty(n, bool),
        pool=np.zeros(n, int),
        slot=np.full((n, K), -1, int),
        point=np.full((n, K, 2), np.nan),
        distance=np.full((n, K), np.inf),
    )
    for i, (now, j, history, _, _) in enumerate(starts):
        velocity, _ = transfer.motion(history)
        x["history"][i], x["velocity"][i] = history, velocity
        x["moving"][i] = np.linalg.norm(velocity) >= 1
        x["start_us"][i], x["kind"][i] = now, kinds[first[j]]
        ref.starts.append(first[j])
        t = clock.searchsorted(now + 800_000)
        if t < len(clock):
            ref.next_us[i] = clock[t]
        if t == len(clock) or clock[t] - now > 1_150_000:
            ref.frames.append(None)
            ref.ranked.append(None)
            continue

        x["frame_us"][i] = clock[t]
        group = order[cuts[t] : cuts[t + 1]]
        pool = group[visible[group] & (kinds[group] == x["kind"][i])]
        # Slots have meaning only within a single scene/frame/class.
        pool = pool[np.lexsort((xy[pool, 1], xy[pool, 0]))]
        delay = (clock[t] - now) / SECOND
        d = np.linalg.norm(xy[pool] - history[-1] - velocity * delay, axis=1)
        rank = d.argsort(kind="stable")
        for cut in (2, K):
            if len(rank) > cut and np.array_equal(
                xy[pool[rank[cut - 1]]], xy[pool[rank[cut]]]
            ):
                raise ValueError("indistinguishable candidates at shortlist boundary")
        r = rank[:K]
        x["pool"][i] = len(pool)
        x["slot"][i, : len(r)] = r
        x["point"][i, : len(r)] = xy[pool[r]]
        x["distance"][i, : len(r)] = d[r]
        ref.frames.append(group)
        ref.ranked.append((pool, rank, d))
    return x, ref


def targets(x, ref):
    """Join original actors after the decisions. Never extrapolate censored labels."""
    n = len(ref.starts)
    y = dict(
        next_us=ref.next_us,
        actor=ref.actor[np.asarray(ref.starts, int)],
        status=np.zeros(n, np.int8),
        truth=np.full(n, -1, int),
        truth_slot=np.full(n, -1, int),
        truth_xy=np.full((n, 2), np.nan),
        hard=np.zeros(n, bool),
        broken=np.zeros(n, bool),
        future=np.full((n, len(HORIZONS), 2), np.nan),
        known=np.zeros((n, len(HORIZONS)), bool),
    )
    for i, (start, group, ranked) in enumerate(
        zip(ref.starts, ref.frames, ref.ranked, strict=True)
    ):
        if group is None:
            continue
        own = group[ref.actor[group] == ref.actor[start]]
        if not len(own):
            y["status"][i] = 1
            continue
        (row,) = own
        if not ref.visible[row]:
            y["status"][i] = 2
            continue
        if ref.kind[row] != ref.kind[start]:
            y["status"][i] = 3
            continue
        y["status"][i] = 4
        pool, rank, d = ranked
        (slot,) = np.flatnonzero(pool == row)
        y["truth_slot"][i] = slot
        (y["truth"][i],) = np.flatnonzero(rank == slot)
        y["broken"][i] = ref.segment[row] != ref.segment[start]
        track = ref.tracks[ref.segment[row]]
        t = x["frame_us"][i]
        y["truth_xy"][i] = track.xy[track.times.searchsorted(t)]
        y["hard"][i] = d[slot] > x["distance"][i, 0]
        q = t + SECOND * np.asarray(HORIZONS)
        known = q <= track.times[-1]
        y["known"][i] = known
        y["future"][i, known] = track.at(q[known])
    return y


def _hypotheses(h, seconds):
    """Hold, constant velocity, bounded acceleration from two adjacent 0.6 s spans."""
    p = h[:, -1]
    v = (p - h[:, -7]) / 1.2
    recent = (p - h[:, -4]) / 0.6
    a = (recent - v) / 0.3
    a /= np.maximum(1, np.linalg.norm(a, axis=1, keepdims=True) / 4)
    accelerated = p + (recent + (0.3 + seconds / 2) * a) * seconds
    return np.stack((p, p + v * seconds, accelerated), axis=1)


def motion_scores(history, point, delay):
    """Two directional models. All adaptation is local to the incoming history."""
    t = delay[:, None]
    recent = (history[:, -1] - history[:, -4]) / 0.6
    long = (history[:, -1] - history[:, 0]) / 2
    v = 0.7 * recent + 0.3 * long
    speed = np.linalg.norm(v, axis=1, keepdims=True)
    axis = np.where(speed > 0.05, v / np.maximum(speed, 0.05), [1, 0])
    rotation = np.stack([axis, axis[:, ::-1] * [-1, 1]], axis=2)
    steps = np.diff(history, axis=1) * 5 @ rotation
    jitter = np.median(np.abs(steps - np.median(steps, axis=1, keepdims=True)), axis=1)
    # Base spread for steady motion, increased for a noisy history. Units are metres.
    sigma = np.minimum(np.hypot(0.3, t * ([0.95, 0.5] + 0.5 * jitter)), [2, 1.2])

    # A stopped history supplies no reliable direction. Make the spread
    # isotropic at rest and recover the full directional model by 1 m/s.
    stationary = np.hypot(0.3, t * 0.5)
    sigma = stationary + np.minimum(speed, 1) * (sigma - stationary)

    def energy(delta):
        return 0.5 * np.sum(((delta @ rotation) / sigma[:, None]) ** 2, axis=-1)

    center = history[:, -1] + v * t
    motion = 0.5 * 2.5**2 - energy(point - center[:, None])
    # Hindcast the final 0.8 s of *history* to weight the three continuation modes.
    old = _hypotheses(history[:, :7], 0.8)
    log_w = np.log([0.2, 0.5, 0.3]) - energy(history[:, -1:] - old)
    log_w -= logsumexp(log_w, axis=1, keepdims=True)
    modes = _hypotheses(history, t)
    costs = np.stack(
        [energy(point - mode[:, None]) for mode in modes.transpose(1, 0, 2)], axis=2
    )
    mixture = 0.5 * 2.5**2 + logsumexp(log_w[:, None] - costs, axis=2)
    return motion, mixture


def utilities(x, probability):
    """Net advantage over rejection, in scorer-specific units. Padding is forbidden."""
    valid = x["slot"] >= 0
    p = np.asarray(probability, float)
    if (
        p.shape != (len(valid), 2, K)
        or not np.isfinite(p.transpose(0, 2, 1)[valid]).all()
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("invalid probability")
    # Preserve ordering of all finite float32 sigmoid outputs, including 0 and 1.
    clipped = np.clip(p, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
    logits = np.log(clipped) - np.log1p(-clipped)
    delay = np.where(x["frame_us"] >= 0, (x["frame_us"] - x["start_us"]) / SECOND, 0.0)
    motion, mixture = motion_scores(x["history"], x["point"], delay)
    hybrid = 0.5 * motion + 0.5 * np.clip(logits, -6, 6).mean(axis=1)
    score = np.stack(
        (2 - x["distance"], logits[:, 0], logits[:, 1], motion, hybrid, mixture), axis=1
    )
    if not np.isfinite(score.transpose(0, 2, 1)[valid]).all():
        raise ValueError("non-finite utility")
    return np.where(valid[:, None], score, -np.inf)


def assign(slot, score):
    """Return independent and simultaneous column choices. Never break an optimum tie by input order."""
    if slot.shape != score.shape or slot.ndim != 2 or not score.shape[1]:
        raise ValueError("invalid edge matrix")
    if not np.isfinite(score[slot >= 0]).all():
        raise ValueError("non-finite score")
    use = np.where(slot >= 0, score, -np.inf)
    for a in range(slot.shape[1] - 1):
        remaining = slot[:, a + 1 :]
        if ((remaining >= 0) & (remaining == slot[:, a : a + 1])).any():
            raise ValueError("duplicate slot")
    n = len(use)
    rows = np.arange(n)
    winner = use.argmax(axis=1)
    top = use[rows, winner]
    tied = np.isfinite(top) & ((use == top[:, None]).sum(axis=1) > 1)
    active = top >= 0
    best = np.where(active & ~tied, winner, -1)
    result = np.column_stack([best, best])
    ties = np.column_stack([tied, np.zeros(n, bool)])
    picks = slot[active, winner[active]]
    near_tie = ((use >= 0) & (use >= top[:, None] - 1e-12)).sum(axis=1) > 1
    if not near_tie.any() and len(np.unique(picks)) == len(picks):
        return result, ties

    # No negative edge is eligible. A private no-link column per row gives
    # inclusive thresholds a small preference over rejection at exact equality.
    viable = np.flatnonzero(active)
    use = use[viable]
    r, edge = np.nonzero(use >= 0)
    ids, c = np.unique(slot[viable][r, edge], return_inverse=True)
    m = len(viable)
    cost = np.full((m, len(ids) + m), np.inf)
    cost[r, c] = -use[r, edge]
    cost[np.arange(m), len(ids) + np.arange(m)] = 1e-9

    def solve():
        ix, col = linear_sum_assignment(cost)
        return fsum(cost[ix, col]), col

    minimum, columns = solve()
    # Forbid each chosen decision in turn, including a row's private no-link.
    # Keep only assignments common to all optima. No greedy redistribution.
    for a, (row, col) in enumerate(zip(viable, columns, strict=True)):
        value = cost[a, col]
        cost[a, col] = np.inf
        other, _ = solve()
        cost[a, col] = value
        if other < minimum - 1e-12:
            raise ValueError("unstable optimum")
        result[row, 1] = -1
        if other <= minimum + 1e-12:
            ties[row, 1] = True
        elif col < len(ids):
            (result[row, 1],) = np.flatnonzero(slot[row] == ids[col])
    return result, ties


def decisions(x, score):
    n = len(score)
    choice = np.full((n, len(SCORERS), len(BUDGETS), 2), -1, np.int8)
    tied = np.zeros_like(choice, dtype=bool)
    groups = {}
    for i, key in enumerate(zip(x["scene"], x["frame_us"], x["kind"], strict=True)):
        if x["pool"][i]:
            groups.setdefault(key, []).append(i)
    for rows in groups.values():
        slots, scores = x["slot"][rows], score[rows]
        duplicate = (x["point"][rows, 0] == x["point"][rows, 1]).all(axis=1)
        for j, k in enumerate(BUDGETS):
            options = slots[:, :k]
            if k == 1 and duplicate.any():
                options = options.copy()
                options[duplicate] = -1
            for s in range(len(SCORERS)):
                pick, tie = assign(options, scores[:, s, :k])
                if k == 1:
                    tie[duplicate] = True
                choice[rows, s, j], tied[rows, s, j] = pick, tie
    return dict(choice=choice, tied=tied)


def forecast(x, choice):
    """A single fixed downstream rule. Missing links remain missing at every horizon."""
    if choice.shape != (len(x["point"]),) or ((choice < -1) | (choice >= K)).any():
        raise ValueError("invalid choice")
    p = x["point"][np.arange(len(choice)), choice].copy()
    if not np.isfinite(p[choice >= 0]).all():
        raise ValueError("invalid padded choice")
    p[choice < 0] = np.nan
    return p[:, None] + x["velocity"][:, None] * np.asarray(HORIZONS)[None, :, None]


def read_scene(source, file, scene):
    if source == "VIS2":
        df, times, xy, gap, _ = return_pilot.lumpi_rows(file)
        return prepare(
            df,
            times,
            xy,
            gap,
            "object id",
            "class_id",
            df.visibility.to_numpy() > 0,
            scene,
        )
    if source == "FUT2":
        return prepare(
            *traffic_data.roundabout_rows(file), "track_id", "type", scene=scene
        )
    if source == "WRN3":
        return prepare(
            *traffic_data.lankershim_rows(file), "vehicle_id", "v_class", scene=scene
        )
    raise ValueError("unexpected source")


def _combine(parts):
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def predict(x, infer):
    """Run the historical top-two batch unchanged. Score any extra points separately."""
    n = len(x["pool"])
    probability = np.full((n, len(SEEDS), K), np.nan)
    for start in (0, 2):
        rows, ranks = np.nonzero(x["slot"][:, start : start + 2] >= 0)
        ranks += start
        features = np.asarray(
            [
                transfer.return_features(
                    x["history"][i],
                    x["point"][i, k],
                    (x["frame_us"][i] - x["start_us"][i]) / SECOND,
                )
                for i, k in zip(rows, ranks, strict=True)
            ]
        )
        if start == 0:
            digest = hashlib.sha256(features.tobytes()).hexdigest()
        if not len(rows):
            continue
        seen = set()
        for (width, fraction, seed, selected), p in infer(features):
            if (
                (width, fraction, selected) != (32, 1, True)
                or seed not in SEEDS
                or seed in seen
            ):
                raise ValueError("unexpected trial")
            if p.shape != (len(rows),):
                raise ValueError("wrong prediction count")
            probability[rows, SEEDS.index(seed), ranks] = p
            seen.add(seed)
        if seen != set(SEEDS):
            raise ValueError("missing trial")

    # Coordinate-identical neighbours cannot legitimately differ by seed score.
    same = (x["point"][:, 1:] == x["point"][:, :-1]).all(axis=2)
    different = (probability[:, :, 1:] != probability[:, :, :-1]).any(axis=1)
    if (same & different).any():
        raise ValueError("unstable coincident-point scores")
    score = utilities(x, probability)
    return dict(probability=probability, utility=score, **decisions(x, score)), digest


def parity(x, pred, y, digest):
    """Restore the pilot's aggregate schema and independently check link counts."""
    rows = [
        (moving, STATUS[s], rank if rank < 2 else -1, hard, *d[:2])
        for moving, s, rank, hard, d in zip(
            x["moving"], y["status"], y["truth"], y["hard"], x["distance"], strict=True
        )
    ]
    labels = np.asarray([row[:4] for row in rows], dtype="U16")
    summary = dict(
        input_sha256=digest,
        target_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
        gate=None,
        trials=[],
    )
    if not rows:
        return summary
    present = x["slot"][:, :2] >= 0
    for s, seed in enumerate((None, *SEEDS)):
        p = None if seed is None else pred["probability"][:, s - 1, :2][present]
        counts = return_pilot.metrics(rows, p)
        choice = pred["choice"][:, s, 1, 0]
        for group, mask in (("all", np.ones(len(rows), bool)), ("moving", x["moving"])):
            returned = mask & (y["status"] == 4)
            check = dict(
                correct=returned & (choice == y["truth"]),
                wrong=returned & (choice >= 0) & (choice != y["truth"]),
                abstain=returned & (choice < 0),
                absent_links=mask & (y["status"] == 1) & (choice >= 0),
                score_ties=mask & pred["tied"][:, s, 1, 0],
            )
            for key, flag in check.items():
                if int(flag.sum()) != counts[group][key]:
                    raise ValueError(f"pilot choice drift: {seed} {group} {key}")
        if seed is None:
            summary["gate"] = counts
        else:
            summary["trials"].append(
                dict(width=32, fraction=1, seed=seed, selected=True, **counts)
            )
    return summary


def evaluate(scenes, infer):
    x = _combine([inputs for inputs, _ in scenes])
    pred, digest = predict(x, infer)
    y = _combine([targets(inputs, ref) for inputs, ref in scenes])
    return {**x, **pred, **y}, parity(x, pred, y, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "data", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--device", choices=("mps",), default="mps")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("use a fresh output directory")
    records.check_hash(LOCK)
    if (
        os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
        or not torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS required without CPU fallback")
    lock = args.archive / "lock.json"
    if lock.is_symlink() or records.digest(lock) != LOCK:
        raise ValueError("wrong origin lock")
    digest = records.read(lock)["completed"][return_pilot.TASK]
    args.out.mkdir(mode=0o700)
    torch.set_num_threads(2)

    def infer(features):
        return transfer.infer(
            args.archive,
            return_pilot.TASK,
            digest,
            features,
            args.device,
            selected_only=True,
        )

    report = dict(
        lock=LOCK,
        manifest=digest,
        environment=records.environment(),
        scipy=scipy.__version__,
        device=args.device,
        sources={},
    )
    for source, names in FILES.items():
        print(source, "reading histories", flush=True)
        scenes = [
            read_scene(source, args.data / source / name, j)
            for j, name in enumerate(names)
        ]
        print(
            source,
            "scoring",
            sum(len(x["pool"]) for x, _ in scenes),
            "starts",
            flush=True,
        )
        arrays, summary = evaluate(scenes, infer)
        path = args.out / f"{source}.npz"
        with path.open("xb") as f:
            np.savez(f, allow_pickle=False, **arrays)
        report["sources"][source] = dict(**summary, sha256=records.digest(path))
        print(source, "saved", len(arrays["pool"]), "starts", flush=True)
        del arrays, scenes
    with (args.out / "parity.json").open("x", encoding="utf-8") as f:
        f.write(records.encode(report) + "\n")


if __name__ == "__main__":
    main()
