"""Frozen sequence-model transfer checks on development data, without fitting.

A track is one uninterrupted interval. Input times are integer microseconds.
A start is the first sample of each wall-clock second with sufficient history,
or a declared observation cutoff. Only strictly simultaneous peers are used.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from . import engine, records

SECOND = 1_000_000
HORIZONS = (1, 2, 3, 5)
GRID = np.arange(-10, 1, dtype=np.int64) * 200_000


@dataclass(frozen=True)
class Track:
    times: np.ndarray
    xy: np.ndarray
    vulnerable: np.ndarray

    def at(self, t):
        return np.column_stack([np.interp(t, self.times, v) for v in self.xy.T])


def segments(t, xy, vr, max_gap):
    """Reject ambiguous clocks. Split on missing frames before interpolating."""
    t, xy = np.asarray(t), np.asarray(xy, dtype=float)
    vr = np.broadcast_to(vr, (len(t),)).astype(bool)
    if (
        t.ndim != 1
        or not np.issubdtype(t.dtype, np.signedinteger)
        or xy.shape != (len(t), 2)
        or not np.isfinite(xy).all()
        or not len(t)
        or max_gap <= 0
        or np.any(t[1:] <= t[:-1])
    ):
        raise ValueError("invalid trajectory or non-increasing time")
    t = t.astype(np.int64, copy=False)
    edges = np.r_[0, np.flatnonzero(np.diff(t) > max_gap) + 1, len(t)]
    return [
        Track(t[left:right], xy[left:right], vr[left:right])
        for left, right in zip(edges, edges[1:])
    ]


def motion(xy):
    # Least squares on six 200 ms samples, as in the original training adapter.
    v = np.arange(-2.5, 3) @ xy[-6:] / 3.5
    speed = np.linalg.norm(v)
    axis = v / speed if speed > 0.05 else np.array([1.0, 0.0])
    return v, np.column_stack([axis, [-axis[1], axis[0]]])


def features(xy, peer, vr):
    v, rot = motion(xy)
    relative = (xy - xy[-1]) @ rot
    inputs = [np.diff(relative, axis=0) * 5, relative[1:], np.full(10, float(vr))]
    if peer is None:
        inputs.append(np.zeros((10, 5)))
    else:
        d = (peer - xy) @ rot
        inputs.extend([d[1:], np.diff(d, axis=0) * 5, np.ones(10)])
    return np.column_stack(inputs), v, rot


def return_features(xy, point, delay):
    v, rot = motion(xy)
    delta = point - xy[1:] - np.diff(xy, axis=0) * 5 * (delay - GRID[1:, None] / SECOND)
    gap = np.linalg.norm(point - xy[-1] - v * delay)
    return np.column_stack(
        [
            np.linalg.norm(delta, axis=1),
            np.linalg.norm(np.diff(xy, axis=0) * 5, axis=1),
            delta @ rot,
            np.full(10, gap),
            np.full(10, delay),
        ]
    )


def proximity(xy, peer):
    d = peer - xy
    rel = motion(peer)[0] - motion(xy)[0]
    closest = np.clip(-d[-1] @ rel / max(rel @ rel, 1e-9), 0, 3)
    lengths = np.linalg.norm(d, axis=1)
    a, b = np.diff(xy, axis=0) * 5, np.diff(peer, axis=0) * 5
    x = np.column_stack(
        [
            np.diff(lengths) * 5,
            np.linalg.norm(a, axis=1),
            np.linalg.norm(b, axis=1),
            lengths[1:],
            np.linalg.norm(a - b, axis=1),
        ]
    )
    return x, float(np.linalg.norm(d[-1] + closest * rel) <= 4)


def histories(tracks, cutoff=None):
    """One-pass roster construction. Track IDs supply histories only."""
    groups = {}
    for j, s in enumerate(tracks):
        t = s.times
        first = np.r_[True, np.diff(t // SECOND) > 0] if cutoff is None else t == cutoff
        for i in np.flatnonzero(first & (t >= t[0] + 2 * SECOND)):
            # Never interpolate with a sample later than the decision.
            q = t[i] + GRID
            history = np.column_stack(
                [np.interp(q, t[: i + 1], v[: i + 1]) for v in s.xy.T]
            )
            groups.setdefault(int(t[i]), []).append((j, history, s.vulnerable[i]))
    return groups


def starts(tracks, cutoff=None, context=True):
    for now, actors in sorted(histories(tracks, cutoff).items()):
        pos = np.array([h[-1] for _, h, _ in actors])
        for i, (j, xy, vr) in enumerate(actors):
            k = None
            if context and len(actors) > 1:
                d = np.linalg.norm(pos - pos[i], axis=1)
                d[i] = np.inf
                best = np.argmin(d)
                if d[best] <= 25 and (d == d[best]).sum() == 1:
                    k = actors[best]
            yield now, j, xy, vr, k


def near_target(a, b, now):
    end = now + 3 * SECOND
    if min(a.times[-1], b.times[-1]) < end:
        return np.nan
    # Equal-time samples on a common 5 Hz grid. A distance proxy only.
    q = np.arange(now + 200000, end + 1, 200000)
    return float(np.linalg.norm(a.at(q) - b.at(q), axis=1).min() <= 4)


def cases(tracks, cutoff=None, context=True):
    """Inputs, residual targets (NaN where censored), proximity diagnostics."""
    for now, j, xy, vr, peer in starts(tracks, cutoff, context):
        s = tracks[j]
        x, v, rot = features(xy, None if peer is None else peer[1], vr)
        q = now + SECOND * np.array(HORIZONS)
        targets = (s.at(q) - xy[-1] - np.outer(HORIZONS, v)) @ rot
        targets[q > s.times[-1]] = np.nan
        pair = None
        if peer is not None and np.linalg.norm(peer[1][-1] - xy[-1]) > 4:
            px, base = proximity(xy, peer[1])
            pair = px, base, near_target(s, tracks[peer[0]], now)
        yield x, targets, np.linalg.norm(v), vr, pair


def verified_runs(path, name, manifest_hash):
    """Load only local weights whose archive manifest is pinned by the caller."""
    folder = Path(path) / name
    if folder.is_symlink() or folder.resolve().parent != Path(path).resolve():
        raise ValueError("invalid training directory")
    meta = records.verify(folder, manifest_hash)
    if meta["phase"] != "fit" or meta["status"] != "complete":
        raise ValueError("unfinished training")
    for trial in meta["trials"]:
        rel = f"{trial['id']}/epoch-{trial['best']}.pt"
        f = folder / rel
        if not f.resolve().is_relative_to(folder.resolve()):
            raise ValueError("path escapes archive")
        if (
            trial["status"] != "complete"
            or records.digest(f) != meta["write_digests"][rel]
        ):
            raise ValueError("changed weights")
        yield trial, f, trial["id"] in meta["selected"]


def infer(path, name, manifest_hash, inputs, device, *, selected_only=False):
    if not len(inputs):
        return
    x = np.ascontiguousarray(inputs, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("non-finite inputs")
    binary = not name.startswith("S6_")
    task = "binary" if binary else "regression"
    spec = {"x": x, "y": np.empty((1, 1 if binary else 2))}
    for trial, f, selected in verified_runs(path, name, manifest_hash):
        if selected_only and not selected:
            continue
        cfg = {**trial["config"], "device": device}
        model = engine.restore(spec, task, cfg, f)
        with torch.inference_mode():
            y = torch.cat(
                [
                    model(torch.from_numpy(z).to(device)).cpu()
                    for z in np.array_split(x, 1 + (len(x) - 1) // 512)
                ]
            )
            if binary:
                y = y.sigmoid().flatten()
        if not torch.isfinite(y).all():
            raise ValueError("non-finite prediction")
        yield (cfg["width"], trial["fraction"], cfg["seed"], selected), y.numpy()


def scores(y, p, mask=None):
    """One forecast per start, no best-of-K. Count missing outcomes separately."""
    y, p = np.asarray(y), np.asarray(p)
    if y.shape != p.shape or not np.isfinite(p).all() or np.isinf(y).any():
        raise ValueError("invalid prediction or target")
    if y.ndim == 1:
        if (
            not np.isin(y[np.isfinite(y)], [0, 1]).all()
            or (p < 0).any()
            or (p > 1).any()
        ):
            raise ValueError("invalid binary inputs")
    elif (
        y.ndim != 2 or y.shape[1] != 2 or (np.isnan(y[:, 0]) != np.isnan(y[:, 1])).any()
    ):
        raise ValueError("invalid coordinate target")
    if mask is not None:
        y, p = y[mask], p[mask]
    good = np.isfinite(y) if y.ndim == 1 else np.isfinite(y).all(1)
    out = dict(
        starts=len(y),
        known=int(good.sum()),
        missing=int((~good).sum()),
        coverage=float(good.mean()) if len(good) else None,
    )
    if not good.any():
        return out
    y, p = y[good], p[good]
    if y.ndim == 1:
        out.update(
            positive=int(y.sum()),
            tp=int(((p >= 0.5) & (y == 1)).sum()),
            fp=int(((p >= 0.5) & (y == 0)).sum()),
            brier=float(np.mean((p - y) ** 2)),
        )
    else:
        d = np.linalg.norm(p - y, axis=1)
        out.update(
            hit=int((d <= 2).sum()),
            rate=float((d <= 2).mean()),
            mean_m=float(d.mean()),
            median_m=float(np.median(d)),
            p90_m=float(np.percentile(d, 90)),
        )
    return out
