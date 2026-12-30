"""Causal scene histories and masked future labels on a common metric clock."""

from __future__ import annotations

from collections import Counter

import numpy as np

PAST = np.arange(-5, 1) * 200_000
LEADS = np.array([1, 2, 3, 5]) * 1_000_000
MISSING = 3
RADIUS = 30.0


def scene_inputs(history, kinds):
    """Focal track and two nearest other measured tracks. Input order breaks ties."""
    hist = np.asarray(history, dtype=np.float64)
    kinds = np.asarray(kinds)
    n = len(hist)
    if (
        hist.shape != (n, 6, 2)
        or not np.isfinite(hist).all()
        or kinds.shape != (n,)
        or not np.isin(kinds, [0, 1, 2]).all()
    ):
        raise ValueError("expected complete 5 Hz histories with road users")
    pos = hist[:, -1]
    idx = np.full((n, 3), n, dtype=int)
    idx[:, 0] = np.arange(n)
    if n > 1:
        # Sorting the complete small frame makes equal distances deterministic.
        d2 = ((pos[:, None] - pos[None]) ** 2).sum(axis=-1)
        np.fill_diagonal(d2, np.inf)
        j = np.argsort(d2, axis=1, kind="stable")[:, :2]
        idx[:, 1 : 1 + j.shape[1]] = np.where(
            np.take_along_axis(d2, j, axis=1) <= RADIUS**2, j, n
        )
    return _gather(hist, kinds, idx)


def _gather(hist, kinds, idx):
    if not len(hist):
        return np.zeros((0, 3, 6, 2), np.float32), np.zeros((0, 3), np.int64)
    mask = idx == len(hist)
    idx = np.where(mask, 0, idx)
    x = hist[idx] - hist[:, None, -1:, :]
    return np.where(mask[..., None, None], 0.0, x).astype(np.float32), np.where(
        mask, MISSING, kinds[idx]
    ).astype(np.int64)


def _scene_groups(hist, kind, time):
    # Sort each timestamp independently. No sampling by survival.
    order = np.argsort(time, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(time[order])) + 1, len(time)]
    x = np.empty((len(order), 3, 6, 2), np.float32)
    k = np.empty((len(order), 3), np.int64)
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        ids = order[lo:hi]
        x[ids], k[ids] = scene_inputs(hist[ids], kind[ids])
    return x, k


def _sample(t, xy, seg, origins, offsets):
    """Interpolate within one continuous segment. The past cannot use a future point."""
    query = t[origins, None] + offsets
    # Monotone clock with guards wider than any query even for adjacent segments.
    shift = seg * 10_000_000
    key = t + shift
    pos = np.searchsorted(key, query + shift[origins, None])
    right = pos.clip(0, len(t) - 1)
    left = np.where(
        key[right] == query + shift[origins, None], right, (right - 1).clip(0)
    )
    ok = (
        (seg[left] == seg[origins, None])
        & (seg[right] == seg[origins, None])
        & (t[left] <= query)
        & (t[right] >= query)
    )
    if np.any(ok & (offsets <= 0) & (right > origins[:, None])):
        raise AssertionError("noncausal past interpolation")
    fraction = np.where(ok, (query - t[left]) / np.maximum(1, t[right] - t[left]), 0.0)
    out = xy[left] + fraction[..., None] * (xy[right] - xy[left])
    return out, ok


def examples(us, actor, kind, xy, issue_times, max_gap_us):
    """One recording, metric positions, integer IDs. Class 3 is an explicit break."""
    us, actor, kind, issue_times = map(np.asarray, (us, actor, kind, issue_times))
    xy = np.asarray(xy, dtype=np.float64)
    n = len(us)
    if (
        not n
        or xy.shape != (n, 2)
        or not np.isfinite(xy).all()
        or any(
            arr.dtype.kind != "i" or arr.ndim != 1
            for arr in (us, actor, kind, issue_times)
        )
        or actor.size != n
        or kind.size != n
        or not np.isin(kind, [0, 1, 2, 3]).all()
        or not 0 < max_gap_us <= 350_000
        or np.any(us < 0)
        or us.max() > 4_000_000_000_000_000
    ):
        raise ValueError("malformed track recording")
    i = np.lexsort((us, actor))
    us, actor, kind, xy = us[i], actor[i], kind[i], xy[i]
    dt = np.diff(us)
    same = actor[1:] == actor[:-1]
    if np.any(same & (dt == 0)):
        raise ValueError("ambiguous identity")
    cut = ~same | (dt > max_gap_us) | (kind[1:] != kind[:-1])
    seg = np.r_[0, np.cumsum(cut)]
    # Remove large backwards time resets between trajectories in the search clock.
    t = us - us.min()
    reset = np.cumsum(np.r_[0, np.where(cut, -dt, 0)])
    t += reset
    origin = np.flatnonzero((kind < 3) & np.isin(us, issue_times))
    history, ok = _sample(t, xy, seg, origin, PAST)
    valid = ok.all(axis=1)
    at = origin[valid]
    hist = history[valid]
    x, k = _scene_groups(hist, kind[at], us[at])
    ends, mask = _sample(t, xy, seg, at, LEADS)
    y = np.where(mask[..., None], ends - xy[at, None], 0.0).astype(np.float32)
    keep = mask[:, 2]
    meta = Counter(
        rows=n,
        actors=len(np.unique(actor)),
        segments=int(seg[-1]) + 1,
        excluded=int((kind == 3).sum()),
        starts=len(origin),
        past=len(at),
        eligible=int(keep.sum()),
        with_neighbor=int(((k[:, 1] != 3) & keep).sum()),
    )
    data = dict(
        x=x[keep],
        kind=k[keep],
        y=y[keep],
        known=mask[keep],
        actor=actor[at][keep],
        tick=us[at][keep],
    )
    if not np.isfinite(data["x"]).all() or not np.isfinite(data["y"]).all():
        raise ValueError("unrepresentable displacement")
    return data, dict(meta)
