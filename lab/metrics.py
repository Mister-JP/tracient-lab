"""Count each known decision once. Unsupported quantities remain null."""

import numpy as np


def _ratio(a, b):
    return float(a / b) if b else None


def _confident(p, threshold):
    # The four declared cutoffs have at most two decimal places. Compare both
    # tails in the saved probability dtype, without subtracting p from one.
    kind = p.dtype if p.dtype.kind == "f" else np.dtype("float64")
    low, high = np.asarray([round(1 - threshold, 2), threshold], dtype=kind)
    return (p <= low) | (p >= high)


def _classification(y, p, missed):
    y, p = y.ravel(), p.ravel()
    confident = _confident(p, 0.9)
    p = p.astype(float)
    call = p >= 0.5
    tp, fp, tn, fn = [
        int(np.sum((y == truth) & (call == decision)))
        for truth, decision in [(1, 1), (0, 1), (0, 0), (1, 0)]
    ]
    unseen = int(missed.sum())
    out = dict(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        missed_positive=unseen,
        missed_negative=len(missed) - unseen,
    )
    for name, hits, errors, misses in [
        ("positive", tp, fp, fn + unseen),
        ("negative", tn, fn, fp + len(missed) - unseen),
    ]:
        out[name] = dict(
            precision=_ratio(hits, hits + errors),
            recall=_ratio(hits, hits + misses),
            f1=_ratio(2 * hits, 2 * hits + errors + misses),
        )
    # Five fixed probability bins, with 1.0 in the last one.
    out["brier"] = float(np.mean((p - y) ** 2)) if len(y) else None
    out["calibration"] = []
    for i in range(5):
        inside = np.minimum((p * 5).astype(int), 4) == i
        n = int(inside.sum())
        out["calibration"].append(
            dict(
                count=n,
                probability=_ratio(p[inside].sum(), n),
                observed=_ratio(y[inside].sum(), n),
            )
        )
    out["confident_calls"] = int(confident.sum())
    out["confident_errors"] = int(((call != y) & confident).sum())
    return out


def _regression(y, p):
    if not len(y):
        return dict(bias=None, rmse=None, median=None, p95=None)
    gap = np.linalg.norm(p - y, axis=1)
    return dict(
        bias=(p - y).mean(0).tolist(),
        rmse=float(np.sqrt(np.mean(gap**2))),
        median=float(np.median(gap)),
        p95=float(np.percentile(gap, 95)),
    )


def hits(split, pred, tolerance):
    if pred.shape != split["y"].shape or not np.isfinite(pred).all():
        raise ValueError("invalid predictions")
    if tolerance is None:
        if pred.shape[1] != 1 or (pred < 0).any() or (pred > 1).any():
            raise ValueError("invalid probabilities")
        good = (pred[:, 0] >= 0.5) == split["y"][:, 0]
    else:
        good = np.linalg.norm(pred.astype(float) - split["y"], axis=1) <= tolerance
    return good & split["known"] & split["available"]


def audit(split, pred, tolerance):
    """First three validation examples in each outcome, separately by lighting."""
    good = hits(split, pred, tolerance)
    known, seen = split["known"], split["available"]
    samples = []
    for label, mask in (
        ("Miss", known & seen & ~good),
        ("Hit", good),
        ("No input", known & ~seen),
        ("Unknown", ~known),
    ):
        for night in (False, True):
            for i in np.flatnonzero(mask & (split["night"] == night))[:3]:
                samples.append(
                    dict(
                        case=str(split["case"][i]),
                        site=str(split["site"][i]),
                        light="Night" if night else "Day",
                        outcome=label,
                        issue_ms=str(split["issue"][i]),
                        age_ms=int(split["issue"][i]) - int(split["time"][i, -1])
                        if seen[i]
                        else None,
                        prediction=pred[i].tolist() if seen[i] else None,
                        target=split["y"][i].tolist() if known[i] else None,
                    )
                )
    return samples


def curve(split, pred, tolerance):
    good = hits(split, pred, tolerance)

    def stat(mask):
        m = mask & split["known"]
        n = int(m.sum())
        return dict(known=n, hits=int(good[m].sum()), score=_ratio(good[m].sum(), n))

    return dict(
        overall=stat(split["known"]),
        day=stat(~split["night"]),
        night=stat(split["night"]),
        sites={
            str(site): stat(split["site"] == site) for site in np.unique(split["site"])
        },
    )


def score(split, pred, tolerance):
    """Conditional errors and calibration are always paired with coverage."""
    correct = hits(split, pred, tolerance)

    def sliced(rows):
        known = rows & split["known"]
        ok = known & split["available"]
        n, k, h = map(int, (known.sum(), ok.sum(), (rows & correct).sum()))
        y, p = split["y"][ok].astype(float), pred[ok]
        extra = (
            _classification(y, p, split["y"][known & ~ok])
            if tolerance is None
            else _regression(y, p)
        )
        return dict(
            cases=int(rows.sum()),
            known=n,
            calls=k,
            hits=h,
            no_call=n - k,
            coverage=_ratio(k, n),
            score=_ratio(h, n),
            conditional=_ratio(h, k),
            **extra,
        )

    night = split.get("night")
    result = sliced(np.ones_like(split["known"]))
    if tolerance is None:
        result["confidence"] = []
        for threshold in (0.5, 0.7, 0.9, 0.99):
            accepted = (
                split["known"] & split["available"] & _confident(pred[:, 0], threshold)
            )
            k, h = int(accepted.sum()), int(correct[accepted].sum())
            result["confidence"].append(
                dict(
                    threshold=threshold,
                    calls=k,
                    hits=h,
                    coverage=_ratio(k, result["known"]),
                    on_calls=_ratio(h, k),
                    all_known=_ratio(h, result["known"]),
                )
            )
    result["by_light"] = (
        dict(day=sliced(~night), night=sliced(night)) if night is not None else {}
    )
    result["by_site"] = {
        str(site): sliced(split["site"] == site) for site in np.unique(split["site"])
    }
    return result


def paired(split, pred, control, tolerance):
    """Same rows. Bootstrap the mean paired change over complete groups, not frames."""
    candidate, baseline = hits(split, pred, tolerance), hits(split, control, tolerance)
    delta = candidate.astype(int) - baseline.astype(int)
    mask = split["known"]
    groups, idx = np.unique(split["group"][mask], return_inverse=True)
    means = np.bincount(idx, weights=delta[mask]) / np.bincount(idx)
    ci = None
    if len(groups) >= 2:
        rng = np.random.default_rng(17)
        boot = [rng.choice(means, len(means)).mean() for _ in range(500)]
        ci = np.percentile(boot, [2.5, 97.5]).tolist()
    return dict(
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        ties=int((mask & (delta == 0)).sum()),
        groups=len(groups),
        case_gain=float(delta[mask].mean()),
        group_gain=float(means.mean()),
        group_interval=ci,
    )
