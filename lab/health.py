"""Predeclared support and transfer checks. Never a deployment authorization."""

import hashlib
import numpy as np
from . import metrics, records

EVIDENCE = (
    "lineage",
    "label_audit",
    "feature_prefix",
    "window_checks",
    "budget",
    "case_roster",
)
ROLES = ("train", "val", "transfer", "test")


def illustrative(task):
    """Permissive thresholds for exercising the software. Never supply study defaults."""
    return dict(
        min_groups=1,
        min_class_groups=int(task == "binary"),
        min_sites=3,
        score_floor=0,
        coverage_floor=0,
        gain_floor=-1,
        gap_ceiling=1,
        sites={role: [f"{role}-site-{i}" for i in range(3)] for role in ROLES},
        evidence={k: records.sha(["demo", k]) for k in EVIDENCE},
    )


def validate(c, task):
    if set(c) != set(illustrative(task)) or set(c["evidence"]) != set(EVIDENCE):
        raise ValueError("missing or unexpected criteria")
    for key in EVIDENCE:
        records.check_hash(c["evidence"][key])
    if len(set(c["evidence"].values())) != len(EVIDENCE):
        raise ValueError("require distinct evidence receipts")
    for k, minimum in [
        ("min_groups", 1),
        ("min_sites", 3),
        ("min_class_groups", int(task == "binary")),
    ]:
        if type(c[k]) is not int or c[k] < minimum:
            raise ValueError(f"invalid {k}")
    if task == "regression" and c["min_class_groups"]:
        raise ValueError("regression has no classes")
    for k in ("score_floor", "coverage_floor", "gain_floor", "gap_ceiling"):
        lower = -1 if k in ("gain_floor", "gap_ceiling") else 0
        if type(c[k]) not in (float, int) or not lower <= c[k] <= 1:
            raise ValueError(f"invalid {k}")
    if set(c["sites"]) != set(ROLES):
        raise ValueError("missing split")
    names = set()
    for sites in c["sites"].values():
        if not isinstance(sites, list) or len(sites) < c["min_sites"]:
            raise ValueError("insufficient planned sites")
        for name in sites:
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError("bad or repeated site")
            names.add(name)


def sample(split, limit=256, mask=None, seed=217):
    """One seeded row per group before any repeats. Stable under file reordering."""
    if mask is None:
        mask = split["known"] & split["available"]

    def key(v):
        return hashlib.sha256(f"{seed}/{v}".encode()).digest()

    buckets = {}
    for i in np.flatnonzero(mask):
        buckets.setdefault(split["group"][i], []).append(i)
    rows = []
    for group, items in buckets.items():
        rows.extend(
            (j, key(group), i)
            for j, i in enumerate(sorted(items, key=lambda i: key(split["case"][i])))
        )
    return np.array([i for _, _, i in sorted(rows)[:limit]], dtype=int)


def support(split, c, role):
    """Count distinct groups of usable labels within each protected slice."""
    expected = set(c["sites"][role])
    seen = set(split["site"])
    if seen - expected:
        raise ValueError("unplanned site")
    known = split["known"]
    usable = known & split["available"]

    def count(m):
        return len(set(split["group"][m]))

    cells = []
    for site in sorted(expected):
        for night in (False, True):
            rows = (split["site"] == site) & (split["night"] == night)
            good = rows & usable
            checks = dict(known_groups=count(rows & known), usable_groups=count(good))
            passed = checks["usable_groups"] >= c["min_groups"]
            if c["min_class_groups"]:
                for y, key in enumerate(["negative_groups", "positive_groups"]):
                    checks[key] = count(good & (split["y"][:, 0] == y))
                    passed &= checks[key] >= c["min_class_groups"]
            cells.append(
                dict(
                    site=site,
                    light="night" if night else "day",
                    status="PASS" if passed else "UNKNOWN",
                    **checks,
                )
            )
    _, sizes = np.unique(split["group"], return_counts=True)
    return dict(
        status=combine(cell["status"] for cell in cells),
        cells=cells,
        largest_group_share=float(sizes.max() / len(known)),
        known_groups=count(known),
        usable_groups=count(usable),
        distinct_histories=len(
            {
                hashlib.sha256(np.where(row == 0, 0, row).tobytes()).digest()
                for row in split["x"][usable]
            }
        ),
        upstream_exclusions="external audit required",
    )


def combine(statuses):
    values = set(statuses)
    if "FAIL" in values:
        return "FAIL"
    return "PASS" if values == {"PASS"} else "UNKNOWN"


def decision(interval, bound, higher=True):
    if interval is None:
        return "UNKNOWN"
    low, high = interval
    if not higher:
        return decision((-high, -low), -bound)
    # Only unit-scale derived proportions and gains use this absolute
    # roundoff allowance. Counts, raw probabilities and distances stay exact.
    allowance = 32 * np.finfo(float).eps
    return (
        "PASS"
        if low >= bound - allowance
        else "FAIL"
        if high < bound - allowance
        else "UNKNOWN"
    )


def _sites(values, minimum):
    if any(v is None for v in values) or len(values) < minimum:
        return None
    # Descriptive percentile interval. Whole sites equally weighted.
    return np.random.default_rng(29).choice(values, (2000, len(values))).mean(axis=1)


def _interval(samples):
    return None if samples is None else np.percentile(samples, [2.5, 97.5]).tolist()


def protected_cells(split, correct, sites, c, delta=None):
    """Resample complete groups within each observed site × light cell."""
    cells = []
    for site in sites:
        for light in ("day", "night"):
            mask = (
                (split["site"] == site)
                & (split["night"] == (light == "night"))
                & split["known"]
            )
            groups, labels = np.unique(split["group"][mask], return_inverse=True)
            arrays = {"coverage": split["available"], "score": correct}
            if delta is not None:
                arrays["gain"] = delta
            values = np.column_stack(
                [np.bincount(labels, weights=x[mask]) for x in arrays.values()]
                + [np.bincount(labels)]
            )
            enough = len(groups) >= max(2, c["min_groups"])
            bounds = {k: None for k in arrays}
            if enough:
                rng = np.random.default_rng(19)
                # Bound temporary storage even when a cell has many groups.
                samples = []
                for _ in range(25):
                    totals = values[
                        rng.integers(len(groups), size=(20, len(groups)))
                    ].sum(1)
                    samples.append(totals[:, :-1] / totals[:, [-1]])
                bounds = {
                    k: _interval(col)
                    for k, col in zip(arrays, np.concatenate(samples).T)
                }
            checks = [decision(bounds[k], c[k + "_floor"]) for k in arrays]
            cells.append(
                dict(
                    site=site,
                    light=light,
                    n=int(mask.sum()),
                    groups=len(groups),
                    intervals=bounds,
                    status=combine(checks),
                    **{
                        k: float(v[mask].mean()) if mask.any() else None
                        for k, v in arrays.items()
                    },
                )
            )
    return cells


def absolute(split, pred, tol, score, c):
    values = [
        score["by_site"].get(name, {}).get("score") for name in c["sites"]["test"]
    ]
    interval = _interval(_sites(values, c["min_sites"]))
    cells = protected_cells(
        split, metrics.hits(split, pred, tol), c["sites"]["test"], c
    )
    return dict(
        site_interval=interval,
        protected=cells,
        status=combine(
            [decision(interval, c["score_floor"])] + [cell["status"] for cell in cells]
        ),
    )


def transfer(split, pred, control, tol, val_score, c):
    """Roles are disjoint. Sites within transfer are paired to their own baseline."""
    correct = metrics.hits(split, pred, tol)
    baseline = metrics.hits(split, control, tol)
    delta = correct.astype(int) - baseline.astype(int)
    n = split["known"]

    def counts(mask):
        valid = n & mask
        total = int(valid.sum())

        def mean(x):
            return float(x[valid].mean()) if total else None

        return dict(
            n=total,
            score=mean(correct),
            coverage=mean(split["available"]),
            gain=mean(delta),
            wins=int((delta[valid] > 0).sum()),
            losses=int((delta[valid] < 0).sum()),
        )

    sites = {name: counts(split["site"] == name) for name in c["sites"]["transfer"]}
    protected = protected_cells(split, correct, sites, c, delta)
    site_scores = [v["score"] for v in sites.values()]
    val = [v["score"] for v in val_score["by_site"].values()]

    def avg(values):
        return None if None in values or not values else float(np.mean(values))

    equal = avg(site_scores)
    dev = avg(val)
    gains = [v["gain"] for v in sites.values()]
    test_sample = _sites(site_scores, c["min_sites"])
    gap = None
    if (
        dev is not None
        and equal is not None
        and test_sample is not None
        and len(val) >= c["min_sites"]
    ):
        gap = (
            np.random.default_rng(31).choice(val, (2000, len(val))).mean(axis=1)
            - test_sample
        )
    checks = {}
    for key, samples in [
        ("score_floor", test_sample),
        ("gain_floor", _sites(gains, c["min_sites"])),
        ("gap_ceiling", gap),
    ]:
        interval = _interval(samples)
        checks[key] = dict(
            interval=interval, status=decision(interval, c[key], key != "gap_ceiling")
        )
    return dict(
        pooled=counts(np.ones_like(n)),
        candidate_metrics=metrics.score(split, pred, tol),
        control_metrics=metrics.score(split, control, tol),
        sites=sites,
        protected=protected,
        equal_site=equal,
        worst=min(site_scores) if equal is not None else None,
        leave_one_out={
            site: avg(site_scores[:i] + site_scores[i + 1 :])
            for i, site in enumerate(sites)
        },
        equal_site_gain=avg(gains),
        gap=dev - equal if equal is not None and dev is not None else None,
        checks=checks,
        status=combine(
            [v["status"] for v in checks.values()] + [r["status"] for r in protected]
        ),
    )
