"""Score a completed prediction ledger against the original actors, including misses."""

from collections import defaultdict
import numpy as np

from . import association as a, motion_decisions as d, motion_models as m


def count(flag):
    return int(np.count_nonzero(flag))


def rate(n, total):
    return n / total if total else None


class Panel:
    """A fixed denominator. Scene-local actors get equal weight in a second view."""

    def __init__(self, actor, mask):
        self.rows = np.flatnonzero(mask)
        self.n = len(self.rows)
        _, self.group, self.size = np.unique(
            actor[self.rows], return_inverse=True, return_counts=True
        )
        self.largest = self.size.argmax() if self.n else None
        self.stats = dict(
            actors=len(self.size),
            largest_actor_n=int(self.size.max(initial=0)),
        )

    def by_actor(self, flag):
        return np.bincount(
            self.group, weights=flag[self.rows], minlength=len(self.size)
        )

    def measure(self, flag):
        totals = self.by_actor(flag)
        return dict(
            **self.stats,
            rate=rate(int(totals.sum()), self.n),
            actor_rate=float((totals / self.size).mean()) if self.n else None,
        )

    def compare(self, candidate, base):
        c, b = candidate[self.rows], base[self.rows]
        gain, loss = count(c & ~b), count(~c & b)
        net = gain - loss
        diff = self.by_actor(candidate) - self.by_actor(base)
        multiple = len(diff) > 1
        return dict(
            n=self.n,
            gained=gain,
            lost=loss,
            both=count(c & b),
            neither=count(~c & ~b),
            net=net,
            delta=rate(net, self.n),
            **self.stats,
            actor_delta=float((diff / self.size).mean()) if self.n else None,
            drop_largest_net=int(net - diff[self.largest]) if multiple else None,
            loo_min_net=int(net - diff.max()) if multiple else None,
            loo_max_net=int(net - diff.min()) if multiple else None,
        )


def slices(x, y):
    ret = y["status"] == 4
    jump = (np.linalg.norm(np.diff(x["history"], axis=1), axis=2) > 4).any(1)
    clean = ret & ~y["broken"] & ~jump
    hard = y["hard"]
    return dict(
        all=np.ones_like(hard),
        moving=x["moving"],
        slower=~x["moving"],
        rival=ret & (x["pool"] >= 2),
        hard=hard,
        ordinary=ret & ~hard,
        continuous=ret & ~y["broken"],
        broken=y["broken"],
        jump=jump,
        no_jump=~jump,
        clean=clean,
        hard_jump=hard & jump,
        hard_no_jump=hard & ~jump,
        hard_clean=hard & clean,
    )


def pair_score(pairs, y, points, correct):
    """Both original futures must be known, both identities correct for positive credit."""
    i, j = pairs.T
    if np.any(y["actor"][i] == y["actor"][j]):
        raise ValueError("self pair")
    ref = y["future"][:, 2]
    known = y["known"][i, 2] & y["known"][j, 2]
    positive = np.linalg.norm(ref[i] - ref[j], axis=1) <= 4
    dist = np.linalg.norm(points[i] - points[j], axis=1)
    answered = np.isfinite(dist)
    near = dist <= 4
    right = correct[i] & correct[j]
    success = near & positive & right
    return dict(
        pairs=len(i),
        known=count(known),
        unknown=count(~known),
        positives=count(positive),
        negatives=count(known & ~positive),
        answered=count(known & answered),
        unavailable=count(known & ~answered),
        unavailable_positive=count(positive & ~answered),
        both_correct=count(known & right),
        true_near=count(success),
        missed=count(positive & ~success),
        wrong_id_near_positive=count(positive & near & ~right),
        false_near=count(known & ~positive & near),
        unknown_near=count(~known & near),
    )


def probability_rows(edges, y):
    # Same eligibility as the S2 binary loss. No padding, no unlabelled edges.
    eligible = np.isin(y["status"], [1, 4])
    for key, p in edges.items():
        if not key.startswith("prob_"):
            continue
        rows, k = np.nonzero(eligible[:, None] & np.isfinite(p))
        expected = y["truth"][rows] == k
        pred = p[rows, k]
        bins = np.minimum(9, (pred * 10).astype(int))
        for idx in range(-1, 10):
            mask = np.ones(len(k), bool) if idx == -1 else bins == idx
            n = count(mask)
            yield dict(
                scorer=key[5:],
                bin=idx,
                edges=n,
                positive=count(expected[mask]),
                mean_p=float(pred[mask].mean()) if n else None,
                brier=float(np.mean((pred[mask] - expected[mask]) ** 2)) if n else None,
            )


def links(x, y, edges, masks, panels, tables):
    ret, truth = y["status"] == 4, y["truth"]
    group = np.unique(
        np.column_stack([x[k] for k in ("scene", "frame_us", "kind")]),
        axis=0,
        return_inverse=True,
    )[1]
    group *= int(x["pool"].max(initial=0)) + 1
    right = {d.CEILING: ret}
    for field, choice in edges.items():
        if not field.startswith("choice_"):
            continue
        key = field[7:]
        taken = choice >= 0
        correct = right[key] = ret & (choice == truth)
        if np.any((choice < -1) | (choice >= a.K)) or np.any(choice >= x["pool"]):
            raise ValueError("invalid choice")
        rows = np.flatnonzero(taken)
        claims = group[rows] + x["slot"][rows, choice[rows]]
        _, inv, freq = np.unique(claims, return_inverse=True, return_counts=True)
        shared = np.zeros_like(ret)
        shared[rows] = freq[inv] > 1
        if key.endswith("_joint") and shared.any():
            raise ValueError("joint claim duplicated")
        for name, mask in masks.items():
            p = panels[name, 0]
            accepted = taken & mask
            tables["links"].append(
                dict(
                    slice=name,
                    link=key,
                    starts=count(mask),
                    returns=p.n,
                    accepted=count(accepted),
                    ties=count(mask & edges["tie_" + key]),
                    shared=count(mask & shared),
                    correct=count(mask & correct),
                    wrong=count(accepted & ret & ~correct),
                    refused=count(mask & ret & ~taken),
                    top1=count(mask & ret & (truth < 1)),
                    top2=count(mask & ret & (truth < 2)),
                    top4=count(mask & ret & (truth < 4)),
                    **p.measure(correct),
                    **{
                        s: count(mask & (y["status"] == i))
                        for i, s in enumerate(a.STATUS)
                        if i != 4
                    },
                    **{
                        s + "_links": count(accepted & (y["status"] == i))
                        for i, s in enumerate(a.STATUS)
                        if i != 4
                    },
                )
            )
    return right


def error_summary(errors):
    if not len(errors):
        return dict(mean_m=None, median_m=None, p95_m=None)
    median, tail = np.percentile(errors, [50, 95])
    return dict(mean_m=errors.mean(), median_m=median, p95_m=tail)


def forecast_scores(y, edges, preds, right, panels, tables):
    hits = {}
    for key, points in preds.items():
        link, rule = key.split("__")
        correct = right[link]
        emitted = correct if link == d.CEILING else edges["choice_" + link] >= 0
        if (
            points.shape != y["future"].shape
            or not np.where(
                emitted[:, None, None], np.isfinite(points), np.isnan(points)
            ).all()
        ):
            raise ValueError("inconsistent forecast availability")
        error = np.linalg.norm(points - y["future"], axis=2)
        near = error <= 2
        hit = hits[key] = near & correct[:, None]
        tables["pairs"].append(
            dict(
                link=link,
                rule=rule,
                **pair_score(edges["pairs"], y, points[:, 2], correct),
            )
        )
        for (name, seconds), panel in panels.items():
            if not seconds:
                continue
            k = m.HORIZONS.index(seconds)
            idx = panel.rows
            returned = panels[name, 0].n
            values = error[idx, k]
            values = values[np.isfinite(values)]
            good = count(correct[idx])
            tables["forecasts"].append(
                dict(
                    slice=name,
                    link=link,
                    rule=rule,
                    seconds=seconds,
                    returns=returned,
                    known=panel.n,
                    unknown=returned - panel.n,
                    emitted=len(values),
                    correct=good,
                    wrong=len(values) - good,
                    unavailable=panel.n - len(values),
                    near=count(near[idx, k]),
                    hit=count(hit[idx, k]),
                    **panel.measure(hit[:, k]),
                    **error_summary(values),
                )
            )
    return hits


def comparisons(right, hits):
    """Paired identity, same assignment, same predictor, and end-to-end contrasts."""
    for name, correct in right.items():
        if name == d.CEILING:
            continue
        alternatives = [d.FIXED, "gate_joint"]
        if name.endswith("_joint"):
            alternatives.append(name.removesuffix("_joint") + "_independent")
        for base in dict.fromkeys(alternatives):
            if name != base:
                yield 0, name, base, correct, right[base]
    for key, hit in hits.items():
        link, rule = key.split("__")
        alternatives = [f"{link}__{r}" for r in ("incoming", "gap")]
        if link != d.CEILING:
            alternatives.extend(
                f"{base}__{r}"
                for base in (d.FIXED, "gate_joint", "motion_joint")
                for r in ("incoming", "gap", rule)
            )
            if link.endswith("_joint"):
                alternatives.append(
                    link.removesuffix("_joint") + "_independent__" + rule
                )
            alternatives.append(f"{d.CEILING}__{rule}")
        for base in dict.fromkeys(alternatives):
            if key != base and base in hits:
                for k, seconds in enumerate(m.HORIZONS):
                    yield seconds, key, base, hit[:, k], hits[base][:, k]


def analyse(source, x, y, edges, predictions, diagnostic):
    actor = np.unique(
        np.column_stack([x["scene"], y["actor"]]), axis=0, return_inverse=True
    )[1]
    masks = slices(x, y)
    known = {0: y["status"] == 4, **dict(zip(m.HORIZONS, y["known"].T, strict=True))}
    panels = {
        (name, sec): Panel(actor, mask & eligible)
        for name, mask in masks.items()
        for sec, eligible in known.items()
    }
    tables = defaultdict(list)
    tables["probability"].extend(probability_rows(edges, y))
    right = links(x, y, edges, masks, panels, tables)
    hits = forecast_scores(y, edges, predictions | diagnostic, right, panels, tables)
    for seconds, key, base, candidate, baseline in comparisons(right, hits):
        for name in masks:
            paired = panels[name, seconds].compare(candidate, baseline)
            unknown = panels[name, 0].n - paired["n"]
            tables["changes"].append(
                dict(
                    slice=name,
                    seconds=seconds,
                    candidate=key,
                    base=base,
                    **paired,
                    unknown=unknown,
                    net_lower=paired["net"] - unknown,
                    net_upper=paired["net"] + unknown,
                )
            )
    for rows in tables.values():
        for row in rows:
            row["source"] = source
    return tables


def variation(rows):
    """Unweighted descriptive summaries. Each source and seed stays identifiable."""
    import re

    by_source, by_seed = defaultdict(list), defaultdict(list)
    for row in rows:
        key = row["link"] + ("__" + row["rule"] if "rule" in row else "")
        label = row["slice"], row.get("seconds", 0)
        by_source[(*label, key)].append(row)
        if re.search(r"(?<=\d)s\d+", key):
            by_seed[(*label, re.sub(r"(?<=\d)s\d+", "s*", key), row["source"])].append(
                row
            )
    for axis, groups in (("family", by_source), ("seed", by_seed)):
        for (panel, seconds, key, *source), records in groups.items():
            values = [r["rate"] for r in records if r["rate"] is not None]
            yield dict(
                axis=axis,
                source=source[0] if source else "equal_family",
                slice=panel,
                seconds=seconds,
                candidate=key,
                supported=len(values),
                total=len(records),
                mean=np.mean(values) if values else None,
                minimum=min(values, default=None),
                maximum=max(values, default=None),
                sd=np.std(values) if values else None,
            )
