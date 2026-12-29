"""Reconcile an exposed development replay and tabulate fixed, paired comparisons."""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import association as a
from . import records, transfer


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(actual, expected, key):
    """Only the Brier score may drift. All classification and roster counts are exact."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), key)
        for field in expected:
            compare(actual[field], expected[field], f"{key}.{field}")
    elif key.endswith(".candidate.brier"):
        require(
            type(actual) in (int, float)
            and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
            key,
        )
    else:
        require(actual == expected and isinstance(actual, bool) == isinstance(expected, bool), key)


def selected(trials, expected):
    rows = [t for t in trials if t["selected"] is True]
    require(len(trials) == expected and len(rows) == len(a.SEEDS), "trial count")
    by_seed = {t["seed"]: t for t in rows}
    require(set(by_seed) == set(a.SEEDS), "selected seeds")
    return by_seed


def check_support(x):
    returned = x["status"] == 4
    truth, pool = x["truth"], x["pool"]
    require(np.all(np.where(returned, (truth >= 0) & (truth < pool), truth == -1)), "ranks")
    require(np.all((x["status"] == 0) == (x["frame_us"] == -1)), "frame status")
    require(np.all((pool >= 0) & ((pool == 0) | (x["status"] != 0))), "pool")
    require(np.all((x["slot"] >= -1) & (x["slot"] < pool[:, None])), "slot")
    i = np.flatnonzero(returned & (truth < a.K))
    require(np.array_equal(x["truth_slot"][i], x["slot"][i, truth[i]]), "truth slot")
    require(np.array_equal(x["truth_xy"][i], x["point"][i, truth[i]]), "truth point")
    require(not ((x["hard"] | x["broken"] | x["known"].any(1)) & ~returned).any(), "eligibility")
    require(
        np.all(np.where(x["known"][:, :, None], np.isfinite(x["future"]), np.isnan(x["future"]))),
        "future support",
    )
    require(not np.any(x["known"][:, 1:] & ~x["known"][:, :-1]), "future discontinuity")
    require(np.array_equal(x["slot"] >= 0, np.arange(a.K) < x["pool"][:, None]), "padding")
    require(np.array_equal(x["utility"], a.utilities(x, x["probability"])), "utilities")


def verified_source(path, source, current, previous):
    require(not path.is_symlink() and records.digest(path) == current["sha256"], "NPZ digest")
    with np.load(path, allow_pickle=False) as archive:
        x = dict(archive)
    require(len(previous["scenes"]) == len(a.FILES[source]), "scene count")
    for j, name in enumerate(a.FILES[source]):
        scene = previous["scenes"][j]
        require(scene["file"] == name and scene["starts"] == np.sum(x["scene"] == j), "roster")
    require(np.isin(x["scene"], range(len(a.FILES[source]))).all(), "scene index")
    require(np.isin(x["status"], range(len(a.STATUS))).all(), "status")
    check_support(x)

    # Recreate exact pilot input bytes in row-major candidate order, without inference.
    digest = hashlib.sha256()
    for i, k in zip(*np.nonzero(x["slot"][:, :2] >= 0), strict=True):
        delay = (x["frame_us"][i] - x["start_us"][i]) / a.SECOND
        digest.update(transfer.return_features(x["history"][i], x["point"][i, k], delay).tobytes())
    replay = a.parity(x, x, x, digest.hexdigest())
    trials = selected(replay["trials"], 2)
    for other, count in ((current, 2), (previous, 12)):
        for key in ("gate", "input_sha256", "target_sha256"):
            compare(other[key], replay[key], f"{source}.{key}")
        compare(selected(other["trials"], count), trials, f"{source}.trials")
    return x


def count(mask):
    return int(np.count_nonzero(mask))


def histogram(values):
    values, frequency = np.unique(values, return_counts=True)
    return {str(k): int(n) for k, n in zip(values, frequency, strict=True)}


def exposure(x, mask, actor):
    ids, n = np.unique(actor[mask], return_counts=True)
    top = ids[n == n.max()] if len(n) else []
    first = np.unique(actor, return_index=True)[1]
    keys = [[int(x["scene"][i]), int(x["actor"][i])] for i in first[top]]
    return dict(
        n=count(mask),
        actors=len(n),
        starts_per_actor=histogram(n),
        top_keys=keys,
        top_n=int(n.max()) if len(n) else 0,
        pool=histogram(x["pool"][mask]),
        rank=histogram(x["truth"][mask]),
        ceiling={str(k): count(mask & (x["truth"] >= 0) & (x["truth"] < k)) for k in a.BUDGETS},
    )


def paired(mask, actor, hit, controls):
    """Equal weights within supported actors, and range after any single actor deletion."""
    n = count(mask)
    group = actor[mask]
    sizes = np.bincount(group)
    occupied = sizes > 0
    sizes = sizes[occupied]

    def by_actor(flag):
        return np.bincount(group, weights=flag[mask])[occupied]

    wins = by_actor(hit)
    result = dict(
        n=n,
        actors=len(sizes),
        hit=count(mask & hit),
        actor_rate=float((wins / sizes).mean()) if n else None,
    )
    for label, base in controls.items():
        gains = count(mask & hit & ~base)
        losses = count(mask & ~hit & base)
        delta = wins - by_actor(base)
        rest = gains - losses - delta
        result.update(
            {
                f"gain_{label}": gains,
                f"loss_{label}": losses,
                f"net_{label}": gains - losses,
                f"actor_delta_{label}": float((delta / sizes).mean()) if n else None,
                f"loo_min_{label}": int(rest.min()) if len(rest) > 1 else None,
                f"loo_max_{label}": int(rest.max()) if len(rest) > 1 else None,
            }
        )
    return result


def shared(group, slot, linked):
    """Identify observations by their within-frame slot. A row's rank is not an ID."""
    _, inverse, freq = np.unique(
        group[linked] + slot[linked], return_inverse=True, return_counts=True
    )
    claims = np.zeros(len(group), bool)
    claims[linked] = freq[inverse] > 1
    return claims, count(freq > 1)


def outcomes(x, pick):
    correct = (pick >= 0) & (pick == x["truth"])
    hits = np.linalg.norm(a.forecast(x, pick) - x["future"], axis=2) <= 2
    point = x["point"][np.arange(len(pick)), np.maximum(pick, 0)]
    return dict(
        pick=pick, point=point, identity=correct, endpoint=hits, identified=hits & correct[:, None]
    )


def cases(source, x):
    # All contested cases, missing or ambiguous answers, disagreements and matched successes.
    columns = [
        "scene",
        "actor",
        "start_us",
        "frame_us",
        "next_us",
        "kind",
        "moving",
        "pool",
        "truth",
        "hard",
        "broken",
    ]
    keys = dict(gate=(0, 0), seed7=(1, 0), seed41=(2, 0), indep=(4, 0), primary=(4, 1))
    data = {k: x[k] for k in columns}
    inspect = x["hard"] | x["broken"] | (x["status"] != 4)
    for name, (s, allocation) in keys.items():
        choice = x["choice"][:, s, 1, allocation]
        data[name] = choice
        data[name + "_tie"] = x["tied"][:, s, 1, allocation]
        error = np.linalg.norm(a.forecast(x, choice)[:, 2] - x["future"][:, 2], axis=1)
        data[name + "_error_3s_m"] = np.where(np.isfinite(error), error, None)
        inspect |= (choice < 0) | (choice != x["truth"])
    for j, h in enumerate(a.HORIZONS):
        data[f"known_{h}"] = x["known"][:, j]
    # Include the first supported success of each speed band as a reference.
    for moving in (True, False):
        matches = (x["moving"] == moving) & ~inspect
        supported = matches & x["known"][:, 2]
        inspect[np.flatnonzero(supported if supported.any() else matches)[:1]] = True
    for i in np.flatnonzero(inspect):
        yield dict(
            source=source,
            row=i,
            status=a.STATUS[x["status"][i]],
            **{k: v[i] for k, v in data.items()},
        )


def possible_changes(flags, controls):
    """Which missing outcomes could change the paired count, in either direction?"""
    bounds = dict(endpoint={}, identified={})
    linked, correct = flags["pick"] >= 0, flags["identity"]
    for label, other in controls.items():
        # Identical points have identical predictions at every horizon.
        different = (flags["point"] != other["point"]).any(1)
        other_linked, other_correct = other["pick"] >= 0, other["identity"]
        bounds["endpoint"][label] = (
            other_linked & (different | ~linked),
            linked & (different | ~other_linked),
        )
        bounds["identified"][label] = (other_correct & ~correct, correct & ~other_correct)
    return bounds


def forecast_rows(key, x, panels, actor, flags, controls, oracle_hit):
    bounds = possible_changes(flags, controls)
    linked, correct = flags["pick"] >= 0, flags["identity"]
    for name in ("returned", "hard", "hard_drop_top"):
        mask = panels[name]
        for h, sec in enumerate(a.HORIZONS):
            known = mask & x["known"][:, h]
            missing = mask & ~known
            newly_missing = missing if h == 0 else missing & x["known"][:, h - 1]
            for metric, changes in bounds.items():
                refs = {t: f[metric][:, h] for t, f in controls.items()}
                pairs = paired(known, actor, flags[metric][:, h], refs)
                for label, (minus, plus) in changes.items():
                    net = pairs[f"net_{label}"]
                    pairs[f"low_{label}"] = net - count(missing & minus)
                    pairs[f"high_{label}"] = net + count(missing & plus)
                    # Cross the identity transition with the observed endpoint change.
                    if metric == "endpoint":
                        other = controls[label]["identity"]
                        fixed = known & correct & ~other
                        lost = known & ~correct & other
                        gain = flags[metric][:, h] & ~refs[label]
                        loss = refs[label] & ~flags[metric][:, h]
                        pairs[f"fixed_id_{label}"] = count(fixed)
                        pairs[f"fixed_id_gain_{label}"] = count(fixed & gain)
                        pairs[f"fixed_id_loss_{label}"] = count(fixed & loss)
                        pairs[f"lost_id_{label}"] = count(lost)
                        pairs[f"lost_id_gain_{label}"] = count(lost & gain)
                        pairs[f"lost_id_loss_{label}"] = count(lost & loss)
                yield dict(
                    **key,
                    panel=name,
                    seconds=int(sec),
                    metric=metric,
                    **pairs,
                    missing=count(missing),
                    newly_missing=count(newly_missing),
                    missing_linked=count(missing & linked),
                    correct=count(known & correct),
                    wrong=count(known & linked & ~correct),
                    abstain=count(known & ~linked),
                    oracle=count(known & oracle_hit[:, h]),
                )


def analyse(source, x, tables):
    status, hard, moving = x["status"], x["hard"], x["moving"]
    ret = status == 4
    actor = np.unique(np.column_stack([x["scene"], x["actor"]]), axis=0, return_inverse=True)[1]
    frequency = np.bincount(actor[hard])
    # Deterministic tie-break for equal exposure, never selected by model performance.
    drop = hard & (actor != frequency.argmax()) if frequency.size else hard
    panels = dict(
        returned=ret,
        hard=hard,
        hard_drop_top=drop,
        uncontested=ret & ~hard,
        moving=ret & moving,
        slower=ret & ~moving,
        broken=x["broken"],
    )
    all_rows = np.ones_like(ret)
    groups = np.column_stack([x["scene"], x["frame_us"], x["kind"]])
    group = np.unique(groups, axis=0, return_inverse=True)[1] * (int(x["pool"].max()) + 1)
    row = np.arange(len(status))
    duplicate = (x["point"][:, 0] == x["point"][:, 1]).all(1)
    base = {a.SCORERS[s]: x["choice"][:, s, 1, 0] for s in range(3)}
    controls = {k: outcomes(x, v) for k, v in base.items()}
    summary = dict(
        status={key: count(status == j) for j, key in enumerate(a.STATUS)},
        starts=exposure(x, all_rows, actor),
        absent=exposure(x, status == 1, actor),
        panels={name: exposure(x, mask, actor) for name, mask in panels.items()},
        seed_disagreements=count(base["seed7"] != base["seed41"]),
        hard_seed_disagreements=count(hard & (base["seed7"] != base["seed41"])),
        coincident_boundary=count(duplicate),
        no_later_frame=count(x["next_us"] < 0),
        frame_too_late=count((status == 0) & (x["next_us"] >= 0)),
        empty_pool_at_frame=count((status != 0) & (x["pool"] == 0)),
    )
    oracle = x["truth_xy"][:, None] + x["velocity"][:, None] * np.asarray(a.HORIZONS)[None, :, None]
    oracle_hit = np.linalg.norm(oracle - x["future"], axis=2) <= 2

    for s, scorer in enumerate(a.SCORERS):
        for b, k in enumerate(a.BUDGETS):
            indep, joint = x["choice"][:, s, b].T
            eligible = ret & (x["truth"] < k)
            score = x["utility"][:, s, :k]
            top = score.max(1)
            target = score[row, np.where(eligible, x["truth"], 0)]
            boundary = duplicate & (k == 1)
            tie = np.isfinite(top) & ((score == top[:, None]).sum(1) > 1)
            best = eligible & ~boundary & ~tie & (target == top)
            expected = np.where((top >= 0) & ~tie & ~boundary, score.argmax(1), -1)
            require(np.array_equal(indep, expected), "independent choice")
            require(
                np.array_equal(best & (top >= 0), (indep >= 0) & (indep == x["truth"])), "ranking"
            )
            require(np.array_equal(tie | boundary, x["tied"][:, s, b, 0]), "independent ties")
            controls["indep"] = outcomes(x, indep)
            contested, slots = shared(group, x["slot"][row, np.maximum(indep, 0)], indep >= 0)
            for j, pick in enumerate((indep, joint)):
                mode = ("independent", "joint")[j]
                key = dict(source=source, rule=f"{scorer}.{k}.{mode}")
                tied = x["tied"][:, s, b, j]
                linked = pick >= 0
                rank = np.maximum(pick, 0)
                require(np.all((pick >= -1) & (pick < k)), "invalid rank")
                require(
                    not np.any(linked & (tied | boundary | (score[row, rank] < 0))), "illegal link"
                )
                if j:
                    require(not shared(group, x["slot"][row, rank], linked)[1], "joint collision")
                flags = outcomes(x, pick)
                correct = flags["identity"]
                changed = pick != indep
                absent_pairs = paired(
                    status == 1, actor, ~linked, {t: f["pick"] < 0 for t, f in controls.items()}
                )
                tables["claims"].append(
                    dict(
                        **key,
                        **absent_pairs,
                        starts=len(ret),
                        links=count(linked),
                        ties=count(tied),
                        absent=count(status == 1),
                        absent_links=count(linked & (status == 1)),
                        invisible_links=count(linked & (status == 2)),
                        changed_class_links=count(linked & (status == 3)),
                        shared_slots_before=slots,
                        claimants_before=count(contested),
                        excess_claims_before=count(contested) - slots,
                        shared_changed=count(changed & contested),
                        shared_returned=count(contested & ret),
                        shared_absent=count(contested & (status == 1)),
                        changed=count(changed),
                        changed_outside_shared=count(changed & ~contested),
                        dropped=count(changed & ~linked),
                        added=count(changed & (indep < 0)),
                        lost_correct=count(changed & controls["indep"]["identity"]),
                        gained_correct=count(changed & correct),
                    )
                )
                for name, mask in panels.items():
                    fixed = dict(**key, panel=name)
                    pairs = paired(
                        mask, actor, correct, {t: f["identity"] for t, f in controls.items()}
                    )
                    tables["links"].append(
                        dict(
                            **fixed,
                            **pairs,
                            wrong=count(mask & linked & ~correct),
                            abstain=count(mask & ~linked),
                            ties=count(mask & tied),
                            retrieved=count(mask & eligible),
                            boundary=count(mask & eligible & boundary),
                            true_pass=count(mask & eligible & (target >= 0)),
                            outranked=count(mask & eligible & (target < top)),
                            tied_best=count(mask & eligible & (target == top) & tie),
                            unique_best=count(mask & best),
                            rejected_best=count(mask & best & (top < 0)),
                            shared_before=count(mask & contested),
                            lost_to_wrong=count(
                                mask & controls["indep"]["identity"] & linked & ~correct
                            ),
                            lost_to_abstain=count(mask & controls["indep"]["identity"] & ~linked),
                        )
                    )
                tables["forecasts"].extend(
                    forecast_rows(key, x, panels, actor, flags, controls, oracle_hit)
                )
    return summary


def source_means(tables):
    """One vote per supported source, including small slices. No pooling of distances."""
    for table in ("links", "forecasts", "claims"):
        df = pd.DataFrame(tables[table])
        keys = ["rule", "panel", "metric", "seconds"]
        if table == "links":
            df["metric"], df["seconds"] = "identity", 0
        elif table == "claims":
            df["metric"], df["seconds"], df["panel"] = "unlinked", 0, "absent"
        for labels, group in df.groupby(keys, sort=False):
            rows = group[group.n > 0].set_index("source")
            rates = dict(rate=rows.hit / rows.n, actor_rate=rows.actor_rate)
            for ref in ("gate", "seed7", "seed41", "indep"):
                rates["delta_" + ref] = rows["net_" + ref] / rows.n
            for stat, values in rates.items():
                entry = dict(zip(keys, labels, strict=True))
                entry.update(
                    stat=stat,
                    supported=len(rows),
                    mean=values.mean(),
                    weakest="|".join(values.index[values == values.min()]),
                    minimum=values.min(),
                )
                for source in a.FILES:
                    entry["without_" + source] = (
                        values.drop(source).mean() if source in values else None
                    )
                yield entry


def report(run, previous, out):
    if out.exists() or out.is_symlink():
        raise ValueError("use a fresh output directory")
    records.check_hash(a.LOCK)
    receipt = run / "parity.json"
    require(not receipt.is_symlink() and not previous.is_symlink(), "unexpected symlink")
    current, prior = records.read(receipt), records.read(previous)
    records.check_hash(current["manifest"])
    for record in (current, prior):
        require(record["lock"] == a.LOCK and record["manifest"] == current["manifest"], "origin")
        require(record["device"] == "mps" and record["sources"].keys() == a.FILES.keys(), "scope")

    summary = dict(
        previous_sha256=records.digest(previous), parity_sha256=records.digest(receipt), sources={}
    )
    tables = dict(links=[], claims=[], forecasts=[])
    out.mkdir(mode=0o700)
    with (out / "cases.csv").open("x", newline="") as f:
        writer = None
        for source in a.FILES:
            x = verified_source(
                run / f"{source}.npz", source, current["sources"][source], prior["sources"][source]
            )
            print(source, "parity verified", flush=True)
            summary["sources"][source] = analyse(source, x, tables)
            for case in cases(source, x):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(case))
                    writer.writeheader()
                writer.writerow(case)
            del x
    tables["sources"] = list(source_means(tables))
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    summary["sha256"] = {p.name: records.digest(p) for p in out.glob("*.csv")}
    with (out / "report.json").open("x", encoding="utf-8") as f:
        f.write(records.encode(summary) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "previous", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.previous, args.out)


if __name__ == "__main__":
    main()
