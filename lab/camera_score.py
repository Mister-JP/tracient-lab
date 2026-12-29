"""Private post-seal camera diagnostic. Never imported by the inference path."""

from collections import Counter, defaultdict
import csv
from decimal import Decimal
from itertools import combinations, product
from math import comb, dist, hypot, isfinite
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import camera_stream as cs
from .camera_tracks import EXPIRE, HORIZONS, NEAR_M, PRIMARY, SOURCES, WINDOWS, fit
from .vision_pilot import WEIGHTS, require

GATE_M = 5.0
KEYS = ("clock", "method", "ground_m", "source")
KINDS = ("person", "motor", "bicycle", "motor", "motor", "motor", "unknown", "unknown")
ARMS = ("short", "long", "learned")
HZ = tuple(map(str, HORIZONS))


def _integer(value):
    number = Decimal(value)
    require(number.is_finite() and number == int(number), "nonintegral reference")
    return int(number)


def _read(path, requests):
    """Keep source rows, duplicates and exact 100 ms clocks through +5 s."""
    wanted = {i for r in requests for i in range(2 * r["tick"], 2 * r["tick"] + 51)}
    table = defaultdict(lambda: defaultdict(list))
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        header = [s.strip() for s in next(rows)]
        require(
            len(header) == 17
            and header[:2] == ["time", "object id"]
            and header[6:12]
            == ["score", "class_id", "visibility", "3D box: center x", "y", "z"],
            "reference header",
        )
        for line, fields in enumerate(rows, 2):
            require(len(fields) == 16, "reference width")
            n, d = Decimal(fields[0]).as_integer_ratio()
            t, rem = divmod(n * 10, d)
            require(t >= 0 and rem == 0, "off-grid reference")
            if t not in wanted:
                continue
            actor = _integer(fields[1])
            score, cls = map(_integer, fields[6:8])
            points, x, y, z = map(float, fields[8:12])
            require(
                actor >= 0
                and score in (0, 4)
                and points >= 0
                and all(map(isfinite, (points, x, y, z))),
                "reference values",
            )
            kind = KINDS[cls] if 0 <= cls < len(KINDS) else None
            table[t][actor].append(
                dict(
                    actor=actor,
                    line=line,
                    score=score,
                    cls=cls,
                    kind=kind,
                    points=points,
                    xyz=[x, y, z],
                )
            )
    for frame in table.values():
        for rows in frame.values():
            for row in rows:
                row["invalid"] = next(
                    (
                        key
                        for key, flag in (
                            ("duplicate", len(rows) > 1),
                            ("uncorrected", row["score"] != 4),
                            ("no_points", not row["points"]),
                            ("unsupported", row["kind"] is None),
                        )
                        if flag
                    ),
                    None,
                )
    return table


def _interval(table, row, t, steps):
    """Require a unique, supported, same-class source at every native step."""
    path = []
    for i in range(t, t + steps + (1 if steps >= 0 else -1), 1 if steps >= 0 else -1):
        obs = table.get(i, {}).get(row["actor"])
        if not obs:
            return path, "absent"
        other = obs[0]
        if other["invalid"] or other["cls"] != row["cls"]:
            return path, other["invalid"] or "class_change"
        path.append(other["xyz"][:2])
    return path, None


def _targets(table, row, tick, start):
    # Historical control resets with the tracking window, uses the same 5 Hz grid.
    path, _ = _interval(table, row, 2 * tick, -2 * min(5, tick - start))
    history = [(tick - i, p) for i, p in enumerate(path[::2])][::-1]
    ticks, v = fit(history, *WINDOWS["short"])
    row.update(
        ticks=ticks,
        velocity=v,
        motion="unknown_motion" if not v else "moving" if hypot(*v) >= 1 else "slow",
    )
    path, reason = _interval(table, row, 2 * tick, 50)
    row["future"] = {
        str(h): path[h * 10] if h * 10 < len(path) else None for h in HORIZONS
    }
    row["break_reason"] = reason
    row["valid_steps"] = len(path) - 1
    row["jump_step"] = next(
        (i for i in range(1, len(path)) if dist(path[i - 1], path[i]) > 4), None
    )
    row["control"] = (
        {str(h): [x + h * u for x, u in zip(path[0], v, strict=True)] for h in HORIZONS}
        if v
        else None
    )


def _roster(table, cameras, request, emit):
    tick, start = request["tick"], request["window"] * 5
    frame = table.get(2 * tick, {})
    refs = {}
    counts = Counter(ticks=1, empty_ticks=int(not frame))
    for actor in sorted(frame):
        for row in frame[actor]:
            views = {c.name: c.visibility(row["xyz"]) for c in cameras}
            row["views"] = views
            inside = [key for key, (uv, _) in views.items() if uv is not None]
            lens = any(reason == "lens_inverse" for _, reason in views.values())
            status = row["invalid"] or (
                "eligible" if inside else "indeterminate" if lens else "out_of_view"
            )
            row["status"] = status
            counts["raw"] += 1
            counts[status] += 1
            counts["score_zero"] += row["score"] == 0
            counts["unsupported_class"] += row["kind"] is None
            counts["unknown_class"] += row["kind"] == "unknown"
            counts["lens_failure"] += lens
            if status == "eligible":
                refs[actor] = row
                _targets(table, row, tick, start)
                counts["view_" + "_".join(inside)] += 1
                counts[row["motion"]] += 1
                counts["jump_next_5s"] += row["jump_step"] is not None
            emit(dict(type="reference", window=request["window"], tick=tick, **row))
    return refs, counts


def _match(refs, tracks, typed=False):
    """Observed before held. Within each pass maximize count then minimize metres."""
    links = {}
    for state in ("observed", "held"):
        ids = [k for k, tr in tracks.items() if tr["state"] == state]
        actors = [a for a in refs if a not in links]
        n, m = len(ids), len(actors)
        if not n or not m:
            continue
        cost = np.full((n, m + n), (min(n, m) + 1) * GATE_M)
        for i, k in enumerate(ids):
            tr = tracks[k]
            for j, a in enumerate(actors):
                ref = refs[a]
                d = dist(tr["xy"], ref["xyz"][:2])
                allowed = not typed or (
                    ref["kind"] != "unknown" and tr["kind"] == ref["kind"]
                )
                cost[i, j] = d if allowed and d <= GATE_M else np.inf
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols, strict=True):
            if j < m:
                links[actors[j]] = (ids[i], float(cost[i, j]))
    return links


def _xy(p):
    return len(p) == 2 and all(type(x) in (float, int) and isfinite(x) for x in p)


class _History:
    """One independent track namespace. Match history never changes an origin link."""

    def __init__(self):
        self.active = {}
        self.seen = set()
        self.previous = {}
        self.by_actor = {}
        self.by_track = {}
        self.streak = {}
        self.fresh = {}
        self.pending = {}
        self.measured = defaultdict(list)

    def validate(self, row, primary):
        tick = row["tick"]
        live = {}
        ids = set()
        members = set()
        for tr in row["tracks"]:
            k, state = tr["id"], tr["state"]
            require(
                type(k) is int and k > 0 and k not in ids, "duplicate or invalid ID"
            )
            ids.add(k)
            prior = self.active.get(k)
            if prior is None:
                require(
                    k not in self.seen and tr["born"] == tick and state == "observed",
                    "reused or invalid birth",
                )
            else:
                require(
                    prior["born"] == tr["born"] and prior["kind"] == tr["kind"],
                    "changed track",
                )
            age = tick - tr["last"]
            require(
                tr["age_ticks"] == age
                and 0 <= age <= EXPIRE
                and state
                == ("lost" if age == EXPIRE else "held" if age else "observed")
                and (not age or prior["last"] == tr["last"]),
                "invalid age",
            )
            require(bool(tr["members"]) == (not age), "invalid evidence")
            for item in tr["members"]:
                require(item not in members, "duplicate claim")
                members.add(item)
            require(
                tr["kind"] in ("person", "bicycle", "motor")
                and (tr["xy"] is None if state == "lost" else _xy(tr["xy"])),
                "track position",
            )
            if state != "lost":
                live[k] = tr
            if not age:
                self.measured[k].append(tick)
            for arm in ARMS:
                pred = tr["forecasts"][arm]
                points = pred["endpoints"]
                support = pred["ticks"]
                if arm == "learned":
                    expected = (
                        [i for i in self.measured[k] if tick - 15 <= i <= tick - 5]
                        if primary
                        else []
                    )
                    eligible = (
                        primary
                        and not age
                        and support == list(range(tick - 15, tick - 4))
                    )
                else:
                    span, minimum = WINDOWS[arm]
                    expected = [i for i in self.measured[k] if i >= tr["last"] - span]
                    eligible = state != "lost" and len(support) >= minimum
                require(support == expected, "history clock")
                require(
                    (points is not None) == eligible == (pred["reason"] is None),
                    "forecast eligibility",
                )
                if points is not None:
                    require(
                        set(points) == set(HZ) and all(_xy(p) for p in points.values()),
                        "invalid endpoints",
                    )
        require(self.active.keys() <= ids, "missing live ID")
        require(
            row["inferred"]
            == sum(
                t["forecasts"]["learned"]["endpoints"] is not None
                for t in live.values()
            ),
            "learned count",
        )
        self.active = live
        self.seen.update(ids)
        return live

    def contact(self, links, tracks):
        current = {a: k for a, (k, d) in links.items()}
        streak = {}
        fresh = {}
        flags = {}
        for a, k in current.items():
            same = self.previous.get(a) == k
            streak[a] = 1 + (self.streak[a] if same else 0)
            fresh[a] = (
                (1 + (self.fresh[a] if same else 0))
                if tracks[k]["state"] == "observed"
                else 0
            )
            flags[a] = dict(
                track_switch=a in self.by_actor and self.by_actor[a] != k,
                actor_switch=k in self.by_track and self.by_track[k] != a,
                after_gap=a in self.by_actor and a not in self.previous,
                streak=streak[a],
                fresh=fresh[a],
            )
            self.by_actor[a] = k
            self.by_track[k] = a
        self.previous = current
        self.streak = streak
        self.fresh = fresh
        return flags


def _localization(c, refs, tracks, links, typed, flags, row):
    c["ticks"] += 1
    c["roster"] += len(refs)
    c["lost"] += len(row["tracks"]) - len(tracks)
    c["born"] += sum(t["born"] == row["tick"] for t in tracks.values())
    claimed = {k for k, d in links.values()}
    for k, tr in tracks.items():
        state = tr["state"]
        c[state] += 1
        c["unmatched_" + state] += k not in claimed
    for a, ref in refs.items():
        kind = ref["kind"]
        c[kind] += 1
        c["typed_" + kind] += a in typed
        c["typed_2m_" + kind] += a in typed and typed[a][1] <= 2
        if a not in links:
            c["miss"] += 1
            continue
        k, d = links[a]
        state = tracks[k]["state"]
        c["matched_" + state] += 1
        c["class_disagree"] += kind != "unknown" and tracks[k]["kind"] != kind
        for m in (1, 2, 5):
            c[f"within_{m}m"] += d <= m
            c[f"{state}_{m}m"] += d <= m
        for name in ("track_switch", "actor_switch", "after_gap"):
            c[name] += flags[a][name]
        c["continuous_1s"] += flags[a]["streak"] >= 6
        c["observed_1s"] += flags[a]["fresh"] >= 6


def _forecast(c, refs, links, tracks, flags, arms):
    for a, ref in refs.items():
        tr = tracks[links[a][0]] if a in links else None
        forecasts = {
            arm: tr["forecasts"][arm]["endpoints"] if tr else None for arm in arms
        }
        forecasts["reference"] = ref["control"]
        common = all(forecasts.values())
        for h, future in ref["future"].items():
            if future is None:
                c[h + ".unknown"] += 1
                continue
            c[h + ".known"] += 1
            c[h + ".common"] += common
            c[h + ".jump"] += ref["jump_step"] is not None and ref[
                "jump_step"
            ] <= 10 * int(h)
            c[h + "." + ref["motion"]] += 1
            for arm, end in forecasts.items():
                prefix = f"{h}.{arm}."
                if end is None:
                    c[prefix + "absent"] += 1
                    continue
                hit = dist(end[h], future) <= NEAR_M
                c[prefix + "issued"] += 1
                c[prefix + "hit"] += hit
                c[prefix + "common_hit"] += hit and common
                c[prefix + ref["motion"] + "_hit"] += hit
                if arm != "reference":
                    c[prefix + "held"] += tr["state"] == "held"
                    c[prefix + "held_hit"] += tr["state"] == "held" and hit
                    first = tr["forecasts"][arm]["ticks"][0]
                    clean = flags[a]["streak"] > tr["last"] + tr["age_ticks"] - first
                    c[prefix + "continuous_history"] += clean
                    c[prefix + "continuous_hit"] += hit and clean


def _pair_base(refs):
    known = [r["future"]["3"] for r in refs.values() if r["future"]["3"] is not None]
    return Counter(
        roster=comb(len(refs), 2),
        known=comb(len(known), 2),
        near=sum(dist(x, y) <= NEAR_M for x, y in combinations(known, 2)),
    )


def _pairs(c, base, refs, links, tracks, row, arms):
    c.update(base)
    actors = {k: a for a, (k, d) in links.items()}
    for (k, j), pair in zip(combinations(tracks, 2), row["pairs"], strict=True):
        require(
            pair["ids"] == [k, j]
            and pair["action"] is None
            and pair["decision"] == "abstain",
            "invalid pair",
        )
        c["estimated"] += 1
        c["held"] += bool(tracks[k]["age_ticks"] or tracks[j]["age_ticks"])
        distances = pair["distance_3s_m"]
        require(set(distances) == set(ARMS), "pair arms")
        for arm in ARMS:
            x, y = (tracks[i]["forecasts"][arm]["endpoints"] for i in (k, j))
            expected = dist(x["3"], y["3"]) if x and y else None
            require(distances[arm] == expected, "pair distance mismatch")
        short = distances["short"]
        require(
            pair["proximity"] is (None if short is None else short <= NEAR_M),
            "pair flag",
        )
        if k not in actors or j not in actors:
            c["unmatched"] += 1
            for arm in arms:
                c[arm + ".unmatched_near"] += (
                    distances[arm] is not None and distances[arm] <= NEAR_M
                )
            continue
        x, y = (refs[actors[i]]["future"]["3"] for i in (k, j))
        if x is None or y is None:
            c["unknown_matched"] += 1
            for arm in arms:
                c[arm + ".unknown_near"] += (
                    distances[arm] is not None and distances[arm] <= NEAR_M
                )
            continue
        actual = dist(x, y)
        truth = actual <= NEAR_M
        common = all(distances[a] is not None for a in arms)
        c["matched_known"] += 1
        c["common"] += common
        for arm in arms:
            d = distances[arm]
            if d is None:
                continue
            outcome = (
                ("tp" if truth else "fp") if d <= NEAR_M else ("fn" if truth else "tn")
            )
            c[arm + ".issued"] += 1
            c[arm + "." + outcome] += 1
            c[arm + ".absolute_error_sum_m"] += abs(actual - d)
            if common:
                c[arm + ".common_" + outcome] += 1
                c[arm + ".common_absolute_error_sum_m"] += abs(actual - d)


def _follow(history, c, tick, end_tick, refs, links, tracks, arms):
    """Audit downstream persistence separately. Never reassign a forecast."""
    for h, origins in history.pending.pop(tick, []):
        for a, k, hits in origins:
            continuous = history.previous.get(a) == k and history.streak[a] > 5 * int(h)
            c[h + ".follow_continuous"] += continuous
            for arm in hits:
                c[f"{h}.{arm}.follow_hit"] += continuous
    for h in HZ:
        deadline = tick + 5 * int(h)
        if deadline > end_tick:
            continue
        origins = []
        for a, ref in refs.items():
            future = ref["future"][h]
            if future is None:
                continue
            c[h + ".follow_known"] += 1
            if a in links:
                k = links[a][0]
                hits = [
                    arm
                    for arm in arms
                    if (end := tracks[k]["forecasts"][arm]["endpoints"])
                    and dist(end[h], future) <= NEAR_M
                ]
                origins.append((a, k, hits))
        history.pending.setdefault(deadline, []).append((h, origins))


def _rate(n, d):
    return n / d if d else None


def _summary(key, groups):
    window, *variant = key
    local, f, p = groups
    arms = ARMS if tuple(variant) == PRIMARY else tuple(WINDOWS)
    for name in (
        "observed",
        "held",
        "miss",
        "matched_observed",
        "matched_held",
        "unmatched_observed",
        "unmatched_held",
        "within_1m",
        "within_2m",
        "within_5m",
        "actor_switch",
        "track_switch",
        "after_gap",
        "continuous_1s",
        "observed_1s",
    ):
        local.setdefault(name, 0)
    local["missed_measurement"] = local["miss"] + local["matched_held"]
    require(
        local["roster"]
        == local["miss"] + local["matched_observed"] + local["matched_held"],
        "origin accounting",
    )
    local["within_2m_rate"] = _rate(local["within_2m"], local["roster"])
    p["unknown"] = p["roster"] - p["known"]
    for arm in arms:
        for name in (
            "issued",
            "tp",
            "fp",
            "fn",
            "tn",
            "common_tp",
            "common_fp",
            "common_fn",
            "common_tn",
        ):
            p.setdefault(arm + "." + name, 0)
        p[arm + ".no_answer"] = p["known"] - p[arm + ".issued"]
        p[arm + ".near_no_answer"] = p["near"] - p[arm + ".tp"] - p[arm + ".fn"]
        p[arm + ".mae_m"] = _rate(p[arm + ".absolute_error_sum_m"], p[arm + ".issued"])
        p[arm + ".common_mae_m"] = _rate(
            p[arm + ".common_absolute_error_sum_m"], p["common"]
        )
    horizons = {}
    for h in HZ:
        item = {
            s: f[h + "." + s]
            for s in (
                "known",
                "unknown",
                "common",
                "jump",
                "moving",
                "slow",
                "unknown_motion",
                "follow_known",
                "follow_continuous",
            )
        }
        require(item["known"] + item["unknown"] == local["roster"], "future accounting")
        for arm in (*arms, "reference"):
            pre = f"{h}.{arm}."
            counts = {k[len(pre) :]: v for k, v in f.items() if k.startswith(pre)}
            for s in ("issued", "hit", "absent", "common_hit"):
                counts.setdefault(s, 0)
            require(
                counts["issued"] + counts["absent"] == item["known"],
                "forecast accounting",
            )
            counts.update(
                conditional=_rate(counts["hit"], counts["issued"]),
                unconditional=_rate(counts["hit"], item["known"]),
                same_support=_rate(counts["common_hit"], item["common"]),
            )
            item[arm] = counts
        horizons[h] = item
    return dict(
        window=window,
        **dict(zip(KEYS, variant, strict=True)),
        localization=dict(local),
        horizons=horizons,
        pairs=dict(p),
    )


def score(estimates, cameras, csv_path, *, emit):
    """One detector's full ordered stream, after the caller verifies the seal.

    Emit private reference and origin rows for review. A partial stream raises
    and cannot yield a summary. Sparse count fields default to zero.
    """
    require([c.name for c in cameras] == ["6", "7"], "camera order")
    requests = list(cs.schedule())
    end_ticks = {r["window"]: r["tick"] for r in requests}
    table = _read(csv_path, requests)
    rows = iter(estimates)
    totals = defaultdict(lambda: (Counter(), Counter(), Counter()))
    roster = defaultdict(Counter)
    model = window = previous = None
    banks = {}
    for req in requests:
        start, tick = req["window"], req["tick"]
        if window != start:
            require(all(not b.pending for b in banks.values()), "incomplete window")
            banks = {}
            window = start
        if tick != previous:
            refs, counts = _roster(table, cameras, req, emit)
            base = _pair_base(refs)
            for k in (start, "pooled"):
                roster[k].update(counts)
            previous = tick
        variants = set(product(("bottom", "center"), cs.GROUND, SOURCES))
        for _ in range(len(variants)):
            row = next(rows, None)
            require(
                row
                and all(
                    type(row[k]) is type(v) and row[k] == v for k, v in req.items()
                ),
                "missing or mistimed output",
            )
            require(
                row["model"] in WEIGHTS and model in (None, row["model"]),
                "mixed detector",
            )
            model = row["model"]
            key = tuple(row[k] for k in KEYS)
            require(key[1:] in variants, "duplicate or unexpected variant")
            variants.remove(key[1:])
            primary = key == PRIMARY
            arms = ARMS if primary else tuple(WINDOWS)
            bank = banks.setdefault(key, _History())
            tracks = bank.validate(row, primary)
            links = _match(refs, tracks)
            typed = _match(refs, tracks, True)
            flags = bank.contact(links, tracks)
            local, f, p = totals[(start, *key)]
            _localization(local, refs, tracks, links, typed, flags, row)
            _forecast(f, refs, links, tracks, flags, arms)
            _follow(bank, f, tick, end_ticks[start], refs, links, tracks, arms)
            _pairs(p, base, refs, links, tracks, row, arms)
            emit(
                dict(
                    type="origin",
                    **req,
                    model=model,
                    **dict(zip(KEYS[1:], key[1:], strict=True)),
                    links=[
                        dict(actor=a, id=k, error_m=d, **flags[a])
                        for a, (k, d) in links.items()
                    ],
                    typed=[[a, k, d] for a, (k, d) in typed.items()],
                )
            )
    end = object()
    require(
        next(rows, end) is end and all(not b.pending for b in banks.values()),
        "trailing or incomplete output",
    )
    for (_, *key), groups in list(totals.items()):
        for pooled, counts in zip(totals[("pooled", *key)], groups, strict=True):
            pooled.update(counts)
    return dict(
        model=model,
        roster={str(k): dict(v) for k, v in roster.items()},
        results=[_summary(key, counts) for key, counts in totals.items()],
    )
