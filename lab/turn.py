"""Fixed kinematic alternatives on an existing replay. See docs/turn.md."""

from collections import defaultdict

import numpy as np

HORIZONS = (1, 2, 3, 5)
RULES = ("incoming", "gap", "turn", "brake", "combined", "robust")
PRIMARY = "combined"
_STEPS = np.asarray(HORIZONS)[None, :, None]


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _angle(a, b):
    return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))


def _integrate(v, speed, dt, yaw, braking):
    """Midpoint heading, exact travel per 100 ms even for a partial final stop."""
    s0 = np.maximum(0, speed - braking * dt / 2)
    unit = v / np.maximum(speed[:, None], 1e-12)
    normal = unit[:, ::-1] * [-1, 1]
    offset = np.zeros_like(v)
    result = []
    for j in range(50):
        t = j / 10
        # Hold yaw 1.5 s then fade linearly to zero over 1 s.
        middle = t + 0.05
        clock = middle - 0.5 * max(0, middle - 1.5) ** 2 if j < 25 else 2.0
        angle = np.clip(yaw * (dt / 2 + clock), -np.pi / 2, np.pi / 2)
        direction = unit * np.cos(angle[:, None]) + normal * np.sin(angle[:, None])
        before = np.maximum(0, s0 - braking * t)
        duration = np.minimum(0.1, before / np.maximum(braking, 1e-12))
        distance = duration * (before - 0.5 * braking * duration)
        offset += distance[:, None] * direction
        if j + 1 in (10, 20, 30, 50):
            result.append(offset.copy())
    return np.stack(result, axis=1)


def model(history, point, dt):
    """Vector arithmetic only. Call predict for validated inputs and both controls."""
    h = history
    v = (point - h[:, -1]) / dt[:, None]
    speed = _norm(v)
    gap = point[:, None] + _STEPS * v[:, None]
    held = speed < 0.35
    jump = (_norm(np.diff(h, axis=1)) > 4).any(1)
    first, last = h[:, 5] - h[:, 0], h[:, 10] - h[:, 5]
    s1, s2 = _norm(first), _norm(last)
    span = (1 + dt) / 2
    a, b = _angle(first, last), _angle(last, v) / span
    ready = (s1 >= 1) & (s2 >= 1) & ~jump & ~held & (abs(a) <= 1) & (abs(b) <= 1)
    turning = (
        ready
        & (speed >= 1)
        & (abs(b) >= 0.04)
        & (a * b > 0)
        & (abs(a) >= 0.25 * abs(b))
        & (abs(a - b) <= np.maximum(0.12, 0.75 * abs(b)))
    )
    limit = np.minimum(0.65, 4 / np.maximum(speed, 1))
    yaw = np.where(turning, np.clip(0.25 * a + 0.75 * b, -limit, limit), 0)
    dec1, dec2 = s1 - s2, (s2 - speed) / span
    slowing = (
        ready
        & (dec2 >= 0.5)
        & (dec1 >= 0.2 * dec2)
        & (abs(dec1 - dec2) <= np.maximum(0.8, 0.75 * dec2))
    )
    braking = np.where(slowing, np.minimum(4, 0.25 * dec1 + 0.75 * dec2), 0)

    # Average contact-to-past secants. Bound influence around their weighted centre
    # in Euclidean distance so rotating or reflecting the map cannot change weights.
    age = np.arange(6) * 0.2
    secants = (point[:, None] - h[:, -1:4:-1]) / (dt[:, None] + age)[..., None]
    weight = 2 ** (-age / 0.4)
    center = np.average(secants, axis=1, weights=weight)
    w = weight / np.maximum(1, _norm(secants - center[:, None]))
    robust_v = (secants * w[..., None]).sum(1) / w.sum(1)[:, None]
    robust_v = np.where((jump | held)[:, None], v, robust_v)

    base = np.where(held[:, None, None], point[:, None], gap)
    robust = np.where(
        (held | jump)[:, None, None], base, point[:, None] + _STEPS * robust_v[:, None]
    )

    def arc(rate, dec):
        active = (rate != 0) | (dec != 0)
        result = base.copy()
        if active.any():
            result[active] = point[active, None] + _integrate(
                v[active], speed[active], dt[active], rate[active], dec[active]
            )
        return result

    zero = np.zeros_like(speed)
    return dict(
        point=point,
        dt=dt,
        gap_v=v,
        jump=jump,
        held=held,
        yaw=yaw,
        braking=braking,
        gap=gap,
        robust=robust,
        turn=arc(yaw, zero),
        brake=arc(zero, braking),
        combined=arc(yaw, braking),
    )


def _fields(data, n, fields):
    for field, kind, tail in fields:
        value = data[field]
        if value.shape != (n, *tail) or value.dtype.kind != kind:
            raise ValueError("invalid field " + field)
        if kind == "f" and value.dtype != np.float64:
            raise ValueError("expected double precision " + field)


def inputs(x, decisions):
    """Check group consistency, anonymous rank and time. Return model inputs."""
    n = len(x["history"])
    _fields(
        x,
        n,
        [
            ("history", "f", (11, 2)),
            ("point", "f", (4, 2)),
            ("velocity", "f", (2,)),
            ("slot", "i", (4,)),
            ("moving", "b", ()),
            *(
                (key, "i", ())
                for key in ("scene", "kind", "pool", "frame_us", "start_us")
            ),
        ],
    )
    _fields(decisions, n, [("choice_mixture_joint", "i", ())])
    choice = decisions["choice_mixture_joint"]
    taken = choice >= 0
    slot, pool, frame = x["slot"], x["pool"], x["frame_us"]
    valid = slot >= 0
    delay = frame - x["start_us"]
    ordered = np.sort(slot, axis=1)
    if (
        not n
        or (x["start_us"] < 0).any()
        or (frame < -1).any()
        or (pool < 0).any()
        or ((frame == -1) & (pool != 0)).any()
        or ((frame >= 0) & ((delay < 800000) | (delay > 1150000))).any()
        or not np.array_equal(valid, pool[:, None] > np.arange(4))
        or ((slot < -1) | (slot >= pool[:, None])).any()
        or ((ordered[:, :-1] >= 0) & (ordered[:, :-1] == ordered[:, 1:])).any()
        or not np.isfinite(x["history"]).all()
        or not np.isfinite(x["velocity"]).all()
        or not np.isfinite(x["point"][valid]).all()
        or not np.isnan(x["point"][~valid]).all()
        or ((choice < -1) | (choice >= 4) | (choice >= pool)).any()
    ):
        raise ValueError("invalid roster, clocks, rank or observations")
    rows = np.arange(n)
    claims = np.column_stack([x["scene"], frame, x["kind"], slot[rows, choice]])[taken]
    if len(np.unique(claims, axis=0)) != len(claims):
        raise ValueError("duplicate joint assignment")
    point = x["point"][rows, choice].copy()
    point[~taken] = np.nan
    return x["history"], point, np.where(frame < 0, 1.0, delay / 1_000_000)


def predict(x, decisions):
    history, point, dt = inputs(x, decisions)
    with np.errstate(over="raise", invalid="raise"):
        out = model(history, point, dt)
        out["incoming"] = point[:, None] + _STEPS * x["velocity"][:, None]
    return out


def check_controls(pred, prior_predictions):
    for name in ("gap", "incoming"):
        old = prior_predictions["mixture_joint__" + name]
        if not np.array_equal(pred[name], old, equal_nan=True):
            raise ValueError("changed control " + name)


def _count(mask):
    return int(np.count_nonzero(mask))


def _rate(k, n):
    return float(k / n) if n else None


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _check_join(x, decisions, y, pred):
    # Compare every value with an independent invocation on X alone. The caller
    # also verifies archive integrity before the outcome join.
    expected = predict(x, decisions)
    if expected.keys() != pred.keys() or any(
        pred[k].dtype != v.dtype or not np.array_equal(pred[k], v, equal_nan=True)
        for k, v in expected.items()
    ):
        raise ValueError("prediction mismatch")
    n = len(pred["point"])
    _fields(
        y,
        n,
        [
            ("actor", "i", ()),
            ("status", "i", ()),
            ("truth", "i", ()),
            ("truth_slot", "i", ()),
            ("truth_xy", "f", (2,)),
            ("hard", "b", ()),
            ("broken", "b", ()),
            ("known", "b", (4,)),
            ("future", "f", (4, 2)),
        ],
    )
    ret, known, truth = y["status"] == 4, y["known"], y["truth"]
    if (
        not np.isin(y["status"], range(5)).all()
        or not np.array_equal(y["status"] == 0, x["frame_us"] == -1)
        or not np.array_equal(truth >= 0, ret)
        or (truth >= x["pool"]).any()
        or (ret & ((y["truth_slot"] < 0) | (y["truth_slot"] >= x["pool"]))).any()
        or not np.isfinite(y["truth_xy"][ret]).all()
        or not np.isnan(y["truth_xy"][~ret]).all()
        or ((y["hard"] | y["broken"] | known.any(1)) & ~ret).any()
        or (known[:, 1:] & ~known[:, :-1]).any()
        or not np.isfinite(y["future"][known]).all()
        or not np.isnan(y["future"][~known]).all()
    ):
        raise ValueError("inconsistent reference")
    rows = np.flatnonzero(ret & (truth < 4))
    if not np.array_equal(
        y["truth_slot"][rows], x["slot"][rows, truth[rows]]
    ) or not np.array_equal(y["truth_xy"][rows], x["point"][rows, truth[rows]]):
        raise ValueError("reference contact mismatch")
    ids = np.column_stack([x["scene"], y["actor"], x["start_us"]])
    if len(np.unique(ids, axis=0)) != n:
        raise ValueError("duplicate actor at start")


def _panels(x, y, pred, ret):
    hard, jump = y["hard"], pred["jump"]
    clean = ret & ~y["broken"] & ~jump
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
        active_turn=pred["yaw"] != 0,
        active_brake=pred["braking"] != 0,
        held=pred["held"],
    )


def _pair_rows(x, decisions):
    """Independently verify complete simultaneous pair order before scoring."""
    pairs = decisions["pairs"]
    if pairs.shape != (len(pairs), 2) or pairs.dtype.kind != "i":
        raise ValueError("invalid pair shape")
    groups = defaultdict(list)
    for i, key in enumerate(zip(x["scene"], x["start_us"], x["frame_us"], strict=True)):
        if key[2] >= 0:
            groups[key].append(i)
    k = 0
    pos = x["history"][:, -1]
    for rows in groups.values():
        if len(rows) > 1:
            idx = np.asarray(rows)
            left, right = np.triu_indices(len(rows), 1)
            a, b = idx[left], idx[right]
            near = _norm(pos[a] - pos[b]) <= 25
            block = np.column_stack([a[near], b[near]])
            if not np.array_equal(block, pairs[k : k + len(block)]):
                raise ValueError("changed pair roster")
            k += len(block)
    if k != len(pairs):
        raise ValueError("extra pairs")
    return pairs.T


def _pairs(source, x, decisions, y, pred, cases):
    i, j = _pair_rows(x, decisions)
    known = y["known"][i, 2] & y["known"][j, 2]
    ref = y["future"][:, 2]
    distance = _norm(ref[i] - ref[j])
    positive = known & (distance <= 4)
    right = cases["correct"][i] & cases["correct"][j]
    cases.update(
        pair_known=known,
        pair_positive=positive,
        pair_reference=distance,
        pair_correct=right,
        pairs=decisions["pairs"],
    )
    for rule in RULES:
        xy = pred[rule][:, 2]
        cases["pair_distance_" + rule] = _norm(xy[i] - xy[j])
    base = cases["pair_distance_gap"] <= 4
    base_success = base & positive & right
    base_false = base & known & ~positive
    for rule in RULES:
        dist = cases["pair_distance_" + rule]
        answered, near = np.isfinite(dist), dist <= 4
        success, false = near & positive & right, near & known & ~positive
        yield dict(
            source=source,
            rule=rule,
            pairs=len(i),
            known=_count(known),
            unknown=_count(~known),
            positives=_count(positive),
            negatives=_count(known & ~positive),
            answered=_count(known & answered),
            unavailable=_count(known & ~answered),
            unavailable_positive=_count(positive & ~answered),
            both_correct=_count(known & right),
            true_near=_count(success),
            missed=_count(positive & ~success),
            wrong_id_near_positive=_count(positive & near & ~right),
            false_near=_count(false),
            unknown_near=_count(~known & near),
            gained=_count(success & ~base_success),
            lost=_count(~success & base_success),
            both=_count(success & base_success),
            neither=_count(positive & ~success & ~base_success),
            false_gained=_count(false & ~base_false),
            false_lost=_count(~false & base_false),
            false_both=_count(false & base_false),
            false_neither=_count(known & ~positive & ~false & ~base_false),
        )


def score(source, x, decisions, y, pred):
    """Post-seal join for one source. Returns rectangular tables and case arrays."""
    _check_join(x, decisions, y, pred)
    choice = decisions["choice_mixture_joint"]
    ret, emitted = y["status"] == 4, choice >= 0
    correct = ret & (choice == y["truth"])
    masks = _panels(x, y, pred, ret)
    speed = _norm(pred["gap_v"])
    valid = speed > 0.05
    unit = np.full_like(pred["gap_v"], np.nan)
    unit[valid] = pred["gap_v"][valid] / speed[valid, None]
    left = unit[:, ::-1] * [-1, 1]
    cases = dict(
        returned=ret,
        emitted=emitted,
        correct=correct,
        known=y["known"],
        jump=pred["jump"],
        axis_valid=valid,
        scene=x["scene"],
        start_us=x["start_us"],
        frame_us=x["frame_us"],
        actor=y["actor"],
        moving=x["moving"],
        hard=y["hard"],
        broken=y["broken"],
        choice=choice,
        truth=y["truth"],
    )
    for rule in RULES:
        points = pred[rule]
        if (
            not np.isfinite(points[emitted]).all()
            or not np.isnan(points[~emitted]).all()
        ):
            raise ValueError("invalid output mask")
        delta = points - y["future"]
        errors = cases["error_" + rule] = _norm(delta)
        cases["hit_" + rule] = (errors <= 2) & correct[:, None] & y["known"]
        for name, axis in (("along", unit), ("across", left)):
            cases[name + "_" + rule] = (delta * axis[:, None]).sum(-1)

    forecasts = []
    for name, mask in masks.items():
        starts, returns = _count(mask), _count(mask & ret)
        for k, seconds in enumerate(HORIZONS):
            idx = np.flatnonzero(mask & y["known"][:, k])
            n = len(idx)
            answered, right = _count(emitted[idx]), _count(correct[idx])
            axes = idx[valid[idx] & correct[idx]]
            _, group, sizes = np.unique(
                np.column_stack([x["scene"][idx], y["actor"][idx]]),
                axis=0,
                return_inverse=True,
                return_counts=True,
            )
            base = cases["hit_gap"][idx, k]
            base_actor = np.bincount(group, weights=base) / sizes
            for rule in RULES:
                hit = cases["hit_" + rule][idx, k]
                total = _count(hit)
                by_actor = np.bincount(group, weights=hit) / sizes
                gained, lost = _count(hit & ~base), _count(base & ~hit)
                along = cases["along_" + rule][axes, k]
                across = cases["across_" + rule][axes, k]
                forecasts.append(
                    dict(
                        source=source,
                        slice=name,
                        rule=rule,
                        seconds=seconds,
                        starts=starts,
                        returns=returns,
                        known=n,
                        unknown=returns - n,
                        emitted=answered,
                        correct=right,
                        wrong=answered - right,
                        unavailable=n - answered,
                        near=_count(cases["error_" + rule][idx, k] <= 2),
                        hit=total,
                        rate=_rate(total, n),
                        conditional_rate=_rate(total, right),
                        answered_rate=_rate(total, answered),
                        actors=len(sizes),
                        actor_rate=_mean(by_actor),
                        gained=gained,
                        lost=lost,
                        both=_count(hit & base),
                        neither=_count(~hit & ~base),
                        net=gained - lost,
                        delta=_rate(gained - lost, n),
                        actor_delta=_mean(by_actor - base_actor),
                        axis_n=len(axes),
                        axis_excluded=right - len(axes),
                        along_mae=_mean(abs(along)),
                        across_mae=_mean(abs(across)),
                        along_bias=_mean(along),
                        across_bias=_mean(across),
                    )
                )
    return dict(
        forecast=forecasts, pairs=list(_pairs(source, x, decisions, y, pred, cases))
    ), cases


def aggregate(rows):
    """Pool counts and scene-local actors across sources. Drop empty source rates."""
    groups = defaultdict(dict)
    sources = set()
    for r in rows:
        key = r["slice"], r["rule"], r["seconds"]
        source = r["source"]
        if source in groups[key]:
            raise ValueError("duplicate summary")
        sources.add(source)
        groups[key][source] = r
    if not sources or any(set(g) != sources for g in groups.values()):
        raise ValueError("incomplete sources")
    output = []
    for (panel, rule, seconds), group in groups.items():
        counts = {
            k: sum(r[k] for r in group.values())
            for k in (
                "starts",
                "returns",
                "known",
                "unknown",
                "correct",
                "emitted",
                "unavailable",
                "wrong",
                "hit",
                "actors",
                "gained",
                "lost",
                "net",
                "both",
                "neither",
            )
        }
        usable = [r for r in group.values() if r["known"]]
        rates, diffs = ([r[key] for r in usable] for key in ("rate", "delta"))
        deleted = [
            _mean(diffs[:i] + diffs[i + 1 :])
            for i in range(len(diffs))
            if len(diffs) > 1
        ]
        actor = {
            key: _rate(sum(r[key] * r["actors"] for r in usable), counts["actors"])
            for key in ("actor_rate", "actor_delta")
        }
        output.append(
            dict(
                slice=panel,
                rule=rule,
                seconds=seconds,
                supported=len(usable),
                sources=len(group),
                **counts,
                **actor,
                pooled_rate=_rate(counts["hit"], counts["known"]),
                pooled_delta=_rate(counts["net"], counts["known"]),
                equal_rate=_mean(rates),
                equal_delta=_mean(diffs),
                worst_rate=min(rates, default=None),
                worst_delta=min(diffs, default=None),
                loo_min_delta=min(deleted, default=None),
                loo_max_delta=max(deleted, default=None),
            )
        )
    return output
