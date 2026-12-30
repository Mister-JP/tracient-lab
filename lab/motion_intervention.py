"""Causal change of pace and a separate, privileged matched-history diagnostic."""

from collections.abc import Mapping
from functools import lru_cache
from math import hypot, isfinite
from numbers import Real
from statistics import median

from .camera_tracks import EXPIRE, _Track
from .stable_motion import StableMotion, _HORIZONS, _project


def response(history, row, base):
    """Estimate speed at issue on coherent straight ramps. Keep that speed fixed."""
    scene = base["scene"]
    if scene is None:
        return None
    keep = {key: list(point) for key, point in scene.items()}
    if (
        row["kind"] != "motor"
        or row["state"] != "observed"
        or len(history) < 6
        or base["lead"] is not None
        or base["braking"] != base["stable"]
        or row["residual_m"] is None
        or not 0 <= row["residual_m"] <= 1.25
    ):
        return keep

    points = history[-6:]
    now, x, y, views = points[-1]
    if (
        not views
        or now != row["last"]
        or any(t != now - 5 + i or v != views for i, (t, _, _, v) in enumerate(points))
    ):
        return keep
    dx, dy = x - points[0][1], y - points[0][2]
    length = hypot(dx, dy)
    if length < 0.7:
        return keep
    dx, dy = dx / length, dy / length
    # Five disjoint time intervals. A camera jump or a bend should not
    # supply evidence for a change in longitudinal speed.
    speeds = []
    for (_, a, b, _), (_, c, d, _) in zip(points, points[1:]):
        u, v = (c - a) * 5, (d - b) * 5
        along = u * dx + v * dy
        if along < -0.15 or abs(u * dy - v * dx) > 0.35 + 0.08 * along:
            return keep
        speeds.append(along)

    # Average across 0.4 s to damp frame jitter. Estimate acceleration
    # from the median secant of these four speeds. Require both the
    # even and odd tick subsequences to show a consistent change. A
    # single displaced observation can corrupt only one subsequence.
    smooth = [(u + v) / 2 for u, v in zip(speeds, speeds[1:])]
    accel = median(
        (smooth[j] - smooth[i]) * 5 / (j - i) for j in range(1, 4) for i in range(j)
    )
    if not 1.25 <= abs(accel) <= 4.0:
        return keep
    if any((smooth[i + 2] - smooth[i]) / accel < 0.16 for i in (0, 1)):
        return keep
    estimates = [s + accel * (4 - i) / 5 for i, s in enumerate(smooth)]
    speed = median(estimates)
    if max(abs(s - speed) for s in estimates) > 0.45:
        return keep
    if any(abs(s + accel * (4.5 - i) / 5 - speed) > 0.85 for i, s in enumerate(speeds)):
        return keep
    speed = speed if speed > 0.45 else 0.0
    return _project((x, y), (dx, dy), [speed * h for h in _HORIZONS])


def _check(valid, reason):
    if not valid:
        raise ValueError(reason)


def _finite(v):
    if type(v) in (int, float):
        return isfinite(v)
    return isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)


def _xy(point):
    if type(point) not in (tuple, list):
        _check(not isinstance(point, (Mapping, str, bytes, bytearray)), "invalid XY")
    _check(
        len(point) == 2 and _finite(point[0]) and _finite(point[1]),
        "expected finite XY",
    )
    return float(point[0]), float(point[1])


def _prepare(tape, ident, reference):
    _check(type(ident) is int and ident > 0, "invalid focal id")
    _check(isinstance(tape, (list, tuple)) and 1 <= len(tape) <= 60, "invalid window")
    _check(
        isinstance(reference, Mapping) and all(type(t) is int for t in reference),
        "invalid reference clock",
    )
    focal, measured, prefix = [], {}, []
    start = tape[0][0]
    cut = len(tape) - 3
    for i, (tick, rows) in enumerate(tape):
        _check(type(tick) is int and tick >= 0 and tick == start + i, "invalid clock")
        _check(isinstance(rows, (list, tuple)), "expected raw rows")
        seen, packed = set(), []
        for r in rows:
            actor, state = r["id"], r["state"]
            _check(type(actor) is int and actor > 0 and actor not in seen, "invalid id")
            seen.add(actor)
            last, age = r["last"], r["age_ticks"]
            _check(
                type(last) is int
                and type(age) is int
                and 0 <= tick - last == age <= EXPIRE,
                "invalid age",
            )
            expected = "lost" if age == EXPIRE else "held" if age else "observed"
            _check(
                state == expected and bool(r["members"]) == (age == 0),
                "invalid contact",
            )
            _check(r["kind"] in ("motor", "person", "bicycle"), "invalid kind")
            xy = None if state == "lost" else _xy(r["xy"])
            residual = r["residual_m"]
            _check(
                residual is None or (_finite(residual) and residual >= 0),
                "invalid residual",
            )
            if i < cut:
                packed.append(
                    (
                        actor,
                        state,
                        last,
                        r["kind"],
                        xy,
                        residual,
                        tuple(r["members"]),
                        r["forecasts"]["short"]["endpoints"] is not None,
                    )
                )
            if actor != ident:
                continue
            born = r["born"]
            _check(
                type(born) is int
                and state != "lost"
                and (
                    born == tick
                    if not focal
                    else born == focal[0]["born"] and r["kind"] == focal[0]["kind"]
                ),
                "incomplete focal history or reused id",
            )
            if state == "observed":
                measured[tick] = xy
            focal.append(r)
        _check(not focal or ident in seen, "missing focal row")
        if i < cut:
            prefix.append((tick, tuple(packed)))
    _check(
        focal
        and focal[-1]["state"] == "observed"
        and focal[-1]["forecasts"]["short"]["endpoints"] is not None,
        "expected observed issue with short forecast",
    )
    _check(
        measured.keys() == reference.keys(), "reference ticks must match measurements"
    )
    return tuple(prefix), focal, measured, {t: _xy(reference[t]) for t in measured}


@lru_cache(maxsize=2)
def _background(prefix):
    """Only immutable camera inputs and immutable results are shared across calls."""
    model = StableMotion()
    for tick, packed in prefix:
        model.step(
            tick,
            [
                dict(
                    id=k,
                    state=s,
                    last=t,
                    age_ticks=tick - t,
                    kind=kind,
                    xy=xy,
                    residual_m=res,
                    members=members,
                    forecasts={"short": {"endpoints": {} if issued else None}},
                )
                for k, s, t, kind, xy, res, members, issued in packed
            ],
        )
    return tuple((k, tuple(v)) for k, v in model._history.items()), tuple(
        model._headings.items()
    )


def _replay(tape, focal, positions, background):
    first = focal[0]
    ident, born = first["id"], first["born"]
    track = _Track(ident, first["kind"], born)
    model = StableMotion()
    # The only cross-actor state is a leader streak tested at >= 3.
    # A leader at issue must have won on BOTH preceding ticks. Earlier
    # leader choices affect neither positions nor headings. Restore the
    # neighbors before the final three steps and recompute all three.
    cut = len(tape) - 3
    for i, (tick, rows) in enumerate(tape):
        if tick < born:
            continue
        original = focal[tick - born]
        item = None
        if tick in positions:
            item = dict(xy=positions[tick], members=original["members"])
        row, _ = track.update(tick, item, False, {})
        _check(
            row["state"] == original["state"] and row["last"] == original["last"],
            "inconsistent measurement history",
        )
        _check(
            (row["forecasts"]["short"]["endpoints"] is None)
            == (original["forecasts"]["short"]["endpoints"] is None),
            "inconsistent short support",
        )
        if row["prior_xy"] is not None:
            _xy(row["prior_xy"])
        if row["residual_m"] is not None:
            _check(isfinite(row["residual_m"]), "nonfinite innovation")
        if i == cut:
            histories, headings = background
            model._history.update((k, list(p)) for k, p in histories if k != ident)
            model._headings.update((k, h) for k, h in headings if k != ident)
        current = [row]
        if i >= cut:
            current = [row if other["id"] == ident else other for other in rows]
        output = model.step(tick, current)[ident]
    _check(output["scene"] is not None, "unsupported issue")
    for arm in ("stable", "braking", "scene"):
        for value in output[arm].values():
            _xy(value)
    return output


def substitute(tape, ident, reference):
    """Privileged diagnostic only. Hold association, gaps and neighbors fixed."""
    try:
        prefix, focal, camera, recorded = _prepare(tape, ident, reference)
        issue = tape[-1][0]
        x, y = camera[issue]
        a, b = recorded[issue]
        dx, dy = a - x, b - y
        corrected = {t: _xy((u + dx, v + dy)) for t, (u, v) in camera.items()}
        anchored = {t: _xy((u - dx, v - dy)) for t, (u, v) in recorded.items()}
        corrected[issue], anchored[issue] = recorded[issue], camera[issue]
        background = _background(prefix)
        return {
            arm: _replay(tape, focal, path, background)
            for arm, path in (
                ("A", camera),
                ("B", corrected),
                ("C", anchored),
                ("D", recorded),
            )
        }
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError("malformed substitution") from exc
