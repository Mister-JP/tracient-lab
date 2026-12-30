"""Causal motion and following controls on the existing camera track origins."""

from dataclasses import dataclass
from math import hypot, sqrt
from statistics import median

_HORIZONS = (1, 2, 3, 5)
# Dead band in m/s. Smaller for slow non-motor travel.
_FLOOR = {"motor": 0.45, "bicycle": 0.25, "person": 0.18}


@dataclass(frozen=True)
class _Fit:
    vx: float
    vy: float
    speed: float
    spread: float
    count: int
    center: float  # seconds, from the contributing pair midpoints

    @property
    def noise(self):
        # Heuristic reliability scale. Pairwise slopes share observations.
        return self.spread / sqrt(max(self.count - 2, 1))


def _fit(points):
    """Component medians of same-view secants, with one unknown offset per view set."""
    pairs = []
    support = set()
    for i, (t, x, y, views) in enumerate(points):
        for s, a, b, other in points[:i]:
            if views == other:
                dt = (t - s) / 5
                pairs.append(((x - a) / dt, (y - b) / dt, (t + s) / 10))
                support.update((s, t))
    if not pairs:
        return None
    vx, vy, center = (median(axis) for axis in zip(*pairs))
    spread = median(hypot(x - vx, y - vy) for x, y, _ in pairs)
    return _Fit(vx, vy, hypot(vx, vy), spread, len(support), center)


def _estimate(points, kind):
    last = points[-1][0]
    recent = _fit([p for p in points if p[0] >= last - 5])
    floor = _FLOOR[kind]
    fit = recent
    mode = "recent"
    if not recent or recent.count < 4 or recent.speed <= 3 * recent.noise:
        wide = _fit(points)
        # An older higher speed must agree within recent scatter. Otherwise
        # switching to the wide fit could undo a newly observed stop.
        if wide and (
            not recent or recent.count < 4 or wide.speed <= recent.speed + recent.noise
        ):
            fit, mode = wide, "wide"
    if not fit or fit.count < 3:
        return None, "unsupported"
    if fit.speed <= max(floor, 1.5 * fit.noise):
        return fit, "still"
    return fit, mode


def _brake(points, now):
    """Test for sustained, approximately straight slowing across two seconds."""
    last = points[-1][0]
    earlier = _fit([p for p in points if p[0] <= last - 5])
    if not earlier or earlier.count < 5:
        return 0.0
    drop = earlier.speed - now.speed
    if drop < max(1.0, 2 * (earlier.noise + now.noise)):
        return 0.0
    if earlier.vx * now.vx + earlier.vy * now.vy < 0.95 * earlier.speed * now.speed:
        return 0.0
    middle = _fit([p for p in points if last - 8 <= p[0] <= last - 3])
    if (
        not middle
        or middle.count < 4
        or not (now.speed + 0.15 * drop < middle.speed < earlier.speed - 0.15 * drop)
    ):
        return 0.0
    decel = drop / (now.center - earlier.center)
    return decel if decel <= 6 else 0.0


def _distance(speed, seconds, decel, duration):
    ramp = min(seconds, duration)
    return speed * seconds - decel * ramp * (seconds - 0.5 * ramp)


def _project(xy, unit, distances):
    x, y = xy
    dx, dy = unit
    return {
        str(h): [x + d * dx, y + d * dy]
        for h, d in zip(_HORIZONS, distances, strict=True)
    }


def _ahead(ident, motors):
    """Choose the nearest compatible observed motor center in a narrow corridor."""
    xy, (dx, dy), speed = motors[ident]
    if speed < 1:
        return None
    nearest = None
    for other, (pos, unit, v) in motors.items():
        if other == ident:
            continue
        x, y = pos[0] - xy[0], pos[1] - xy[1]
        gap = x * dx + y * dy
        if gap < 3 or abs(x * dy - y * dx) > 1:
            continue
        alignment = dx * unit[0] + dy * unit[1]
        if unit != (0.0, 0.0) and alignment < 0.97:
            continue
        candidate = (gap, other, v * alignment)
        if nearest is None or candidate < nearest:
            nearest = candidate
    return nearest


class StableMotion:
    """One instance per bank and window. Call once per consecutive 5 Hz tick."""

    def __init__(self):
        self._tick = None
        self._history = {}
        self._leaders = {}
        self._headings = {}

    def step(self, tick, rows):
        if (
            type(tick) is not int
            or tick < 0
            or (self._tick is not None and tick != self._tick + 1)
        ):
            raise ValueError("expected consecutive camera ticks")
        for row in rows:
            age = tick - row["last"]
            if (
                age < 0
                or age != row["age_ticks"]
                or (row["state"] == "observed") != (age == 0)
            ):
                raise ValueError("track observation clock mismatch")
        self._tick = tick
        history, result, motors, distances, headings = {}, {}, {}, {}, {}
        for row in rows:
            if row["state"] == "lost":
                continue
            ident = row["id"]
            points = self._history.get(ident, [])
            observed = row["state"] == "observed"
            if observed:
                views = tuple(sorted(m.split("/")[0] for m in row["members"]))
                points = [p for p in points if p[0] >= tick - 10]
                points.append((tick, *row["xy"], views))
            history[ident] = points
            # A vehicle that just stopped across the corridor retains evidence
            # of its prior direction. A vehicle first seen at rest has none.
            if ident in self._headings and tick - self._headings[ident][0] <= 10:
                headings[ident] = self._headings[ident]
            out = result[ident] = dict(
                stable=None,
                braking=None,
                scene=None,
                lead=None,
                speed=None,
                mode="history",
            )
            if row["forecasts"]["short"]["endpoints"] is None:
                continue
            fit, mode = (
                _estimate(points, row["kind"]) if points else (None, "unsupported")
            )
            speed = fit.speed if fit and mode != "still" else 0.0
            unit = (fit.vx / speed, fit.vy / speed) if speed else (0.0, 0.0)
            xy = row["xy"]
            out.update(mode=mode, speed=speed if fit else None)
            out["stable"] = _project(xy, unit, [speed * h for h in _HORIZONS])

            # Do not start or continue a maneuver on held or unreliable contact.
            reliable = (
                observed
                and row["kind"] == "motor"
                and fit
                and fit.count >= 5
                and any(p[3] == points[-1][3] for p in points[:-1] if p[0] >= tick - 5)
                and fit.noise <= max(0.55, speed * 0.2)
                and (row["residual_m"] or 0) <= 1.25
            )
            if reliable:
                if speed:
                    headings[ident] = (tick, unit)
                motors[ident] = (xy, headings.get(ident, (tick, unit))[1], speed)
            decel = _brake(points, fit) if reliable and mode == "recent" else 0.0
            duration = min(2.0, speed / decel) if decel else 0.0
            distances[ident] = [_distance(speed, h, decel, duration) for h in _HORIZONS]
            out["braking"] = _project(xy, unit, distances[ident])
            out["scene"] = _project(xy, unit, distances[ident])

        leaders = {}
        for ident, (xy, unit, speed) in motors.items():
            candidate = _ahead(ident, motors)
            if candidate is None:
                continue
            gap, other, projected = candidate
            prior, streak = self._leaders.get(ident, (None, 0))
            streak = streak + 1 if prior == other else 1
            leaders[ident] = (other, streak)
            closing = speed - projected
            free = max(gap - 5, 0.5)
            if streak < 3 or closing < 0.5 or free > 5 * closing:
                continue
            # Reduce relative speed to zero over the available distance. A
            # bounded reaction can still overshoot in a very tight encounter.
            decel = min(4.0, closing**2 / (2 * free))
            scene = [
                min(d, _distance(speed, h, decel, closing / decel))
                for h, d in zip(_HORIZONS, distances[ident], strict=True)
            ]
            if scene != distances[ident]:
                result[ident].update(lead=other, scene=_project(xy, unit, scene))
        self._leaders, self._history = leaders, history
        self._headings = headings
        return result
