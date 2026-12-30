"""Deterministic single-worker replay of one projected stream on a 5 Hz clock."""

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from sys import float_info

import numpy as np

from . import camera_tracks as tracks
from .camera_geometry import GATE
from .camera_service import PERIOD
from .vision_pilot import require

_HORIZONS = frozenset(map(str, tracks.HORIZONS))


@dataclass(frozen=True)
class Projection:
    tick: int
    frame: int
    observations: list
    age_ns: int = 0
    cues: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Arrival:
    tick: int
    service_ns: int
    load: Callable[[], Projection]


def _finite(value):
    # Assignment uses doubles while fitting can subtract the original integers.
    if type(value) is int:
        return -float_info.max <= value <= float_info.max and value == float(value)
    return type(value) is float and isfinite(value)


def _point(xy):
    return type(xy) is list and len(xy) == 2 and all(map(_finite, xy))


def _check_projection(p, tick, previous_frame, source):
    require(
        type(p) is Projection and type(p.tick) is int and p.tick == tick
        and type(p.frame) is int and previous_frame < p.frame < 2**63
        and type(p.age_ns) is int and 0 <= p.age_ns < PERIOD
        and p.age_ns <= tick * PERIOD,
        "invalid measurement clock",
    )
    require(
        type(p.observations) is list and len(p.observations) <= 200,
        "invalid projections",
    )
    try:
        for item in p.observations:
            # A member has one view digit, a 63-bit frame and a two-digit
            # ordinal at most. The bank checks uniqueness and exact addressing.
            require(
                type(item) is dict and type(item.get("kind")) is str
                and _point(item.get("xy"))
                and type(item.get("members")) is list and 1 <= len(item["members"]) <= 2
                and all(type(m) is str and len(m) <= 24 for m in item["members"]),
                "invalid observation fields",
            )
            gap = item["disagreement_m"]
            require(
                all(0 <= int(m.split("/")[-1]) < 100 for m in item["members"])
                and (
                    gap is None if len(item["members"]) == 1
                    else type(gap) in (int, float) and 0 <= gap <= GATE
                ),
                "invalid projection members",
            )
        tracks._check(p.observations, source, p.frame)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid projection") from exc
    _check_cues(p, tick)


def _check_cues(p, tick):
    # Only evidence from this contact can be supplied. In particular, never
    # accept a one-tick-old cue that could have originated in a dropped frame.
    require(type(p.cues) is dict and len(p.cues) <= len(p.observations), "cue count")
    for actor, channels in p.cues.items():
        require(
            type(actor) is int and actor > 0 and type(channels) is dict
            and channels.keys() <= {"s4", "s5"},
            "cue address",
        )
        for name, cues in channels.items():
            allowed = ("on", "off") if name == "s4" else ("permitted", "veto")
            require(type(cues) is list and len(cues) <= 2, "cue list")
            for cue in cues:
                require(
                    type(cue) is dict
                    and type(cue.get("actor")) is int and cue["actor"] == actor
                    and type(cue.get("tick")) is int and cue["tick"] == tick
                    and type(cue.get("movement")) is str and cue["movement"] == "left"
                    and type(cue.get("valid")) is bool
                    and type(cue.get("value")) is str and cue["value"] in allowed,
                    "invalid cue",
                )


def _check_result(result):
    # Singletons have no pairs and pair distances cover only three seconds.
    for row in result["tracks"]:
        require(
            (row["xy"] is None or _point(row["xy"]))
            and (row["prior_xy"] is None or _point(row["prior_xy"]))
            and (row["residual_m"] is None or _finite(row["residual_m"])),
            "invalid track geometry",
        )
        for estimate in row["forecasts"].values():
            velocity = estimate.get("velocity_mps")
            require(velocity is None or _point(velocity), "invalid fitted velocity")
            points = estimate["endpoints"]
            if points is not None:
                require(
                    type(points) is dict and points.keys() == _HORIZONS
                    and all(map(_point, points.values())),
                    "invalid forecast endpoints",
                )
    require(
        all(
            d is None or _finite(d)
            for pair in result["pairs"]
            for d in pair["distance_3s_m"].values()
        ),
        "invalid pair distance",
    )


def replay(arrivals, *, ticks, source, predict=None):
    """Yield a completion ledger in input order. Each call owns one fresh window.

    Fully exhaust the iterator to establish coverage. A validation or callback
    error ends the window. See docs/admission.md for the evidence contract.
    """
    require(
        type(ticks) is range and ticks.step == 1
        and 0 <= ticks.start < ticks.stop and (ticks.stop - 1) * PERIOD < 2**63,
        "expected a nonempty consecutive tick range",
    )
    require(
        type(source) is str and source in tracks.SOURCES
        and (predict is None or callable(predict)),
        "invalid stream",
    )

    def checked_predict(x, contacts):
        shape = (len(contacts), len(tracks.HORIZONS), 2)
        output = predict(x, contacts)
        # The bank converts to float64, which would discard masks and coerce
        # nonnumeric values. Check the original batch before that conversion.
        require(
            type(output) is np.ndarray and output.shape == shape
            and output.dtype.kind in ("i", "u", "f")
            and np.isfinite(output).all(),
            "invalid learned output",
        )
        if output.dtype.kind in ("i", "u") and output.dtype.itemsize > 4:
            # NumPy comparison can round both sides. Python compares exactly.
            require(
                all(int(v) == float(v) for v in output.flat),
                "invalid learned output",
            )
        elif output.dtype.itemsize > 8:
            with np.errstate(over="ignore", under="ignore"):
                require(np.array_equal(output, output.astype(float)), "invalid learned output")
        return output

    predictor = checked_predict if predict is not None else None
    bank = tracks._Bank()
    last_frame, busy_until = -1, 0
    measured = {}
    for tick, request in zip(ticks, arrivals, strict=True):
        require(
            type(request) is Arrival and type(request.tick) is int and request.tick == tick
            and type(request.service_ns) is int and request.service_ns >= 0
            and callable(request.load),
            "invalid arrival",
        )
        arrival = tick * PERIOD
        record = dict(
            tick=tick, arrival_ns=arrival, deadline_ns=arrival + PERIOD,
            service_ns=request.service_ns, finish_ns=None, measured_ns=None,
            outcome="dropped", result=None, evidence={},
        )
        measured.pop(tick - tracks.EXPIRE - 1, None)
        if arrival < busy_until:
            # Age existing tracks at this missing tick. Discard all extrapolations.
            _check_result(bank.step(tick, []))
            yield record
            continue

        # Run to virtual completion before advancing the tracking clock again.
        busy_until = arrival + request.service_ns
        on_time = busy_until <= record["deadline_ns"]
        p = request.load()
        _check_projection(p, tick, last_frame, source)
        last_frame = p.frame
        measured[tick] = arrival - p.age_ns
        result = bank.step(tick, p.observations, predict=predictor, cues=p.cues)
        _check_result(result)
        require(
            p.cues.keys() <= {
                r["id"] for r in result["tracks"]
                if r["state"] == "observed" and r["kind"] == "motor"
            },
            "cue without a current motor contact",
        )
        for row in result["tracks"]:
            stamp = measured[row["last"]]
            record["evidence"][row["id"]] = dict(
                measured_ns=stamp,
                age_ns=busy_until - stamp,
                eligible={
                    arm: on_time and row["state"] == "observed"
                    and estimate["endpoints"] is not None
                    for arm, estimate in row["forecasts"].items()
                },
            )
        yield dict(
            record, finish_ns=busy_until, measured_ns=measured[tick],
            outcome="completed" if on_time else "late", result=result,
        )
