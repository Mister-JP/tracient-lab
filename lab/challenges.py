"""Small development controls for real adapters. Never use reference substitutions as inputs at deployment."""

from collections import Counter
import numpy as np


def check_prefix(build, packets, issue):
    """Check an adapter twice, with all packets and only the already arrived ones.

    Each packet is (arrival, payload). Build must be deterministic and stateless.
    """
    packets = tuple(packets)
    available = tuple(p for p in packets if p[0] <= issue)
    if not available or len(available) == len(packets):
        raise ValueError("need observations before and after issue")
    observed = np.array(build(available, issue), copy=True)
    full = np.asarray(build(packets, issue))
    if not np.isfinite(full).all() or not np.array_equal(observed, full):
        raise ValueError("future packet influenced the prefix")


def check_assignment(pairs):
    """At one time and in one view, a detection and a track can each be spent once."""
    mapping = {}
    seen = set()
    for track, box in pairs:
        if box in seen or track in mapping:
            raise ValueError("ambiguous assignment")
        mapping[track] = box
        seen.add(box)
    return mapping


def histories(estimate, reference):
    """Separate translation from displacement errors on fixed, aligned histories."""
    if (
        estimate.shape != reference.shape
        or estimate.ndim != 2
        or estimate.shape[1] != 2
        or len(estimate) < 2
    ):
        raise ValueError("expected aligned XY histories")
    if not np.isfinite(estimate).all() or not np.isfinite(reference).all():
        raise ValueError("invalid position")
    shift = reference[-1].astype(float) - estimate[-1]
    return dict(
        original=estimate,
        centre=estimate + shift,
        motion=reference - shift,
        both=reference,
    )


def ranking(endpoints, probabilities, truth, tolerance):
    """One decision. Score the ranked choice separately from hindsight coverage."""
    if (
        endpoints.ndim != 2
        or endpoints.shape[1] != 2
        or truth.shape != (2,)
        or probabilities.shape != (len(endpoints),)
        or not len(probabilities)
        or not np.isfinite(endpoints).all()
        or not np.isfinite(truth).all()
        or not np.isfinite(tolerance)
        or tolerance < 0
        or np.any(probabilities < 0)
        or not np.isclose(probabilities.sum(), 1.0)
    ):
        raise ValueError("invalid candidate bank")
    ok = np.linalg.norm(endpoints.astype(float) - truth, axis=1) <= tolerance
    return dict(first=bool(ok[probabilities.argmax()]), any=bool(ok.any()))


def warnings(events, calls):
    """Use pre-adjudicated, nonoverlapping opportunities. None denotes an unmatched alert.

    events maps event to (start, last useful time). Each call carries (event or None, delivery).
    """
    result = Counter(events=len(events))
    seen = set()
    if None in events or any(
        not np.isfinite([a, b]).all() or a > b for a, b in events.values()
    ):
        raise ValueError("invalid event")
    for event, stamp in sorted(calls, key=lambda x: x[1]):
        if not np.isfinite(stamp):
            raise ValueError("invalid delivery")
        if event is None:
            result["unmatched"] += 1
        elif event not in events:
            raise ValueError("unknown event")
        elif stamp < events[event][0]:
            result["early"] += 1
        elif stamp > events[event][1]:
            result["late"] += 1
        elif event in seen:
            result["duplicate"] += 1
        else:
            seen.add(event)
    result.update(hits=len(seen), misses=len(events) - len(seen))
    return result
