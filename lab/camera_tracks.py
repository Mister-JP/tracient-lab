"""Past-only association and motion estimates on the camera replay clock."""

from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
from math import dist, isfinite
import os
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import camera_stream as camera
from .vision_pilot import WEIGHTS, require

STEP_US = 200_000
HORIZONS = (1, 2, 3, 5)
WINDOWS = {"short": (5, 3), "long": (10, 6)}
GATE_M = 4.0
EXPIRE = 5
NEAR_M = 2.0
SOURCES = ("6", "7", "fused")
PRIMARY = ("metadata", "center", -2.2, "fused")


def fit(samples, span, minimum):
    """Least-squares slope in m/s on measured ticks. Anchor at last measurement."""
    since = samples[-1][0] - span
    points = [(t, p) for t, p in samples if t >= since]
    ticks = [t for t, _ in points]
    if len(points) < minimum:
        return ticks, None
    mean = sum(ticks) / len(ticks)
    denom = sum((t - mean) ** 2 for t in ticks) / 5
    return ticks, [
        sum((t - mean) * (p[i] - points[-1][1][i]) for t, p in points) / denom
        for i in (0, 1)
    ]


def _move(xy, velocity, dt):
    return [x + u * dt for x, u in zip(xy, velocity, strict=True)]


def _endpoints(xy, velocity):
    return {str(h): _move(xy, velocity, h) for h in HORIZONS}


def _signal(evidence, actor, tick, allowed, born):
    """A synthetic observation of one track's left indicator or governing left turn."""

    def unknown(reason):
        return dict(value="unknown", reason=reason, tick=None)

    if not evidence:
        return unknown("missing")
    values = set()
    stamps = []
    for cue in evidence:
        if (
            not isinstance(cue, dict)
            or not {"actor", "movement", "tick", "valid", "value"} <= cue.keys()
        ):
            return unknown("malformed")
        if (
            type(cue["actor"]) is not int
            or cue["actor"] != actor
            or cue["movement"] != "left"
        ):
            return unknown("address")
        stamp = cue["tick"]
        if type(stamp) is not int or stamp < born or stamp > tick:
            return unknown("clock")
        if tick - stamp > 1:
            return unknown("stale")
        if cue["valid"] is not True or cue["value"] not in allowed:
            return unknown("abstain")
        stamps.append(stamp)
        values.add(cue["value"])
    if len(values) != 1:
        return unknown("conflict")
    return dict(value=values.pop(), reason=None, tick=min(stamps))


def signals(actor, tick, evidence, *, born=0):
    """Synthetic interface fixture only. This diagnostic can never grant clearance."""
    require(
        type(tick) is int and 0 <= born <= tick and type(actor) is int and actor > 0,
        "cue target",
    )
    lamp = _signal(evidence.get("s4"), actor, tick, ("on", "off"), born)
    turn = _signal(evidence.get("s5"), actor, tick, ("permitted", "veto"), born)
    status = "unknown"
    if turn["value"] == "veto":
        status = "veto"
    elif turn["value"] == "permitted" and lamp["value"] == "on":
        status = "indicated"
    return dict(s4=lamp, s5=turn, context=status)


@dataclass
class _Track:
    ident: int
    kind: str
    born: int
    samples: deque = field(default_factory=lambda: deque(maxlen=16))
    fits: dict = field(default_factory=dict)

    def position(self, tick, arm="short"):
        last, xy = self.samples[-1]
        v = self.fits[arm][1]
        return _move(xy, v, (tick - last) / 5) if v else list(xy)

    def update(self, tick, item, primary, evidence):
        predicted = self.position(tick) if self.samples else None
        if item:
            self.samples.append((tick, tuple(item["xy"])))
            self.fits = {k: fit(self.samples, *cfg) for k, cfg in WINDOWS.items()}
        last, xy = self.samples[-1]
        age = tick - last
        lost = age >= EXPIRE
        state = "lost" if lost else "held" if age else "observed"
        forecasts = {}
        for arm, (support, velocity) in self.fits.items():
            reason = "lost" if lost else "history" if velocity is None else None
            forecasts[arm] = dict(
                ticks=list(support),
                velocity_mps=list(velocity) if velocity else None,
                reason=reason,
                endpoints=None
                if reason
                else _endpoints(self.position(tick, arm), velocity),
            )
        history = [(t, p) for t, p in self.samples if tick - 15 <= t <= tick - 5]
        reason = None
        if not primary:
            reason = "other_variant"
        elif age:
            reason = "no_contact"
        elif len(history) != 11:
            reason = "history"
        forecasts["learned"] = dict(
            ticks=[t for t, _ in history] if primary else [],
            reason=reason,
            endpoints=None,
        )
        row = dict(
            id=self.ident,
            kind=self.kind,
            born=self.born,
            last=last,
            age_ticks=age,
            state=state,
            xy=None if lost else self.position(tick),
            prior_xy=predicted,
            residual_m=dist(predicted, xy) if item and predicted else None,
            members=list(item["members"]) if item else [],
            forecasts=forecasts,
            **signals(
                self.ident,
                tick,
                evidence if item and self.kind == "motor" else {},
                born=self.born,
            ),
        )
        return row, [p for _, p in history] if reason is None else None


def _assign(tracks, tick, items):
    """Maximize legal matches, then minimize total distance. Stable source order."""
    n, m = len(tracks), len(items)
    if not n or not m:
        return {}
    cost = np.full((n, m + n), (min(n, m) + 1) * GATE_M)
    cost[:, :m] = np.inf
    for i, tr in enumerate(tracks):
        pos = tr.position(tick)
        for j, item in enumerate(items):
            if tr.kind == item["kind"]:
                delta = dist(pos, item["xy"])
                if delta <= GATE_M:
                    cost[i, j] = delta
    rows, cols = linear_sum_assignment(cost)
    return {tracks[i].ident: int(j) for i, j in zip(rows, cols, strict=True) if j < m}


def _pairs(rows):
    for a, b in combinations((r for r in rows if r["state"] != "lost"), 2):
        separation = {}
        for arm in (*WINDOWS, "learned"):
            x, y = (r["forecasts"][arm]["endpoints"] for r in (a, b))
            separation[arm] = dist(x["3"], y["3"]) if x and y else None
        d = separation["short"]
        yield dict(
            ids=[a["id"], b["id"]],
            distance_3s_m=separation,
            proximity=None if d is None else d <= NEAR_M,
            context=[a["context"], b["context"]],
            decision="abstain",
            action=None,
        )


class _Bank:
    """One independent clock, detector, window, map and observation source."""

    def __init__(self):
        self.active = []
        self.next_id = 1
        self.last_tick = None

    def step(self, tick, items, *, predict=None, cues=None):
        require(
            type(tick) is int
            and tick >= 0
            and (self.last_tick is None or tick == self.last_tick + 1),
            "nonsequential tracking",
        )
        self.last_tick = tick
        matches = _assign(self.active, tick, items)
        claimed = set(matches.values())
        for j, item in enumerate(items):
            if j not in claimed:
                matches[self.next_id] = j
                self.active.append(_Track(self.next_id, item["kind"], tick))
                self.next_id += 1
        rows, eligible, histories, alive = [], [], [], []
        for tr in self.active:
            j = matches.get(tr.ident)
            row, history = tr.update(
                tick,
                None if j is None else items[j],
                predict is not None,
                (cues or {}).get(tr.ident, {}),
            )
            rows.append(row)
            if history is not None:
                eligible.append(row)
                histories.append(history)
            if row["state"] != "lost":
                alive.append(tr)
        self.active = alive
        if eligible:
            x = dict(
                history=np.asarray(histories, float),
                frame_us=np.full(len(eligible), tick * STEP_US, dtype=np.int64),
                start_us=np.full(len(eligible), (tick - 5) * STEP_US, dtype=np.int64),
            )
            contacts = np.asarray([r["xy"] for r in eligible], float)
            output = np.asarray(predict(x, contacts), float)
            require(
                output.shape == (len(eligible), 4, 2) and np.isfinite(output).all(),
                "invalid learned output",
            )
            for row, points in zip(eligible, output.tolist(), strict=True):
                row["forecasts"]["learned"]["endpoints"] = dict(
                    zip(map(str, HORIZONS), points, strict=True)
                )
        return dict(tracks=rows, pairs=list(_pairs(rows)), inferred=len(eligible))


def _check(items, source, frame):
    require(len(items) <= (200 if source == "fused" else 100), "detector limit")
    used = set()
    for item in items:
        require(
            item["kind"] in ("person", "motor", "bicycle")
            and len(item["xy"]) == 2
            and all(type(v) in (int, float) and isfinite(v) for v in item["xy"])
            and type(item["score"]) in (int, float)
            and 0.5 <= item["score"] <= 1,
            "invalid observation",
        )
        views = []
        for member in item["members"]:
            view, index, ordinal = member.split("/")
            require(
                index == str(frame)
                and ordinal.isdecimal()
                and str(int(ordinal)) == ordinal
                and member not in used,
                "wrong frame or duplicate evidence",
            )
            views.append(view)
            used.add(member)
        require(
            views in (["6"], ["7"], ["6", "7"])
            if source == "fused"
            else views == [source],
            "incorrect source",
        )
    return used


class Tracking:
    """Consume one detector's complete stream. Real runs must use from_release."""

    @classmethod
    def from_release(cls, folder, manifest_sha256, *, emit):
        with camera._measure(
            emit, "load_s6", manifest_sha256=manifest_sha256, seed=7, device="mps"
        ) as event:
            require(
                os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0",
                "fallback forbidden",
            )
            from . import motion_models as motion
            import torch

            require(torch.backends.mps.is_available(), "native MPS required")
            require(motion.HORIZONS == HORIZONS, "forecast horizon mismatch")
            release = motion.Frozen(folder, manifest_sha256)
            require(release.synthetic is False, "synthetic training release")
            model = release.load("S6", device="mps", seed=7)
            event["width"] = release.selected["S6"]
            torch.mps.synchronize()

        def predict(x, contacts):
            with warnings.catch_warnings():
                warnings.filterwarnings("error", message="(?i).*fall.*back.*cpu.*")
                output = motion.forecast(model, x, contacts)
                torch.mps.synchronize()
                return output

        return cls(predict, emit=emit)

    def __init__(self, predict, *, emit):
        require(callable(predict), "need a learned forecast provider")
        self.predict = predict
        self.emit = emit
        self.schedule = iter(camera.schedule())
        self.banks = {}
        self.model = self.window = None
        self.ready = True
        self.calls = 0

    def step(self, row):
        require(self.ready, "closed or failed stream")
        self.ready = False
        request = next(self.schedule, None)
        require(
            request
            and all(
                type(row[k]) is type(v) and row[k] == v for k, v in request.items()
            ),
            "camera clock mismatch",
        )
        if "views" in row:
            require(
                set(row["views"]) == {"6", "7"}
                and all(v["index"] == row["frame"] for v in row["views"].values()),
                "wrong camera frame",
            )
        name = row["model"]
        require(name in WEIGHTS and self.model in (None, name), "mixed detectors")
        self.model = name
        if self.window != row["window"]:
            self.banks.clear()
            self.window = row["window"]
        results = []
        expected = {(m, g) for m in ("bottom", "center") for g in camera.GROUND}
        for variant in row["variants"]:
            method, ground = variant["method"], variant["ground_m"]
            require((method, ground) in expected, "unexpected or duplicate variant")
            expected.remove((method, ground))
            obs = variant["observations"]
            require(set(obs) == set(SOURCES), "missing observation source")
            ids = {}
            for source in SOURCES:
                key = row["clock"], method, ground, source
                meta = dict(
                    model=name, **request, method=method, ground_m=ground, source=source
                )
                with camera._measure(self.emit, "track", **meta) as event:
                    ids[source] = _check(obs[source], source, row["frame"])
                    if source == "fused":
                        require(ids[source] == ids["6"] | ids["7"], "fusion coverage")
                    bank = self.banks.setdefault(key, _Bank())

                    def predict(x, contacts):
                        with camera._measure(
                            self.emit,
                            "s6",
                            **meta,
                            cold=self.calls == 0,
                            count=len(contacts),
                        ) as batch:
                            self.calls += 1
                            output = self.predict(x, contacts)
                        event["s6_ns"] = batch["elapsed_ns"]
                        return output

                    data = bank.step(
                        row["tick"],
                        obs[source],
                        predict=predict if key == PRIMARY else None,
                    )
                results.append(
                    dict(
                        **meta,
                        **data,
                        track_ns=event["elapsed_ns"],
                        s6_ns=event.get("s6_ns", 0),
                    )
                )
        require(not expected, "missing variant")
        self.ready = True
        return results

    def finish(self):
        complete = self.ready and next(self.schedule, None) is None
        self.ready = False
        require(complete, "incomplete tracking")
