"""Offline camera timings and zero-waiting-room scheduling sensitivity."""

from collections import Counter, defaultdict
from math import ceil

from .vision_pilot import require

PERIOD = 200_000_000


def distribution(values):
    ordered = sorted(values)
    return dict(
        n=len(values),
        total_ns=sum(values),
        **{
            f"p{p}_ns": ordered[ceil(len(values) * p / 100) - 1] if ordered else None
            for p in (50, 95, 99)
        },
    )


class Service:
    """Each clock pays for its own traversal, even when the decoder is shared."""

    def __init__(self, model, event, delivery):
        self.model, self.event, self.delivery = model, event, delivery
        self.times = defaultdict(list)
        self.counts = defaultdict(Counter)
        self.service = defaultdict(list)
        self.busy_until = {}
        self.advance = Counter()
        self.previous = {}
        self.window = self.finish = None

    def record(self, event):
        require(event.get("model", self.model) == self.model, "event detector")
        self.event(dict(model=self.model) | event)
        if "error" in event:
            # Preserve the original exception from the timing context.
            self.finish = {}
            return
        require(self.finish is None, "closed stream")
        stage = event["stage"]
        values = self.times[stage]
        if stage in ("infer", "s6"):
            require(event["cold"] is (not values), "incorrect cold flag")
        if stage == "finish":
            self.finish = event
        values.append(event["elapsed_ns"])

    def step(self, row, estimates):
        window, tick, clock = (row[k] for k in ("window", "tick", "clock"))
        if self.window != window:
            self.window = window
            self.advance.clear()
            self.previous.clear()
        costs = {}
        for camera, view in row["views"].items():
            advance = view["advance_ns"]
            require(0 <= advance <= view["decode_ns"], "decoder timing")
            if not row["reused"]:
                self.advance[camera] += advance
            key = clock, camera
            traversed = self.advance[camera] - self.previous.get(key, 0)
            self.previous[key] = self.advance[camera]
            costs[camera] = traversed + view["decode_ns"] - advance + view["infer_ns"]
        costs["fused"] = costs["6"] + costs["7"]
        variants = {(v["method"], v["ground_m"]): v for v in row["variants"]}
        for output in estimates:
            method, ground, source = (
                output[k] for k in ("method", "ground_m", "source")
            )
            variant = variants[method, ground]
            # Mapping is timed jointly. Charge both projections even for a single view.
            ns = costs[source] + variant["map_ns"] + output["track_ns"]
            if source == "fused":
                ns += variant["fuse_ns"]
            self.schedule((window, clock, method, ground, source), tick, ns)

    def schedule(self, key, tick, ns):
        self.service[key].append(ns)
        arrival = tick * PERIOD
        accepted = arrival >= self.busy_until.get(key, 0)
        finish = arrival + ns if accepted else None
        late = accepted and ns > PERIOD
        if accepted:
            self.busy_until[key] = finish
        self.counts[key].update(
            scheduled=1,
            accepted=int(accepted),
            dropped=int(not accepted),
            completed=int(accepted),
            late=int(late),
            timely=int(accepted and not late),
        )
        self.delivery(
            dict(
                model=self.model,
                **self.fields(key),
                tick=tick,
                service_ns=ns,
                arrival_ns=arrival,
                finish_ns=finish,
                outcome="dropped" if not accepted else "late" if late else "timely",
            )
        )

    @staticmethod
    def fields(key):
        return dict(
            zip(("window", "clock", "method", "ground_m", "source"), key, strict=True)
        )

    def summary(self, rows, unique, calls):
        require(
            self.finish
            and self.finish["rows"] == rows
            and self.finish["unique_pairs"] == unique,
            "missing or incorrect finish",
        )
        for stage, n in dict(
            verify=1,
            open=1,
            load=1,
            load_s6=1,
            finish=1,
            decode=2 * unique,
            infer=2 * unique,
            map=6 * unique,
            fuse=6 * unique,
            track=18 * rows,
            row=rows,
            s6=calls,
        ).items():
            require(len(self.times.get(stage, ())) == n, "event count " + stage)
        require(
            sum(v["scheduled"] for v in self.counts.values()) == rows * 18,
            "schedule count",
        )
        return dict(
            model=self.model,
            stages={
                k: dict(
                    all=distribution(v),
                    cold=distribution(v[:1]),
                    warm=distribution(v[1:]),
                )
                for k, v in self.times.items()
            },
            scheduling=[
                dict(**self.fields(k), **v, service=distribution(self.service[k]))
                for k, v in self.counts.items()
            ],
        )
