"""Development-only contact and motion models. Prediction takes observations alone."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import engine, records

HORIZONS = (1, 2, 3, 5)
TASK = {"S2": "binary", "S6": "regression"}
WIDTHS = (0, 16, 32, 64)
SEEDS = (7, 41, 109, 157, 223)
SHAPE = (5, 8)
VERSION = 1


def inputs(stage, history, point, delay_us, seconds=None):
    """Five 0.4 s history tokens, incoming velocity and local-to-world basis.

    Recompute velocity from the last six samples. Never accept a source velocity.
    Points are generic, including wrong links and diagnostic true contacts.
    """
    h = np.asarray(history, float)
    p = np.asarray(point, float)
    n = len(h)
    dt = np.asarray(delay_us)
    if (
        h.shape != (n, 11, 2)
        or p.shape != (n, 2)
        or dt.shape != (n,)
        or dt.dtype.kind != "i"
        or np.any((dt < 800_000) | (dt > 1_150_000))
        or not np.isfinite(h).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("invalid history, contact or delay in microseconds")
    dt = dt / 1e6
    rel = h - h[:, -1:]
    v = np.arange(-2.5, 3) @ rel[:, -6:] / 3.5
    speed = np.linalg.norm(v, axis=1)
    along = np.broadcast_to([1.0, 0.0], v.shape).copy()
    moving = speed > 0.05
    along[moving] = v[moving] / speed[moving, None]
    basis = np.stack((along, along[:, ::-1] * [-1, 1]), axis=1)
    rot = basis.transpose(0, 2, 1)
    error = p - h[:, -1] - v * dt[:, None]
    delta = (error[:, None] @ rot).clip(-12, 12)
    local = rel @ rot
    start, middle, end = local[:, :-2:2], local[:, 1::2], local[:, 2::2]
    x = np.empty((n, *SHAPE), np.float32)
    if stage == "S2" and seconds is None:
        x[:, :, 0] = np.log1p(np.linalg.norm(error, axis=1).clip(max=60))[:, None]
        x[:, :, 2:4] = delta
    elif (
        stage == "S6" and np.shape(seconds) == (n,) and np.isin(seconds, HORIZONS).all()
    ):
        x[:, :, 0] = delta[:, :, 0]
        x[:, :, 2] = delta[:, :, 1]
        x[:, :, 3] = np.asarray(seconds)[:, None]
    else:
        raise ValueError("unexpected task or forecast horizon")
    # Channel 1 is the equal-width control for the channel 0 intervention.
    x[:, :, 1] = (middle - (start + end) / 2)[:, :, 1].clip(-1, 1)
    x[:, :, 4:6] = ((end - start) / 0.4).clip(-45, 45)
    x[:, :, 6] = dt[:, None] + np.arange(4, -1, -1) * 0.4
    x[:, :, 7] = speed[:, None].clip(max=45)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite motion features")
    return x, v, basis


def shape(stage):
    return dict(
        x=np.empty((0, *SHAPE), np.float32),
        y=np.empty((0, 1 if stage == "S2" else 2), np.float32),
    )


@dataclass(frozen=True)
class Model:
    stage: str
    net: object
    config: dict


def load(folder, manifest_sha256, stage, device="cpu", batch=1024, *, arm=None, seed=7):
    """Verify the independent seal, then restore exactly one full-data checkpoint."""
    return Frozen(folder, manifest_sha256).load(
        stage, device, batch, arm=arm, seed=seed
    )


class Frozen:
    """Verify the whole immutable package once when replaying multiple seeds."""

    def __init__(self, folder, manifest_sha256):
        self.folder = Path(folder)
        state = records.verify(self.folder, manifest_sha256)
        if (
            state["phase"] != "motion"
            or state["status"] != "complete"
            or state["features"] != VERSION
            or state["model_code"] != records.digest(Path(__file__))
            or state["engine_code"] != records.digest(Path(engine.__file__))
        ):
            raise ValueError("incompatible training release")
        self.synthetic = state["demo"]
        self.queue = state["queue"]
        self.selected = state["selected"]

    def load(self, stage, device="cpu", batch=1024, *, arm=None, seed=7):
        if stage not in TASK:
            raise ValueError("unknown stage")
        if arm is None:
            arm = self.selected[stage]
        if arm not in WIDTHS or seed not in SEEDS:
            raise ValueError("unknown arm, stage or seed")
        (item,) = (
            i
            for i in self.queue
            if i["stage"] == stage
            and i["fraction"] == 1
            and i["config"]["width"] == arm
            and i["config"]["seed"] == seed
        )
        path = self.folder / item["id"] / "checkpoints" / f"epoch-{item['best']}.pt"
        if path.is_symlink() or records.digest(path) != item["sha256"]:
            raise ValueError("changed checkpoint")
        config = dict(item["config"], device=device, batch=batch)
        net = engine.restore(shape(stage), TASK[stage], config, path)
        return Model(stage, net, config)


def _observation(x, rows):
    return x["history"][rows], x["frame_us"][rows] - x["start_us"][rows]


def probabilities(model, x):
    """(starts, 4) raw independent sigmoids, NaN padding. No ranking or rejection."""
    n = len(x["history"])
    if (
        model.stage != "S2"
        or x["slot"].shape != (n, 4)
        or x["point"].shape != (n, 4, 2)
    ):
        raise ValueError("expected S2 and a four-candidate roster")
    result = np.full((n, 4), np.nan)
    rows, k = np.nonzero(x["slot"] >= 0)
    if len(rows):
        h, dt = _observation(x, rows)
        features, _, _ = inputs("S2", h, x["point"][rows, k], dt)
        result[rows, k] = engine.predict(model.net, dict(x=features), model.config)[
            :, 0
        ]
    return result


def forecast(model, x, point):
    """Absolute locations at 1/2/3/5 s from one point per start. NaN pair rejects."""
    n = len(x["history"])
    p = np.asarray(point, float)
    if model.stage != "S6" or p.shape != (n, 2):
        raise ValueError("expected S6 and one contact per start")
    output = np.full((n, len(HORIZONS), 2), np.nan)
    rows = np.flatnonzero(~np.isnan(p).all(1))
    if len(rows):
        repeated = np.repeat(rows, len(HORIZONS))
        seconds = np.tile(HORIZONS, len(rows))
        h, dt = _observation(x, repeated)
        features, v, basis = inputs("S6", h, p[repeated], dt, seconds)
        local = engine.predict(model.net, dict(x=features), model.config)
        correction = (local[:, None, :] @ basis)[:, 0]
        absolute = p[repeated] + seconds[:, None] * v + correction
        output[rows] = absolute.reshape(-1, len(HORIZONS), 2)
    return output
