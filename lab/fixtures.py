"""Known synthetic mechanisms for plumbing checks. No footage or model downloads."""

import numpy as np


def sample(stage, role):
    """Eight observations at 5 Hz. Two decisions share each event key."""
    stage_id, role_id = int(stage[1]), ["train", "val", "test", "transfer"].index(role)
    rng = np.random.default_rng(100 * stage_id + role_id)
    n = 96 if role == "train" else 48
    # Motion is defined relative to decision time, including sensor delay.
    capture_ms = np.arange(-7, 1)[None, :] * 200 - 50
    t = capture_ms / 1000
    signal, speed, offset, other = rng.normal(size=(4, n, 1))
    tags = signal > 0
    values = signal + 0 * t
    if stage == "S1":  # Object evidence from a proposed region
        y = tags
    elif stage == "S2":  # Pairwise appearance and motion discrepancy
        values = abs(signal + speed * t / 4)
        y = values[:, -1:] < 0.7
    elif stage in ("S3", "S6"):
        values = signal + speed * t
        horizon = 3 if stage == "S6" else 0
        y = np.hstack([signal + horizon * speed, offset + horizon * other])
    elif stage == "S4":  # Pulses versus steady illumination
        values = offset + tags * np.cos(2 * np.pi * 1.3 * t + other)
        y = tags
    elif stage == "S5":  # Facing phase and permitted lane together
        y = tags & (other > -0.3)
    elif stage == "S7":  # Co-arrival proxy
        values = signal + t
        y = np.abs(signal - offset) < 0.75
    else:
        raise ValueError("unknown stage")
    i = np.arange(n)
    night = i % 2 == 0
    if (
        stage == "S4"
    ):  # Deliberate missing site × night cell to challenge pooled scores.
        night = i % 3 == 0
    nuisance = rng.normal(size=(n, 1))
    x = np.stack(
        np.broadcast_arrays(values, nuisance, speed, offset + other * t, other), axis=-1
    )
    x += rng.normal(size=x.shape) * np.where(night, 0.22, 0.07)[:, None, None]
    available, known = i % 13 != 0, i % 17 != 0
    x[~available] = 0
    y = y.astype(np.float32)
    y[~known] = 0
    issue = 5000 + 2400 * i
    capture = issue[:, None] + capture_ms

    def labels(kind, seq):
        return np.array([f"{role}-{kind}-{v}" for v in seq])

    return dict(
        x=x.astype(np.float32),
        y=y,
        known=known,
        available=available,
        night=night,
        case=labels("row", i),
        group=labels("event", i // 2),
        site=labels("site", (i // 2) % 3),
        time=capture,
        arrival=capture + 20,
        issue=issue,
        concept=tags.ravel().astype(np.float32),
        nuisance=(nuisance.ravel() > 0).astype(np.float32),
    )


def write(stage, folder):
    folder.mkdir()
    for role in ("train", "val", "test", "transfer"):
        np.savez(folder / (role + ".npz"), **sample(stage, role))
