"""A deterministic metric path bank and a learned three-second choice."""

import torch
from torch import nn

from .scene_net import HORIZONS

ARMS = ("choice_focal", "choice_scene", "choice_wide", "choice_hit")
VERSION = 2
PATHS = ("continue", "stop", "slower", "faster", "left", "right")


def _length(v):
    return torch.linalg.vector_norm(v, dim=-1, keepdim=True)


def _kinematics(x):
    """Two disjoint 0.4 s intervals whose midpoints are 0.6 s apart."""
    early = (x[:, :, 2] - x[:, :, 0]) * 2.5
    late = (x[:, :, 5] - x[:, :, 3]) * 2.5
    before, after = _length(early), _length(late)
    cross = early[..., :1] * late[..., 1:] - early[..., 1:] * late[..., :1]
    bend = cross / (before * after).clamp_min(1.0)
    return (late - early) / 0.6, (after - before) / 0.6, bend


def _bank(v, basis, recent_v, accel, bend, supported, t):
    """Four times in seconds, outputs in metres in the original XY frame."""
    # Never alter the control, even for an implausible measured speed.
    cv = v[:, None] * t[:, None]
    speed = _length(v).clamp_max(50.0)
    speed = torch.where(supported, speed, 0.0)
    forward, left = basis.unbind(1)

    def straight(distance):
        return distance[..., None] * forward[:, None]

    def brake(initial, rate):
        # Integrate only until rest. Never reverse after a stop.
        moving = torch.minimum(t, initial / rate)
        return straight(moving * (initial - 0.5 * rate * moving))

    # At the end of a brake the one-second LS slope can remain large even
    # after a measured halt. Allow the last 0.4 s to shorten this branch.
    recent = (recent_v * forward).sum(1, keepdim=True).clamp_min(0)
    stop = brake(torch.minimum(speed, recent), 4.0)
    # The LS estimate lags the issue time by 0.5 s under steady acceleration.
    # At 3 s a 4/3 acceleration multiplier compensates this lag.
    rate = (-accel * (4 / 3)).clamp(0.8, 2.0)
    slower = brake(speed, torch.minimum(rate, (speed / 3).clamp_min(0.001)))
    gain = (accel * (4 / 3)).clamp(0.8, 2.0)
    gain = torch.where(supported, gain, 0.0)
    gain = torch.minimum(gain, (50.0 - speed) / 5)
    faster = straight(t * (speed + 0.5 * gain * t))

    def arc(sign):
        # Constant yaw, with a half-second heading correction only for an
        # already visible bend in this direction. No unbounded circular loops.
        observed = (sign * bend / 0.6).clamp_min(0)
        divisor = speed.clamp_min(1.0)
        rate = torch.maximum(observed, 0.85 / divisor)
        rate = torch.minimum(rate, 4.0 / divisor).clamp_max(0.45)
        half = 0.5 * rate * t
        angle = half + 0.5 * torch.minimum(observed, rate)
        chord = 2 * speed * half.sin() / rate
        return (
            straight(chord * angle.cos())
            + (sign * chord * angle.sin())[..., None] * left[:, None]
        )

    return torch.stack((cv, stop, slower, faster, arc(1), arc(-1)), dim=1)


def top_path(paths, scores):
    """First index wins ties. The caller may pass either logits or probabilities."""
    index = scores.argmax(dim=1)
    return paths[torch.arange(len(paths), device=paths.device), index]


def endpoint_distance_squared(paths, y):
    """Only the three-second endpoint enters either classification objective."""
    # Match the double-precision scoring subtraction on CPU. MPS lacks fp64.
    dtype = torch.float32 if paths.device.type == "mps" else torch.float64
    delta = paths[:, :, 2].to(dtype) - y[:, None, 2].to(dtype)
    return delta.square().sum(-1)


def nearest(paths, y):
    """First index wins exact ties."""
    return endpoint_distance_squared(paths, y).argmin(dim=1)


class ChoiceNet(nn.Module):
    """Input [B,3,6,2] at 5 Hz relative to the current focal origin, plus kinds.

    One ordered motion token per actor, four attention heads, one focal query.
    Slot zero is always present. Other slots are an unordered set. The focal
    ablation masks both slots without changing parameter count or initialization.
    """

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown choice arm")
        self.arm = arm
        width = 96 if arm == "choice_wide" else 48
        self.heads = 4
        self.depth = width // self.heads
        self.register_buffer("classes", torch.eye(4), persistent=False)
        self.register_buffer(
            "slope", torch.tensor([-5, -3, -1, 1, 3, 5]), persistent=False
        )
        self.register_buffer(
            "time", torch.tensor(HORIZONS, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "earlier", torch.ones(6, 6, dtype=torch.bool).tril(-1), persistent=False
        )
        self.encoder = nn.Sequential(
            nn.Linear(27, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width, bias=False)
        self.key_value = nn.Linear(width, width * 2, bias=False)
        self.mix = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
        )
        self.readout = nn.LayerNorm(width)
        self.head = nn.Linear(width, 6)
        # Begin close to the extrapolation control. Keep the encoder trainable.
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[0] = 1.0

    def _encode(self, x, kind):
        if x.ndim != 4 or x.shape[1:] != (3, 6, 2) or kind.shape != x.shape[:2]:
            raise ValueError("expected [B,3,6,2] histories and [B,3] kinds")
        if x.dtype != torch.float32 or kind.dtype != torch.int64:
            raise ValueError("expected float32 histories and int64 kinds")
        if ((kind < 0) | (kind > 3)).any() or (kind[:, 0] == 3).any():
            raise ValueError("invalid kind or absent focal")
        if self.arm == "choice_focal":
            kind = kind.clone()
            kind[:, 1:] = 3
        hidden = kind == 3
        x = x.masked_fill(hidden[..., None, None], 0.0)
        if not torch.isfinite(x).all() or x[:, 0, -1].any():
            raise ValueError("require finite observed histories at a centered origin")

        velocity = (x * self.slope[:, None]).sum(2) / 7
        v = velocity[:, 0]
        speed = _length(v)
        steps = x[:, :, 1:] - x[:, :, :-1]
        travel = _length(steps[:, 0]).sum(1)
        supported = (speed >= 0.2) & (_length(x[:, 0, 0]) >= 0.6 * travel)
        # With weak direction retain scalar features but erase all oriented
        # token components. An arbitrary world axis can act as a site cue.
        axis = torch.where(supported, v / speed.clamp_min(0.2), 0.0)
        left = torch.stack((-axis[:, 1], axis[:, 0]), dim=1)
        basis = torch.stack((axis, left), dim=1)
        acceleration, change, bend = _kinematics(x)
        recent_v = (x[:, 0, 5] - x[:, 0, 3]) * 2.5
        paths = _bank(
            v, basis, recent_v, change[:, 0], bend[:, 0], supported, self.time
        )

        # Keep absolute headings and geographic coordinates out of tokens.
        pos = x[:, :, -1]
        relative = velocity - v[:, None]
        gap = _length(pos)
        radial = (relative * pos).sum(-1, keepdim=True) / gap.clamp_min(0.5)
        vectors = torch.cat(
            (
                steps.flatten(1, 2) / 2.0,
                velocity / 10.0,
                acceleration / 2.0,
                pos / 15.0,
                relative / 10.0,
            ),
            dim=1,
        )
        local = vectors @ basis.transpose(1, 2)
        motion = local[:, :15].reshape(len(x), 3, 10)
        other = local[:, 15:].reshape(len(x), 4, 3, 2).transpose(1, 2).flatten(2)
        features = torch.cat(
            (
                motion,
                other,
                change / 2,
                bend * 5,
                gap / 15,
                radial / 10,
                _length(velocity) / 10,
                self.classes[kind],
            ),
            dim=-1,
        )
        token = self.encoder(features.clamp(-8, 8))
        norm = self.norm(token)
        query = self.query(norm[:, :1]).reshape(len(x), 1, self.heads, self.depth)
        key, value = (
            self.key_value(norm).reshape(len(x), 3, 2, self.heads, self.depth).unbind(2)
        )
        scores = (query * key).sum(-1) / self.depth**0.5
        attention = scores.masked_fill(hidden[..., None], -torch.inf).softmax(1)
        pooled = (attention[..., None] * value).sum(1).flatten(1)
        merged = token[:, 0] + self.mix(pooled)
        latent = self.readout(merged + self.ff(merged))

        # A duplicate endpoint can never win the first-index target. In
        # particular a wholly stationary history has just one eligible class.
        end = paths[:, :, 2]
        same = (end[:, :, None] == end[:, None]).all(-1)
        duplicate = (same & self.earlier).any(-1)
        logits = self.head(latent).masked_fill(duplicate, -torch.inf)
        return paths, logits, latent

    def choices(self, x, kind):
        """Hit arm returns normalized hit weights. Others predict nearest class."""
        paths, logits, _ = self._encode(x, kind)
        return paths, logits.softmax(1)

    def forward(self, x, kind, *, return_latent=False):
        paths, logits, latent = self._encode(x, kind)
        pred = top_path(paths, logits.softmax(1))
        return (pred, latent) if return_latent else pred


def load_choice(path, device="cpu"):
    """Only the fixed architecture and finite tensor state from a reviewed file."""
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(obj, dict) or set(obj) != {
        "version",
        "arm",
        "seed",
        "step",
        "epoch",
        "state",
    }:
        raise ValueError("invalid choice checkpoint")
    if type(obj["version"]) is not int or obj["version"] != VERSION:
        raise ValueError("unknown choice checkpoint version")
    if any(type(obj[k]) is not int or obj[k] < 0 for k in ("seed", "step", "epoch")):
        raise ValueError("invalid choice metadata")
    with torch.random.fork_rng(devices=[]):
        model = ChoiceNet(obj["arm"])
    state = obj["state"]
    expected = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("invalid choice state")
    for key, tensor in state.items():
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tensor.shape != expected[key].shape
            or tensor.dtype != expected[key].dtype
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"invalid choice tensor {key}")
    model.load_state_dict(state)
    return model.to(device).eval()
