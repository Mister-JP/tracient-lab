"""A single-path residual forecaster for six aligned observations per actor."""

import torch
from torch import nn

ARMS = ("small", "clean", "noise", "scene")
HORIZONS = (1, 2, 3, 5)
WIDTH = 64
VERSION = 1


def _limit(v, maximum):
    # Preserve vectors inside the limit, including exact zero.
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return v / (norm / maximum).clamp_min(1)


class SceneNet(nn.Module):
    """x[B,3,6,2] in metres about the current focal point, kind[B,3] in 0..3.

    Slot zero must be observed. Batch and slot normalization are independent.
    Returns four displacements in the original frame, optionally with a latent.
    """

    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown arm")
        self.arm = arm
        focal = arm in ("clean", "noise")
        self.register_buffer(
            "ignore", torch.tensor([False, focal, focal]), persistent=False
        )
        self.register_buffer("classes", torch.eye(4), persistent=False)
        self.register_buffer(
            "time",
            torch.tensor(HORIZONS, dtype=torch.float32)[:, None],
            persistent=False,
        )
        self.register_buffer(
            "slope",
            torch.tensor([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0]) / 7,
            persistent=False,
        )

        # Ordered 5 interval motions, slope, current position, type.
        self.encoder = nn.Sequential(
            nn.Linear(18, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH)
        )
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 2 * WIDTH),
            nn.SiLU(),
            nn.Linear(2 * WIDTH, WIDTH),
        )
        self.readout = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 8)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.002)

    def forward(self, x, kind, *, return_latent=False):
        if x.shape != (len(x), 3, 6, 2) or kind.shape != (len(x), 3):
            raise ValueError("expected [batch, 3, 6, 2] histories and [batch, 3] kinds")
        if ((kind < 0) | (kind > 3) | (kind[:, :1] == 3)).any():
            raise ValueError("invalid kind or absent focal")
        hidden = (kind == 3) | self.ignore
        x = x.masked_fill(hidden[:, :, None, None], 0.0)
        kind = kind.masked_fill(hidden, 3)
        velocity = (x[:, 0] * self.slope[:, None]).sum(1)
        speed = torch.linalg.vector_norm(velocity, dim=1, keepdim=True)
        axis = torch.where(
            speed > 0.05, velocity / speed.clamp_min(0.05), self.classes[0, :2]
        )
        lateral = torch.stack((-axis[:, 1], axis[:, 0]), dim=1)
        basis = torch.stack((axis, lateral), dim=1)
        local = (x.flatten(1, 2) @ basis.transpose(1, 2)).reshape_as(x)
        motions = (local[:, :, 1:] - local[:, :, :-1]).flatten(2) / 2
        slopes = (local * self.slope[:, None]).sum(2) / 10
        features = torch.cat(
            (motions, slopes, local[:, :, -1] / 15, self.classes[kind]), dim=2
        )
        token = self.encoder(features.clamp(-10, 10))
        # Single-query self-attention, including the focal token to allow an empty scene.
        q, key, value = self.qkv(self.norm(token)).chunk(3, dim=-1)
        scores = (q[:, :1] * key).sum(-1) / WIDTH**0.5
        attention = scores.masked_fill(hidden, -torch.inf).softmax(1)
        pooled = token[:, 0] + self.mix((attention.unsqueeze(-1) * value).sum(1))
        latent = self.readout(pooled + self.ff(pooled))
        residual = _limit(self.head(latent).reshape(-1, 4, 2), 15.0)
        pred = _limit(velocity[:, None] + residual @ basis, 50.0) * self.time
        return (pred, latent) if return_latent else pred


def load_model(path, device="cpu"):
    """Restore only tensors and fixed metadata. Never dispatch arbitrary classes."""
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj["version"] != VERSION:
        raise ValueError("unknown scene checkpoint version")
    with torch.random.fork_rng(devices=[]):
        model = SceneNet(obj["arm"])
    model.load_state_dict(obj["state"])
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("nonfinite weights")
    return model.to(device).eval()
