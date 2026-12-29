"""Select a single backend for the whole comparison before fitting any model."""

import numpy as np
import torch
from . import engine


def _probe(device, split, task, config):
    """Exercise forward, backward, Adam and the inference path on throwaway zeros."""
    cfg = config | dict(device=device)
    model = engine._build(split, task, cfg)
    x = torch.zeros((2, *model.history), device=device)
    y = torch.zeros((2, split["y"].shape[1]), device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    engine._finite(engine._loss(task, model(x), y)).backward()
    optimizer.step()
    engine.predict(model, dict(x=np.zeros(tuple(x.shape), np.float32)), cfg)


def choose(requested, split, task, configs, log):
    choices = ("cuda", "mps", "cpu") if requested == "auto" else (requested,)
    unique = {c["width"]: c for _, c in configs}
    for device in choices:
        try:
            for config in unique.values():
                _probe(device, split, task, config)
        except (RuntimeError, NotImplementedError) as exc:
            log.append(dict(device=device, reason=str(exc)[:400]))
            if requested != "auto" or device == "cpu":
                raise
        else:
            log.append(dict(device=device, reason="passed"))
            return device
    raise RuntimeError("no usable device")
