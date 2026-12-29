"""Supervised sequence baselines. The caller validates splits and pins checkpoint digests."""

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch import nn

from . import health, probes


def _device(config):
    name = config["device"]
    if name not in ("cpu", "cuda", "mps"):
        raise ValueError("device must be cpu, cuda or mps")
    if (name == "cuda" and not torch.cuda.is_available()) or (
        name == "mps" and not torch.backends.mps.is_available()
    ):
        raise RuntimeError(f"{name} unavailable")
    if name == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("disable MPS fallback before starting the process")
    return name


def _positive(n):
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("expected a positive integer")
    return n


class _Forecaster(nn.Module):
    """The last token sees the entire history available at this decision."""

    def __init__(self, steps, features, targets, task, config):
        super().__init__()
        self.history = steps, features
        self.task = task
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.blocks = nn.ModuleList()
        width = steps * features
        heads = 0
        if config["model"] == "transformer":
            width = _positive(config["width"])
            heads = _positive(config["heads"])
            if width % heads:
                raise ValueError("width must be divisible by heads")
            self.project = nn.Linear(features, width)
            self.position = nn.Parameter(torch.randn(steps, width) * 0.02)
            for _ in range(_positive(config["layers"])):
                self.blocks.append(
                    nn.TransformerEncoderLayer(
                        width, heads, 2 * width, dropout=0.0, batch_first=True
                    )
                )
        elif config["model"] != "linear":
            raise ValueError("unknown model")
        self.head = nn.Linear(width, targets)
        # Head count, task and input layout can change semantics without a shape error.
        self.register_buffer(
            "signature",
            torch.tensor([steps, features, targets, int(task == "binary"), heads]),
        )

    def forward(self, x, collect=None):
        x = (x - self.center) / self.scale
        if collect:
            collect("input", x.flatten(1))
        if self.blocks:
            x = self.project(x) + self.position
            if collect:
                collect("embedding", x[:, -1])
            for index, block in enumerate(self.blocks):
                x = block(x)
                if collect:
                    collect(f"block_{index}", x[:, -1])
            x = x[:, -1]
        else:
            x = x.flatten(1)
        out = self.head(x)
        if collect:
            collect("head", out)
        return out


def _build(split, task, config):
    if task not in ("regression", "binary") or (
        task == "binary" and split["y"].shape[1] != 1
    ):
        raise ValueError("invalid task or target width")
    seed = config["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative signed 64-bit integer")
    _positive(config["batch"])
    device = _device(config)
    # Initialization on CPU, local order generator, no stochastic forward layers.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _Forecaster(*split["x"].shape[1:], split["y"].shape[1], task, config)
    return model.to(device)


def _usable(split, limit=None):
    if limit and "group" in split:
        return health.sample(split, limit)
    rows = np.flatnonzero(split["known"] & split["available"])[:limit]
    if not len(rows):
        raise ValueError("no usable labels")
    return rows


def _finite(tensor):
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError("non-finite tensor")
    return tensor


def _loss(task, logits, y):
    if logits.shape != y.shape:
        raise ValueError("inconsistent target dimensions")
    if task == "binary":
        return nn.functional.binary_cross_entropy_with_logits(logits, y)
    return nn.functional.mse_loss(logits, y)


def _output(task, logits):
    return torch.sigmoid(logits) if task == "binary" else logits


def _batches(split, rows, config):
    batch = config["batch"]
    for i in range(0, len(rows), batch):
        idx = rows[i : i + batch]
        yield tuple(
            torch.from_numpy(split[key][idx]).to(config["device"]) for key in ("x", "y")
        )


def _groups(model):
    if model.blocks:
        yield "embedding", [model.position, *model.project.parameters()]
        for i, block in enumerate(model.blocks):
            yield f"block_{i}", list(block.parameters())
    yield "head", list(model.head.parameters())


def _snapshot(group):
    return torch.cat([p.detach().flatten() for p in group]).cpu().double()


def _train(model, optimizer, train, rows, config, progress):
    """Mean pre-step loss by case, pre-step gradients by batch, net update over epoch."""
    model.train()
    groups = dict(_groups(model))
    before = {key: _snapshot(group) for key, group in groups.items()}
    gradients = torch.zeros(len(groups), device=config["device"])
    start = perf_counter()
    total = 0.0
    for step, (x, y) in enumerate(_batches(train, rows, config), 1):
        progress["batch_started"] = step
        optimizer.zero_grad(set_to_none=True)
        loss = _finite(_loss(model.task, model(x), y))
        loss.backward()
        norms = []
        for group in groups.values():
            if any(p.grad is None for p in group):
                raise RuntimeError("missing gradient")
            norms.append(
                torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in group]))
            )
        gradients += _finite(torch.stack(norms))
        optimizer.step()
        progress["completed_batches"] += 1
        progress["examples"] += len(x)
        total += loss.item() * len(x)
    after = {key: _finite(_snapshot(group)) for key, group in groups.items()}
    elapsed = perf_counter() - start
    steps = math.ceil(len(rows) / config["batch"])
    update = {}
    for key, initial in before.items():
        scale = initial.norm().item()
        update[key] = (after[key] - initial).norm().item() / scale if scale else None
    return dict(
        train_loss=total / len(rows),
        train_cases=len(rows),
        steps=steps,
        batch=min(config["batch"], len(rows)),
        lr=optimizer.param_groups[0]["lr"],
        grad_norm=dict(zip(groups, (gradients / steps).tolist())),
        relative_update=update,
        train_cases_per_second=len(rows) / elapsed,
    )


@torch.no_grad()
def _validate(model, val, rows, config):
    model.eval()
    activations = {}

    def capture(key, tensor):
        values = _finite(tensor).cpu().double()
        activations[key] = dict(
            mean=values.mean().item(), std=values.std(correction=0).item()
        )

    total = 0.0
    start = perf_counter()
    for x, y in _batches(val, rows, config):
        total += len(x) * _finite(_loss(model.task, model(x), y)).item()
    elapsed = perf_counter() - start
    sample = rows[: min(config["batch"], 64)]
    model(torch.from_numpy(val["x"][sample]).to(config["device"]), capture)
    return dict(
        val_loss=total / len(rows),
        val_cases=len(rows),
        val_cases_per_second=len(rows) / elapsed,
        activation_cases=len(sample),
        activations=activations,
    )


def _publish(model, path):
    # Only complete checkpoints become visible. An existing epoch always wins.
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(dict(model.state_dict()), stream)
            stream.close()
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def fit(train, val, task, config, out, emit, *, before=None, progress=None):
    """Fit only known, available cases. Select earliest minimum validation loss."""
    out = Path(out)
    if not out.is_dir():
        raise NotADirectoryError(out)
    if any(out.glob("epoch-*.pt")):
        raise FileExistsError("output already contains checkpoints")
    model = _build(train, task, config)
    if (
        val["x"].shape[1:] != model.history
        or val["y"].shape[1:] != train["y"].shape[1:]
    ):
        raise ValueError("incompatible splits")
    lr = config["lr"]
    if isinstance(lr, bool) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("invalid learning rate")
    epochs = _positive(config["epochs"])
    rows, dev = _usable(train), _usable(val)
    x = train["x"][rows]
    center = x.mean((0, 1), dtype=np.float64)
    scale = x.std((0, 1), dtype=np.float64).clip(min=1e-6)
    model.center.copy_(torch.from_numpy(center.astype(np.float32)))
    model.scale.copy_(torch.from_numpy(scale.astype(np.float32)))
    del x
    _finite(model.center)
    _finite(model.scale)
    if before is not None:
        _publish(model, out / "initial.pt")
        before(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(config["seed"])
    common = dict(parameters=sum(p.numel() for p in model.parameters()))
    if task == "binary":
        common.update(
            train_positive=int(train["y"][rows].sum(dtype=np.int64)),
            val_positive=int(val["y"][dev].sum(dtype=np.int64)),
        )
    if progress is None:
        progress = {}
    progress.update(completed_batches=0, examples=0)
    best = math.inf
    for epoch in range(1, epochs + 1):
        log = dict(epoch=epoch, **common)
        progress.update(epoch=epoch, batch_started=0)
        log.update(
            _train(model, optimizer, train, rng.permutation(rows), config, progress)
        )
        log.update(_validate(model, val, dev, config))
        json.dumps(log, allow_nan=False)
        if log["val_loss"] < best:
            best, selected = log["val_loss"], epoch
        _publish(model, out / f"epoch-{epoch}.pt")
        emit(log)
    return selected


def restore(split, task, config, path):
    """Load a caller-verified state dict. Never unpickle an arbitrary model."""
    model = _build(split, task, config)
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("inconsistent checkpoint keys")
    for key, value in state.items():
        if (
            type(value) is not torch.Tensor
            or value.layout != torch.strided
            or value.shape != expected[key].shape
            or value.dtype != expected[key].dtype
        ):
            raise ValueError(f"invalid checkpoint tensor {key}")
        _finite(value)
    if (
        not torch.equal(state["signature"], model.signature.cpu())
        or (state["scale"] <= 0).any()
    ):
        raise ValueError("invalid checkpoint signature or scale")
    model.load_state_dict(state, strict=True)
    return model.eval()


@torch.no_grad()
def _forward(model, x, config, features=None):
    if x.shape[1:] != model.history or model.center.device.type != _device(config):
        raise ValueError("incompatible input or device")
    model.eval()
    batch = _positive(config["batch"])
    outputs = []

    def collect(name, tensor):
        features.setdefault(name, []).append(_finite(tensor).cpu().numpy())

    for i in range(0, len(x), batch):
        inputs = torch.as_tensor(
            np.ascontiguousarray(x[i : i + batch]), device=config["device"]
        )
        outputs.append(
            _finite(model(inputs, collect if features is not None else None)).cpu()
        )
    return torch.cat(outputs)


def predict(model, split, config):
    """Return all rows in source order. The scorer must retain the availability mask."""
    return _output(model.task, _forward(model, split["x"], config)).numpy()


def diagnose(model, train, val, task, config):
    """Development only. Sample the first 256 usable decisions per split."""
    if model.task != task:
        raise ValueError("task mismatch")
    fit_rows, dev = _usable(train, 256), _usable(val, 256)
    source, target = {}, {}
    _forward(model, train["x"][fit_rows], config, source)
    x = val["x"][dev]
    logits = _forward(model, x, config, target)
    y = torch.from_numpy(val["y"][dev])
    base = _finite(_loss(task, logits, y)).item()
    masks = dict(base_loss=base)
    outputs = {"base": _output(task, logits).numpy()}
    for index, name in enumerate(("target", "sham")):
        masked = x.copy()
        masked[:, :, index] = model.center[index].item()
        changed = _forward(model, masked, config)
        outputs[name] = _output(task, changed).numpy()
        shift = (_output(task, changed) - _output(task, logits)).abs().mean()
        masks[name] = dict(
            loss_delta=_finite(_loss(task, changed, y)).item() - base,
            mean_absolute_change=shift.item(),
        )
    masks["target_minus_sham"] = (
        masks["target"]["loss_delta"] - masks["sham"]["loss_delta"]
    )
    labels = {
        key: (train[key][fit_rows], val[key][dev]) for key in ("concept", "nuisance")
    }
    report = dict(
        train_cases=len(fit_rows),
        val_cases=len(dev),
        masking=masks,
        layers=probes.measure(source, target, labels, config["seed"]),
    )
    if "case" in val:
        report["interventions"] = []

        def loss(p, y):
            if task == "regression":
                return float(((p.astype(float) - y) ** 2).mean())
            q = p[0] if y[0] else 1 - float(p[0])
            return -math.log(max(1e-12, q))

        for j, i in enumerate(dev):
            row = dict(
                case=str(val["case"][i]),
                group=str(val["group"][i]),
                site=str(val["site"][i]),
                issue_ms=str(val["issue"][i]),
                truth=val["y"][i].tolist(),
            )
            for name, values in outputs.items():
                row[name] = dict(
                    value=values[j].tolist(), loss=loss(values[j], val["y"][i])
                )
            report["interventions"].append(row)
    json.dumps(report, allow_nan=False)
    return report
