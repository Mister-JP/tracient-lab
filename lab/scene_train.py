"""Single private fit on preselected scene arrays, with live append-only telemetry."""

import hashlib
import math
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import records
from .choice_net import ARMS as CHOICE_ARMS, VERSION as CHOICE_VERSION
from .choice_net import ChoiceNet, endpoint_distance_squared, top_path
from .scene_net import HORIZONS, SceneNet, VERSION

CHOICE_CLIP = 5.0


def _check(data):
    n = len(data["x"])
    schema = dict(
        x=(np.float32, 3, 6, 2),
        kind=(np.int64, 3),
        y=(np.float32, 4, 2),
        known=(np.bool_, 4),
        site=(np.int64,),
        scene=(np.int64,),
    )
    for name, (dtype, *tail) in schema.items():
        a = data[name]
        if not n or a.dtype != dtype or a.shape != (n, *tail):
            raise ValueError(f"bad {name} shape or dtype, or empty split")
    k = data["kind"]
    if (k < 0).any() or (k > 3).any() or (k[:, 0] == 3).any():
        raise ValueError("invalid kind or absent focal")
    if not data["known"][:, 2].all() or data["x"][:, 0, -1].any():
        raise ValueError("require known 3 s and a centered origin")
    for start in range(0, n, 65536):
        sl = slice(start, start + 65536)
        if (
            not np.isfinite(data["x"][sl]).all()
            or not np.isfinite(data["y"][sl][data["known"][sl]]).all()
        ):
            raise ValueError("nonfinite history or known label")
    return n


def _batches(n, batch_size, steps, seed):
    """Never drop a tail, even if a batch contains more than one traversal."""
    rng = np.random.default_rng(seed)
    cursor, traversal = n, -1
    for _ in range(steps):
        rows = np.empty(batch_size, np.int64)
        visits = np.empty_like(rows)
        filled = 0
        while filled < batch_size:
            if cursor == n:
                order = rng.permutation(n)
                cursor, traversal = 0, traversal + 1
            count = min(n - cursor, batch_size - filled)
            rows[filled : filled + count] = order[cursor : cursor + count]
            visits[filled : filled + count] = traversal
            cursor += count
            filled += count
        yield rows, visits


def _noise(row, visits, seed):
    """Counter-based draws indexed by full row and pass, independent of batch order."""
    # SplitMix64 finalizer on disjoint counters. Each row/pass receives 42
    # uniforms converted in pairs to 36 jitter and 6 persistent bias normals.
    start = (visits.astype(np.uint64) << 32) | row.astype(np.uint64)
    z = start[:, None] * np.uint64(42) + np.arange(42, dtype=np.uint64)
    z = (
        z * np.uint64(0x9E3779B97F4A7C15)
        + np.random.SeedSequence(seed).generate_state(1, dtype=np.uint64)[0]
    )
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    z ^= z >> 31
    u = ((z >> 12).astype(np.float64) + 0.5) * 2.0**-52
    r = np.sqrt(-2 * np.log(u[:, :21]))
    phase = 2 * np.pi * u[:, 21:]
    draws = np.concatenate((r * np.sin(phase), r * np.cos(phase)), axis=1).astype(
        np.float32
    )
    return 0.15 * draws[:, :36].reshape(-1, 3, 6, 2) + 0.30 * draws[:, 36:].reshape(
        -1, 3, 1, 2
    )


def _batch(data, idx, device, noise=None):
    x, kind, y, known = (data[k][idx] for k in ("x", "kind", "y", "known"))
    if noise is not None:
        origin = noise[:, 0, -1]
        x = np.where(
            (kind != 3)[:, :, None, None], x + noise - origin[:, None, None], 0.0
        )
        y = y - origin[:, None]
    y = np.where(known[:, :, None], y, 0.0)
    return tuple(torch.as_tensor(v, device=device) for v in (x, kind, y, known))


def _loss(pred, y, known):
    terms = F.smooth_l1_loss(pred, y, reduction="none").mean(-1).masked_fill(~known, 0)
    return terms.sum() / known.sum(), terms.sum(0)


def _choice_objective(model, x, kind, y):
    """Score only known three-second endpoints. _check requires them."""
    paths, logits, z = model._encode(x, kind)
    squared = endpoint_distance_squared(paths, y)
    target = squared.argmin(dim=1)
    ce = F.cross_entropy(logits, target)
    if model.arm == "choice_hit":
        # Each distinct endpoint inside 2 m earns a whole term. Retain rows
        # with no support in the mean. Duplicates are masked to -inf by the
        # bank, so select terms before summing rather than multiplying by zero.
        hits = (squared <= 4.0) & torch.isfinite(logits)
        terms = F.log_softmax(logits, dim=1).masked_fill(~hits, 0.0)
        loss = -terms.sum(1).mean()
    else:
        loss = ce
    probs = logits.detach().softmax(1)
    pred = top_path(paths, probs)
    return pred, z, loss, target, probs, ce.detach()


def _moving(x):
    v = (x[:, 0] * np.array([-5.0, -3.0, -1.0, 1.0, 3.0, 5.0])[:, None]).sum(1) / 7
    return np.linalg.norm(v, axis=1) >= 1


def _metrics(pred, valid, moving):
    known, site = valid["known"], valid["site"]
    residual = pred.astype(np.float64) - np.where(known[:, :, None], valid["y"], 0.0)
    error = np.linalg.norm(residual, axis=2)

    def summarize(mask):
        result = {}
        for j, h in enumerate(HORIZONS):
            ids = known[:, j] & mask
            e = error[ids, j]
            stats = dict(n=len(e), hit2=int((e <= 2).sum()), hit3=int((e <= 3).sum()))
            if len(e):
                stats.update(
                    mean_m=float(e.mean()),
                    p50_m=float(np.median(e)),
                    p95_m=float(np.quantile(e, 0.95)),
                    bias_m=residual[ids, j].mean(0).tolist(),
                    pred_std_m=pred[ids, j].astype(float).std(0).tolist(),
                )
            result[str(h)] = stats
        return result

    sites, scores = {}, []
    for s in np.unique(site):
        mask = site == s
        group = dict(
            all=summarize(mask),
            moving=summarize(mask & moving),
            stationary=summarize(mask & ~moving),
        )
        sites[str(s)] = group
        primary = group["moving"]["3"]
        if not primary["n"]:
            raise ValueError(f"no moving examples at validation site {s}")
        scores.append(primary["hit2"] / primary["n"])
    return dict(score=float(np.mean(scores)), sites=sites)


@torch.inference_mode()
def _validate(model, valid, moving, batch_size, device):
    model.eval()
    start = perf_counter()
    preds, losses = [], []
    choice = isinstance(model, ChoiceNet)
    if choice:
        objective = nll = brier = 0.0
        confusion = np.zeros((6, 6), dtype=np.int64)
    for i in range(0, len(valid["x"]), batch_size):
        x, k, y, mask = _batch(valid, slice(i, i + batch_size), device)
        if choice:
            pred, _, loss, target, p, ce = _choice_objective(model, x, k, y)
            objective += float(loss) * len(x)
            nll += float(ce) * len(x)
            truth = target.cpu().numpy()
            probs = p.cpu().numpy()
            np.add.at(confusion, (truth, probs.argmax(1)), 1)
            brier += float(np.square(probs - np.eye(6)[truth]).sum())
        else:
            pred = model(x, k)
        preds.append(pred.cpu().numpy())
        losses.append(_loss(pred, y, mask)[1].cpu().numpy())
    pred = np.concatenate(preds)
    if not np.isfinite(pred).all() or not np.isfinite(losses).all():
        raise FloatingPointError("nonfinite validation")
    totals = np.sum(losses, axis=0, dtype=float)
    counts = valid["known"].sum(0)
    result = dict(
        seconds_forward_and_loss=perf_counter() - start,
        loss=float(totals.sum() / counts.sum()),
        by_horizon=_means(totals, counts),
        **_metrics(pred, valid, moving),
    )
    if choice:
        if not all(map(math.isfinite, (objective, nll, brier))):
            raise FloatingPointError("nonfinite choice validation")
        result.update(
            smooth_l1=result["loss"],
            loss=objective / len(pred),
            nearest_ce=nll / len(pred),
            brier=brier / len(pred),
            nearest_by_selected=confusion.tolist(),
        )
    return result


def _means(values, counts):
    return [float(v / c) if c else None for v, c in zip(values, counts, strict=True)]


def _memory(device):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    values = dict(
        peak_process_rss_bytes=rss if sys.platform == "darwin" else rss * 1024
    )
    if torch.device(device).type == "mps":
        values.update(
            mps_allocated_bytes=torch.mps.current_allocated_memory(),
            mps_driver_bytes=torch.mps.driver_allocated_memory(),
        )
    return values


def _counts(values):
    return {
        str(k): int(n)
        for k, n in zip(*np.unique(values, return_counts=True), strict=True)
    }


def _step(model, optimizer, batch, step, steps):
    warm = max(1, round(steps * 0.05))
    scale = (
        step / warm
        if step <= warm
        else 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (steps - warm))
    )
    lr = 0.0015 * scale
    optimizer.param_groups[0]["lr"] = lr
    x, k, y, mask = batch
    model.train()
    optimizer.zero_grad(set_to_none=True)
    choice = isinstance(model, ChoiceNet)
    if choice:
        pred, z, loss, target, probs, ce = _choice_objective(model, x, k, y)
        _, sums = _loss(pred, y, mask)
    else:
        pred, z = model(x, k, return_latent=True)
        loss, sums = _loss(pred, y, mask)
    loss.backward()
    params = dict(model.named_parameters())
    missing = [name for name, p in params.items() if p.grad is None]
    if missing:
        raise RuntimeError(f"missing gradients {missing}")
    # One transfer for all pre-clip gradients; keep the log outside autograd.
    before = torch.nn.utils.parameters_to_vector([p.detach() for p in params.values()])
    grads = torch.nn.utils.parameters_to_vector([p.grad for p in params.values()])
    limit = CHOICE_CLIP if choice else 1.0
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=limit, error_if_nonfinite=True
    )
    optimizer.step()
    after = torch.nn.utils.parameters_to_vector([p.detach() for p in params.values()])
    moments = torch.cat(
        [
            state[key].flatten()
            for state in optimizer.state.values()
            for key in ("exp_avg", "exp_avg_sq")
        ]
    )
    with torch.no_grad():
        report = torch.stack(
            [
                loss,
                grad_norm,
                z.mean(),
                z.std(unbiased=False),
                z.std(0, unbiased=False).mean(),
                z.abs().max(),
                pred[:, 2].std(0, unbiased=False).mean(),
                moments.abs().max(),
                *sums.unbind(),
            ]
        )
        info = report.cpu().numpy()
    packed = torch.stack([before, grads, after - before]).cpu().numpy()
    if not np.isfinite(packed).all() or not np.isfinite(info).all():
        raise FloatingPointError("nonfinite training state")
    layers, offset = {}, 0
    squared = np.square(packed, dtype=np.float64)
    for name, p in params.items():
        layer = name.rsplit(".", 1)[0]
        layers.setdefault(layer, np.zeros(3))
        layers[layer] += squared[:, offset : offset + p.numel()].sum(1)
        offset += p.numel()
    stats = {}
    for name, values in layers.items():
        w, g, delta = map(float, np.sqrt(values))
        stats[name] = dict(
            weight=w, gradient=g, update=delta, ratio=delta / w if w else None
        )
    loss, grad, mean, std, spread, peak, pred_std, moment_max, *sums = info.tolist()
    result = dict(
        lr=lr,
        loss=loss,
        loss_sums=sums,
        grad_norm=grad,
        clipped=grad > limit,
        layers=stats,
        missing_gradients=missing,
        skipped=False,
        latent_mean=mean,
        latent_std=std,
        latent_abs_max=peak,
        latent_mean_dim_std=spread,
        pred_3s_mean_dim_std_m=pred_std,
        adam_abs_max=moment_max,
    )
    if choice:
        truth = target.cpu().numpy()
        scores = probs.cpu().numpy()
        brier = float(np.square(scores - np.eye(6)[truth]).sum(1).mean())
        if not math.isfinite(float(ce)) or not math.isfinite(brier):
            raise FloatingPointError("nonfinite nearest-class diagnostics")
        result.update(
            nearest_ce=float(ce),
            brier=brier,
            nearest_counts=_counts(truth),
            selected_counts=_counts(scores.argmax(1)),
        )
    return result


def _checkpoint(out, model, name, step, epoch, seed):
    path = out / f"{name}.pt"
    temp = out / f".{name}.tmp"
    torch.save(
        dict(
            version=CHOICE_VERSION if isinstance(model, ChoiceNet) else VERSION,
            arm=model.arm,
            seed=seed,
            epoch=epoch,
            step=step,
            state={k: v.detach().cpu() for k, v in model.state_dict().items()},
        ),
        temp,
    )
    temp.replace(path)


def fit(train, valid, arm, seed, out, device, *, steps=1500, batch_size=2048, epochs=6):
    """One matched-compute trial. The caller chooses the device and train membership."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("use a fresh output directory")
    clock, step, epoch = perf_counter(), 0, 0
    choice = arm in CHOICE_ARMS
    config = dict(
        arm=arm,
        seed=seed,
        device=str(device),
        steps=steps,
        batch_size=batch_size,
        epochs=epochs,
        version=CHOICE_VERSION if choice else VERSION,
    )
    if choice:
        hit = arm == "choice_hit"
        config.update(
            objective="distinct_2m_3s_summed_cross_entropy"
            if hit
            else "nearest_3s_cross_entropy",
            softmax="normalized_hit_weights" if hit else "nearest_class_probabilities",
            brier_target="nearest_3s_class",
            by_horizon_metric="top_path_smooth_l1",
            max_grad_norm=CHOICE_CLIP,
            cpu_threads=torch.get_num_threads(),
        )
    with (out / "config.json").open("x") as file:
        file.write(records.encode(config))
    try:
        n, nv = _check(train), _check(valid)
        if np.intersect1d(train["site"], valid["site"]).size:
            raise ValueError("training and validation sites overlap")
        if not (
            1 <= epochs <= steps
            and 0 < batch_size
            and n <= steps * batch_size < 2**26 * n
        ):
            raise ValueError("invalid budget or incomplete first traversal")
        if arm == "small" and "row" not in train:
            raise ValueError("small arm requires full row numbers")
        row = train["row"] if "row" in train else np.arange(n, dtype=np.int64)
        if (
            row.shape != (n,)
            or row.dtype != np.int64
            or row.min() < 0
            or row.max() >= 2**32
            or len(np.unique(row)) != n
        ):
            raise ValueError("invalid full row numbers")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = (ChoiceNet(arm) if choice else SceneNet(arm)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
        moving = _moving(valid["x"])
        bounds = [steps * e // epochs for e in range(1, epochs + 1)]
        _checkpoint(out, model, "initial", 0, 0, seed)
        best, clips, peak_allocated, peak_driver = -1.0, 0, 0, 0
        best_step = best_epoch = 0
        elapsed = 0.0
        with (
            (out / "steps.jsonl").open("x", buffering=1) as journal,
            (out / "validation.jsonl").open("x", buffering=1) as curve,
        ):

            def validate():
                val = _validate(model, valid, moving, batch_size, device)
                curve.write(records.encode(dict(epoch=epoch, step=step, **val)) + "\n")
                return val["score"]

            validate()
            epoch = 1
            for step, (idx, visits) in enumerate(
                _batches(n, batch_size, steps, seed), 1
            ):
                start = perf_counter()
                current = row[idx]
                noise = (
                    None if choice or arm == "clean" else _noise(current, visits, seed)
                )
                batch = _batch(train, idx, device, noise)
                health = _step(model, optimizer, batch, step, steps)
                seconds = perf_counter() - start
                elapsed += seconds
                clips += int(health["clipped"])
                seen = step * batch_size
                frequencies = train["known"][idx].sum(0)
                mem = _memory(device)
                peak_allocated = max(peak_allocated, mem.get("mps_allocated_bytes", 0))
                peak_driver = max(peak_driver, mem.get("mps_driver_bytes", 0))
                log = dict(
                    epoch=epoch,
                    step=step,
                    seconds=seconds,
                    examples_per_s=batch_size / seconds,
                    batch_size=batch_size,
                    seen=seen,
                    unique=min(n, seen),
                    repeats=max(0, seen - n),
                    row_sha256=hashlib.sha256(current.tobytes()).hexdigest(),
                    site_counts=_counts(train["site"][idx]),
                    class_counts=_counts(train["kind"][idx, 0]),
                    scene_count=len(np.unique(train["scene"][idx])),
                    known_counts=frequencies.tolist(),
                    by_horizon=_means(health["loss_sums"], frequencies),
                    clip_fraction=clips / step,
                    **health,
                    **mem,
                )
                journal.write(records.encode(log) + "\n")
                if step == bounds[epoch - 1]:
                    score = validate()
                    if epoch == 1:
                        _checkpoint(out, model, "early", step, epoch, seed)
                    if score > best:
                        best, best_step, best_epoch = score, step, epoch
                        _checkpoint(out, model, "best", step, epoch, seed)
                    if epoch < epochs:
                        epoch += 1
        _checkpoint(out, model, "final", step, epoch, seed)
        summary = dict(
            **config,
            train_rows=n,
            valid_rows=nv,
            parameters=sum(p.numel() for p in model.parameters()),
            train_scenes=len(np.unique(train["scene"])),
            valid_scenes=len(np.unique(valid["scene"])),
            best_score=best,
            best_step=best_step,
            best_epoch=best_epoch,
            final_score=score,
            seen=seen,
            repeats=seen - n,
            clip_fraction=clips / steps,
            wall_s=perf_counter() - clock,
            step_s=elapsed,
            examples_per_s=seen / elapsed,
            **_memory(device),
        )
        if torch.device(device).type == "mps":
            summary.update(
                sampled_peak_mps_allocated_bytes=peak_allocated,
                sampled_peak_mps_driver_bytes=peak_driver,
            )
        records.save(out / "summary.json", records.encode(summary))
        return summary
    except BaseException as exc:
        records.save(
            out / "failure.json",
            records.encode(
                dict(
                    step=step,
                    epoch=epoch,
                    error=type(exc).__name__,
                    reason=str(exc),
                    wall_s=perf_counter() - clock,
                )
            ),
        )
        raise
