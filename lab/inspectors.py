"""Small development-only checks. Never read test examples here."""

import time
import sys
import numpy as np
import torch
from . import engine


def _gram(x):
    x = x.astype(np.float64)
    x = x - x.mean(0)
    matrix = x @ x.T
    norm = np.linalg.norm(matrix)
    return matrix / norm if norm else None


def snapshot(model, train, val, task, config, reference):
    """Fixed development rows. Linear CKA compares the same rows to an earlier epoch."""
    result = engine.diagnose(model, train, val, task, config)
    tr, dev = engine._usable(train, 256), engine._usable(val, 256)
    layers = {}
    engine._forward(model, val["x"][dev], config, layers)
    grams = {}
    for layer, blocks in layers.items():
        z = np.concatenate(blocks)
        grams[layer] = _gram(z)
        prior = reference.get(layer)
        result["layers"][layer]["cka_to_initial"] = (
            float((prior * grams[layer]).sum())
            if prior is not None and grams[layer] is not None
            else None
        )
    # Train and validation are already group-disjoint. Audit nearest train neighbours.
    source = {}
    engine._forward(model, train["x"][tr], config, source)
    key = f"block_{len(model.blocks) - 1}" if model.blocks else "input"
    result["neighbour_layer"] = key
    left = np.concatenate(layers[key]).astype(float)
    right = np.concatenate(source[key]).astype(float)
    distances = (left**2).sum(1)[:, None] + (right**2).sum(1) - 2 * left @ right.T
    result["neighbours"] = [
        dict(case=str(val["case"][dev[i]]), nearest=str(train["case"][tr[j]]))
        for i, j in enumerate(distances.argmin(axis=1))
    ]
    result["probe_train_ids"] = train["case"][tr].tolist()
    for pair, row in zip(result["neighbours"], result["interventions"]):
        row["nearest"] = pair["nearest"]
    return result, grams


def runtime(model, split, config):
    """Warm single-item host-to-host inference, inclusive of output transfer."""
    indices = np.flatnonzero(split["available"])[:32]

    def infer(i):
        return engine.predict(model, dict(x=split["x"][i : i + 1]), config)

    infer(indices[0])
    samples = []
    for i in indices:
        start = time.perf_counter_ns()
        infer(i)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    result = dict(
        samples_ms=samples,
        p50_p95_p99_ms=np.percentile(samples, [50, 95, 99]).tolist(),
        weight_bytes=sum(
            x.numel() * x.element_size() for x in model.state_dict().values()
        ),
    )
    if sys.platform in ("linux", "darwin"):
        import resource

        result["process_peak_rss_bytes"] = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    if config["device"] == "cuda":
        result.update(
            cuda_device=torch.cuda.get_device_name(),
            cuda_peak_bytes=torch.cuda.max_memory_allocated(),
        )
    if config["device"] == "mps":
        result["mps_current_bytes"] = torch.mps.current_allocated_memory()
    return result
