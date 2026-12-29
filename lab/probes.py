"""Frozen linear probes and centred validation spectra for bounded diagnostic samples."""

import numpy as np


def _spectrum(x):
    centered = x - x.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    positive = singular[singular > 0]
    rank = None
    if positive.size:
        p = positive / positive.sum()
        rank = float(np.exp(-p @ np.log(p)))
    return dict(
        singular_values=singular.tolist(),
        mean_variance=float(np.mean(centered**2)),
        effective_rank=rank,
        maximum_rank=min(len(x) - 1, x.shape[1]),
    )


def measure(source, target, labels, seed):
    """Least-squares ridge with a free intercept and one shared training shuffle.

    Use the smaller sample-space solve for wide layers. No centring or fitting
    statistic in the readout depends on validation inputs or labels.
    """
    n = len(labels["concept"][0])
    order = np.random.default_rng(seed).permutation(n)
    y = np.column_stack([pair[0] for pair in labels.values()]).astype(np.float64)
    y = np.column_stack([y, y[order]])
    bias = y.mean(axis=0)
    result = {}
    for key in source:
        fit = np.concatenate(source[key]).astype(np.float64)
        dev = np.concatenate(target[key]).astype(np.float64)
        stats = _spectrum(dev)
        center = fit.mean(axis=0)
        x = fit - center
        # Solve once for both concept and nuisance, including both controls.
        if n < x.shape[1]:
            weights = x.T @ np.linalg.solve(x @ x.T + np.eye(n), y - bias)
        else:
            weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - bias))
        scores = (dev - center) @ weights + bias
        if not np.isfinite(scores).all():
            raise FloatingPointError("non-finite probe score")
        calls = scores >= 0.5
        for i, (name, (train, val)) in enumerate(labels.items()):
            supported = np.unique(train).size == 2 and np.unique(val).size == 2
            stats[name] = dict(
                train_positive=int(train.sum()),
                val_positive=int(val.sum()),
                accuracy=float(np.mean(calls[:, i] == val)) if supported else None,
                shuffled_accuracy=float(np.mean(calls[:, i + len(labels)] == val))
                if supported
                else None,
            )
        result[key] = stats
    return result
