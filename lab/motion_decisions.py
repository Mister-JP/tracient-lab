"""Anonymous four-slot inference. No label, actor, outcome or prior-score interface."""

from itertools import product
import numpy as np
from . import association as a, engine, motion_models as m

FIXED = "mixture_joint"
CEILING = "correct_input"
METHODS = ("independent", "joint")
CONTROLS = ("gate", "motion", "mixture")
STEPS = np.asarray(m.HORIZONS)[None, :, None]


def arm(stage, width, seed):
    return f"{stage.lower()}w{width}s{seed}"


def groups(x, columns):
    by_key = {}
    for i, key in enumerate(zip(*(x[k] for k in columns), strict=True)):
        if x["frame_us"][i] >= 0:
            by_key.setdefault(key, []).append(i)
    return [np.asarray(v) for v in by_key.values()]


def pair_indices(x):
    """One unordered pair per simultaneous observation, across all classes."""
    pairs = []
    for rows in groups(x, ("scene", "start_us", "frame_us")):
        if len(rows) < 2:
            continue
        r, c = np.triu_indices(len(rows), 1)
        i, j = rows[r], rows[c]
        keep = np.linalg.norm(x["history"][i, -1] - x["history"][j, -1], axis=1) <= 25
        pairs.append(np.column_stack([i[keep], j[keep]]))
    return np.concatenate(pairs) if pairs else np.empty((0, 2), int)


def allocate(x, rosters, score):
    """Solve only groups where competing claims or near-ties can change the answer."""
    slot = x["slot"]
    valid = slot >= 0
    if score.shape != valid.shape or not np.isfinite(score[valid]).all():
        raise ValueError("invalid utility")
    use = np.where(valid, score, -np.inf)
    row = np.arange(len(use))
    winner = use.argmax(1)
    top = use[row, winner]
    ties = np.isfinite(top) & ((use == top[:, None]).sum(1) > 1)
    active = top >= 0
    choice = np.where(active & ~ties, winner, -1).astype(np.int8)
    joint = choice.copy()
    ambiguous = np.zeros_like(ties)
    close = active & ((use >= np.maximum(0, top[:, None] - 1e-12)).sum(1) > 1)
    picks = slot[row, winner]
    for rows in rosters:
        contenders = picks[rows[active[rows]]]
        if not close[rows].any() and len(set(contenders)) == len(contenders):
            continue
        chosen, tied = a.assign(slot[rows], use[rows])
        joint[rows], ambiguous[rows] = chosen[:, 1], tied[:, 1]
    return (choice, ties), (joint, ambiguous)


def contact(x, choice):
    if choice.shape != (len(x["point"]),) or np.any((choice < -1) | (choice >= a.K)):
        raise ValueError("invalid rank")
    point = x["point"][np.arange(len(choice)), choice].copy()
    point[choice < 0] = np.nan
    if not np.isfinite(point[choice >= 0]).all():
        raise ValueError("padded decision")
    return point


def controls(x, point):
    dt = np.where(x["frame_us"] < 0, 1, x["frame_us"] - x["start_us"])
    gap = (point - x["history"][:, -1]) / (dt[:, None] / a.SECOND)
    return dict(
        incoming=point[:, None] + STEPS * x["velocity"][:, None],
        gap=point[:, None] + STEPS * gap[:, None],
    )


def classifier(x):
    """Cache candidate geometry across all S2 weights."""
    rows, cols = np.nonzero(x["slot"] >= 0)
    h, dt = m._observation(x, rows)
    features, _, _ = m.inputs("S2", h, x["point"][rows, cols], dt)
    duplicate = (x["point"][:, 1:] == x["point"][:, :-1]).all(2)

    def evaluate(model):
        p = np.full(x["slot"].shape, np.nan)
        if len(rows):
            p[rows, cols] = engine.predict(model.net, dict(x=features), model.config)[
                :, 0
            ]
        if np.any((p < 0) | (p > 1)) or np.any(duplicate & (p[:, 1:] != p[:, :-1])):
            raise ValueError("invalid or inconsistent coincident-point probabilities")
        return p

    return evaluate


def regressor(x, point):
    """Same as motion_models.forecast, caching inputs on a fixed assignment."""
    rows = np.flatnonzero(np.isfinite(point).all(1))
    repeated = np.repeat(rows, len(m.HORIZONS))
    seconds = np.tile(m.HORIZONS, len(rows))
    h, dt = m._observation(x, repeated)
    features, v, basis = m.inputs("S6", h, point[repeated], dt, seconds)
    straight = point[repeated] + seconds[:, None] * v

    def evaluate(model):
        output = np.full((len(point), len(m.HORIZONS), 2), np.nan)
        if len(rows):
            local = engine.predict(model.net, dict(x=features), model.config)
            xy = straight + (local[:, None, :] @ basis)[:, 0]
            output[rows] = xy.reshape(-1, len(m.HORIZONS), 2)
        return output

    return evaluate


def predict(x, load, selected, widths, seeds, progress):
    """Chosen S2 and S6 pair by seed only. All S6 widths see the fixed joint mixture."""
    edges = dict(pairs=pair_indices(x))
    rosters = groups(x, ("scene", "frame_us", "kind"))

    def decide(name, score):
        for mode, (choice, tie) in zip(
            METHODS, allocate(x, rosters, score), strict=True
        ):
            key = f"{name}_{mode}"
            edges["choice_" + key] = choice
            edges["tie_" + key] = tie

    dt = np.where(x["frame_us"] >= 0, x["frame_us"] - x["start_us"], 0)
    motion, mix = a.motion_scores(x["history"], x["point"], dt / a.SECOND)
    for name, score in zip(CONTROLS, (2 - x["distance"], motion, mix), strict=True):
        edges["utility_" + name] = np.where(x["slot"] >= 0, score, -np.inf)
        decide(name, score)

    classify = classifier(x)
    for width, seed in product(widths, seeds):
        name = arm("S2", width, seed)
        p = classify(load("S2", width, seed))
        edges["prob_" + name] = p
        # Eligibility p >= 0.5. Net log odds relative to a neutral no-link.
        clipped = np.clip(p, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        decide(name, np.log(clipped) - np.log1p(-clipped))
        progress(name)
    del classify

    contacts, predictions = {}, {}
    for name in (*CONTROLS, *(arm("S2", selected["S2"], seed) for seed in seeds)):
        for mode in METHODS:
            key = f"{name}_{mode}"
            point = contacts[key] = contact(x, edges["choice_" + key])
            for rule, pred in controls(x, point).items():
                predictions[f"{key}__{rule}"] = pred

    # Reuse the same predictions exactly whenever two methods supply the same point.
    base = contacts[FIXED]
    fixed_forecast = regressor(x, base)
    for width, seed in product(widths, seeds):
        model = load("S6", width, seed)
        name = arm("S6", width, seed)
        fixed = predictions[f"{FIXED}__{name}"] = fixed_forecast(model)
        if width == selected["S6"]:
            link = arm("S2", selected["S2"], seed)
            for key in (
                "gate_joint",
                "motion_joint",
                f"{link}_independent",
                f"{link}_joint",
            ):
                point = contacts[key]
                changed = np.flatnonzero(
                    np.isfinite(point).all(1) & (point != base).any(1)
                )
                output = fixed.copy()
                output[np.isnan(point).all(1)] = np.nan
                if len(changed):
                    part = {
                        k: x[k][changed] for k in ("history", "frame_us", "start_us")
                    }
                    output[changed] = m.forecast(model, part, point[changed])
                predictions[f"{key}__{name}"] = output
        progress(name)
    return edges, predictions
