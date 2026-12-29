"""Bind the recipe to the inputs, environment and written study before fitting."""

from .data import group_count
from . import health, records as r

STAGES = tuple(f"S{i}" for i in range(1, 8))
ROLES = ("methods", "failure", "reproduction")


def task(spec):
    return "binary" if spec["tolerance_m"] is None else "regression"


def _require(condition, label):
    if not condition:
        raise ValueError(f"invalid {label}")


def validate(spec):
    _require(
        isinstance(spec, dict)
        and set(spec)
        == set(
            "stage title tolerance_m widths heads layers seeds draws fractions epochs batch lr device max_train_examples".split()
        ),
        "recipe keys",
    )
    _require(
        spec["stage"] in STAGES and spec["device"] in ("auto", "cpu", "mps", "cuda"),
        "stage or device",
    )
    _require(
        isinstance(spec["title"], str) and 0 < len(spec["title"].strip()) <= 160,
        "title",
    )
    for k, cap in dict(
        batch=256, layers=6, heads=16, epochs=1000, max_train_examples=10000000
    ).items():
        _require(type(spec[k]) is int and 1 <= spec[k] <= cap, k)
    for k in ("widths", "fractions", "seeds", "draws"):
        items = spec[k]
        _require(
            isinstance(items, list)
            and 0 < len(items) <= 12
            and all(type(x) in (float, int) for x in items)
            and sorted(set(items)) == items,
            k,
        )
    _require(
        all(
            type(w) is int and 1 <= w <= 256 and w % spec["heads"] == 0
            for w in spec["widths"]
        ),
        "widths",
    )
    _require(
        all(type(s) is int and 0 <= s < 2**63 for s in spec["seeds"] + spec["draws"]),
        "seeds",
    )
    _require(
        len({s % 2**32 for s in spec["seeds"]}) == len(spec["seeds"]),
        "distinct initialization seeds",
    )
    _require(
        0 < spec["fractions"][0] and spec["fractions"][-1] == 1,
        "fractions including full data",
    )
    _require(type(spec["lr"]) in (int, float) and 0 < spec["lr"] <= 1, "lr")
    t = spec["tolerance_m"]
    _require(
        t is None or (type(t) in (int, float) and 0 < t < 1e6), "distance tolerance"
    )
    arms = (
        (1 + len(spec["widths"]))
        * len(spec["seeds"])
        * (1 + (len(spec["fractions"]) - 1) * len(spec["draws"]))
    )
    _require(arms <= 128 and arms * spec["epochs"] <= 4096, "matrix size")


def freeze(spec, inputs, test_hash, protocol, synthetic=False):
    validate(spec)
    r.check_hash(test_hash)
    _require(isinstance(protocol, str) and bool(protocol.strip()), "protocol")
    criteria = (
        health.illustrative(task(spec))
        if synthetic
        else r.read(inputs / "criteria.json")
    )
    health.validate(criteria, task(spec))
    hashes = {k: r.digest(inputs / (k + ".npz")) for k in ("train", "val", "transfer")}
    hashes["test"] = test_hash
    _require(len(set(hashes.values())) == 4, "split hashes")
    return dict(
        schema=2,
        criteria=criteria,
        recipe=spec,
        inputs=hashes,
        protocol=protocol,
        source=r.fingerprint(),
        environment=r.environment(),
        synthetic=synthetic,
    )


def approve(plan, receipt):
    """Record attestations, never infer consent from a file hash or a score."""
    _require(plan.get("synthetic") is False and plan["schema"] == 2, "study type")
    _require(
        receipt["plan"] == r.sha(plan)
        and receipt["authorized"] is True
        and receipt["rights"] is True,
        "permission or plan",
    )
    _require(set(receipt["reviews"]) == set(ROLES), "review seats")
    names = [receipt["author"]]
    for role in ROLES:
        item = receipt["reviews"][role]
        _require(
            item["vote"] == "APPROVE" and item["plan"] == receipt["plan"], "review"
        )
        r.check_hash(item["evidence"])
        names.append(item["reviewer"])
    _require(
        all(isinstance(x, str) and x.strip() for x in names)
        and len({x.strip().casefold() for x in names}) == 4,
        "independent reviewers",
    )
    _require(
        len({x["evidence"] for x in receipt["reviews"].values()}) == 3,
        "distinct evidence",
    )


def check(plan):
    validate(plan["recipe"])
    health.validate(plan["criteria"], task(plan["recipe"]))
    _require(
        plan["source"] == r.fingerprint() and plan["environment"] == r.environment(),
        "source or environment",
    )
    _require(
        set(plan["inputs"]) == set(health.ROLES)
        and len(set(plan["inputs"].values())) == 4,
        "split roles",
    )
    for h in plan["inputs"].values():
        r.check_hash(h)
    _require(isinstance(plan["protocol"], str) and plan["protocol"].strip(), "protocol")


def matrix(spec, groups):
    """For each seed use the same nested groups for all models. Prefer full data when rounded counts match."""
    counts = {group_count(groups, f): f for f in spec["fractions"]}
    config = {
        k: spec[k] for k in ("device", "batch", "layers", "heads", "epochs", "lr")
    }
    for fraction in counts.values():
        for draw in spec["draws"][:1] if fraction == 1 else spec["draws"]:
            for seed in spec["seeds"]:
                for w in [0, *spec["widths"]]:
                    yield (
                        fraction,
                        dict(
                            config,
                            seed=seed,
                            draw=draw,
                            width=w,
                            model="transformer" if w else "linear",
                        ),
                    )


def bounds(split):
    n, t, f = split["x"].shape
    _require(
        n <= 50000
        and t <= 128
        and f <= 512
        and t * f <= 4096
        and split["y"].shape[1] <= 16,
        "in-memory lab dimensions",
    )
    _require(len(set(split["site"])) <= 100, "site count for local reporting")
