"""Sample complete choice sets before constructing tensors. Coordinates stay private."""

from collections import Counter
import numpy as np

from . import records, motion_sources as source, motion_models as model

CHOICES = 62
FORECASTS = (36, 36, 140, 36)
SAMPLE_SEED = 2311


def _rows(stage, x, y, scene, fit):
    """All hard cases, guaranteed absences, close competitors, random fill."""
    rng = np.random.default_rng([SAMPLE_SEED, scene])
    hard = y["hard"] | (y["truth"] >= 4)
    if stage == "S2":
        eligible = np.isin(y["status"], [1, 4]) & (x["pool"] > 0)
        if fit:
            keep = eligible & hard
            absent = np.flatnonzero(eligible & (y["status"] == 1))
            keep[rng.permutation(absent)[:2]] = True
            rival = np.flatnonzero(
                eligible & ~hard & (y["status"] == 4) & (x["pool"] > 1)
            )
            close = x["distance"][rival, 1] - x["distance"][rival, 0]
            keep[rival[np.argsort(close, kind="stable")[:4]]] = True
            other = rng.permutation(np.flatnonzero(eligible & ~keep))
            keep[other[: max(0, CHOICES - int(keep.sum()))]] = True
            eligible = keep
        return np.nonzero(eligible[:, None] & (x["slot"] >= 0))

    known = y["known"]
    if not fit:
        rows = np.flatnonzero(known[:, 2])
        return rows, np.full(len(rows), 2)
    take = known & hard[:, None]
    for k, cap in enumerate(FORECASTS):
        pool = np.flatnonzero(known[:, k] & ~hard)
        take[rng.permutation(pool)[: max(0, cap - int(take[:, k].sum()))], k] = True
    return np.nonzero(take)


def _validate(x, y):
    returned = y["status"] == 4
    known = y["known"]
    if (
        not np.isin(y["status"], range(5)).all()
        or not np.array_equal(y["truth"] >= 0, returned)
        or np.any(returned & (y["truth"] >= x["pool"]))
        or np.any((y["hard"] | known.any(1)) & ~returned)
        or not np.array_equal(np.isfinite(y["future"]).all(2), known)
        or not np.isfinite(y["truth_xy"][returned]).all()
        or not np.array_equal(x["slot"] >= 0, x["pool"][:, None] > np.arange(4))
        or np.any((x["frame_us"] == -1) != (y["status"] == 0))
    ):
        raise ValueError("inconsistent contact or target masks")
    inside = np.flatnonzero(returned & (y["truth"] < 4))
    k = y["truth"][inside]
    if not np.array_equal(
        y["truth_slot"][inside], x["slot"][inside, k]
    ) or not np.array_equal(y["truth_xy"][inside], x["point"][inside, k]):
        raise ValueError("misaligned contact identity")


def example(stage, entry, x, y, fit):
    """Only histories, the contact, relative clock and requested horizon enter inputs."""
    scene = entry["scene"]
    rows, k = _rows(stage, x, y, scene, fit)
    if fit and len(rows) > 4096:
        raise ValueError("rare-case overflow beyond per-recording safety cap")
    if not len(rows):
        return None
    link = stage == "S2"
    point = x["point"][rows, k] if link else y["truth_xy"][rows]
    dt = x["frame_us"][rows] - x["start_us"][rows]
    seconds = None if link else np.array(model.HORIZONS)[k]
    h = x["history"][rows]
    features, velocity, basis = model.inputs(stage, h, point, dt, seconds)
    if link:
        target = (k == y["truth"][rows])[:, None]
    else:
        residual = y["future"][rows, k] - point - seconds[:, None] * velocity
        target = (basis @ residual[:, :, None])[:, :, 0]
    target = target.astype(np.float32)
    if not np.isfinite(target).all():
        raise ValueError("bad supervision")
    role = "fit" if fit else "tune"
    labels = np.array(entry["quality"]["kind_labels"])
    klass = labels[x["kind"][rows]]
    return dict(
        x=features,
        y=target,
        history=h,
        point=point,
        case=np.array([f"{role}/{scene}/{r}/{j}" for r, j in zip(rows, k)]),
        group=np.repeat(entry["group"], len(rows)),
        site=np.repeat(entry["site"], len(rows)),
        scene=x["scene"][rows],
        row=rows,
        column=k,
        actor=y["actor"][rows],
        kind=klass,
        status=y["status"][rows],
        hard=y["hard"][rows],
        broken=y["broken"][rows],
        truth=y["truth"][rows],
        frame_us=x["frame_us"][rows],
        start_us=x["start_us"][rows],
        issue=x["frame_us"][rows] // 1000,
        available=np.ones(len(rows), bool),
        known=np.ones(len(rows), bool),
        concept=np.linalg.norm(velocity, axis=1) >= 5,
        nuisance=klass != "Car",
    )


def _count(values):
    return {str(k): int(v) for k, v in Counter(values.tolist()).items()}


def support(split):
    """Distinguish starts from replicated candidate and horizon examples."""
    _, i = np.unique(split["scene"] * np.int64(2**32) + split["row"], return_index=True)
    status, hard = split["status"][i], split["hard"][i]
    return dict(
        distinct_feature_rows=len(set(a.tobytes() for a in split["x"])),
        cases=len(split["x"]),
        starts=len(i),
        hard=int(hard.sum()),
        ordinary=int(((status == 4) & ~hard).sum()),
        absent=int((status == 1).sum()),
        outside_four=int((split["truth"][i] >= 4).sum()),
        broken=int(split["broken"][i].sum()),
        actors=len(set(zip(split["scene"][i].tolist(), split["actor"][i].tolist()))),
        groups=len(np.unique(split["group"])),
        sites=len(np.unique(split["site"])),
        per_group=_count(split["group"]),
        per_class=_count(split["kind"]),
        per_column=_count(split["column"]),
        hard_per_column=_count(split["column"][split["hard"]]),
        known=len(split["x"]),
        unknown=0,
        known_unavailable=0,
        usable=len(split["x"]),
    )


def build(folder, role, digest):
    """One recording per side in memory, then only sampled fit examples."""
    records.check_hash(digest)
    sides = [source.recordings(folder, role, part, digest) for part in ("x", "y")]
    parts = {stage: [] for stage in model.TASK}
    audit = []
    totals = Counter()
    fit = role == "fit"
    for (entry, x), (other, y) in zip(*sides, strict=True):
        if entry != other:
            raise ValueError("changed index")
        if fit and not entry["site"] == entry["group"] == entry["key"].split("_")[0]:
            raise ValueError("incorrect fit group")
        if not fit and (
            entry["site"] not in tuple("34567")
            or not entry["group"].startswith("visit-")
        ):
            raise ValueError("incorrect tuning group")
        _validate(x, y)
        record = dict(
            scene=entry["scene"],
            key=entry["key"],
            group=entry["group"],
            site=entry["site"],
            raw=entry["counts"],
        )
        totals.update(entry["counts"])
        for stage, blocks in parts.items():
            block = example(stage, entry, x, y, fit)
            if block is not None:
                blocks.append(block)
            record[stage] = support(block) if block is not None else None
        audit.append(record)
    index = records.read(folder / "index.json")
    if (
        index["limit"] != 0
        or totals != index["totals"]
        or records.digest(folder / "index.json") != digest
    ):
        raise ValueError("incomplete input inventory")
    splits = {}
    for stage, blocks in parts.items():
        if not blocks:
            raise ValueError("empty motion data")
        splits[stage] = {
            k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]
        }
        if fit and set(splits[stage]["group"]) != set(source.DATABASES):
            raise ValueError("missing fit pool")
    return splits, dict(
        totals=dict(totals),
        manifest_sha256=index["manifest_sha256"],
        recordings=audit,
        synthetic=index.get("synthetic", False),
    )
