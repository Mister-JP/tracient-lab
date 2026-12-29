"""Private OpenDD fit and R-LiViT tune rosters. No model, predictions or scoring."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from decimal import Decimal
from pathlib import Path
import random
import re
import sqlite3
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from . import association, records

DATABASES = tuple(f"rdb{i}" for i in range(1, 8))
SEQUENCES = tuple(f"{i:04d}" for i in range(59, 150))
MAPPING = "combined/rgb_to_lidar_sequence_mapping.csv"
GAPS = {"fit": 33_367, "tune": 350_000}
CLASSES = {
    "fit": {
        "Car",
        "Pedestrian",
        "Medium Vehicle",
        "Heavy Vehicle",
        "Motorcycle",
        "Bicycle",
        "Bus",
        "Trailer",
    },
    "tune": {
        "Car",
        "Pedestrian",
        "Motorcycle",
        "Cyclist",
        "Tramway",
        "Bus",
        "Truck",
        "Tricycle",
    },
}


def sources(manifest, role):
    """Check the whole receipt's membership before opening any member."""
    receipt = records.read(manifest)
    if role == "fit":
        expected = {f"{db}.sqlite" for db in DATABASES}
    elif role == "tune":
        expected = {"sequences.xml", MAPPING} | {
            f"{folder}/{key}.txt"
            for key in SEQUENCES
            for folder in ("labels", "timestamps")
        }
    else:
        raise ValueError("invalid role")
    paths = [Path(p) for p in receipt]
    if not paths or any(p.is_absolute() or ".." in p.parts for p in paths):
        raise ValueError("expected project-relative receipt")
    root = min(paths, key=lambda p: len(p.parts)).parent
    if set(receipt) != {str(root / name) for name in expected}:
        raise ValueError("unexpected members for role")
    for p in paths:
        if (
            p.resolve() != p.absolute()
            or not p.is_file()
            or records.digest(p) != receipt[str(p)]
        ):
            raise ValueError(f"invalid receipt member {p.name}")
    return root


def database(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    return db


def tables(db, site, seed, limit):
    names = (
        row[0]
        for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    )
    return select_tables(names, site, seed, limit)


def select_tables(names, site, seed, limit):
    names = sorted(names)
    if (
        site not in DATABASES
        or not names
        or limit < 0
        or len(set(names)) != len(names)
        or any(not re.fullmatch(site + r"_[0-9]+", name) for name in names)
    ):
        raise ValueError("unexpected recording table")
    random.Random(f"{seed}/{site}").shuffle(names)
    return names, names[: limit or None]


def fit_rows(db, key):
    if not re.fullmatch(r"rdb[1-7]_[0-9]+", key):
        raise ValueError("unexpected recording key")
    df = pd.read_sql_query(
        f"SELECT TIMESTAMP AS t, OBJID AS actor, CLASS AS kind, UTM_X AS x, UTM_Y AS y, "
        f'CAST(TRAILER_ID AS TEXT) AS trailer FROM "{key}" ORDER BY ID',
        db,
    )
    # SQLite declares integer affinity but stores fractional seconds as REAL.
    seconds = df.t.to_numpy()
    if (
        seconds.dtype.kind not in "if"
        or not np.isfinite(seconds).all()
        or (seconds < 0).any()
        or (seconds > 86_400).any()
        or df.actor.dtype.kind != "i"
    ):
        raise ValueError("invalid OpenDD clock or actor")
    us = seconds * 1_000_000
    if (np.abs(us - np.rint(us)) > 1e-5).any():
        raise ValueError("submicrosecond OpenDD clock")
    df["t"] = np.rint(us).astype(np.int64)
    clock = np.unique(df.t)
    steps = np.diff(clock)
    if len(steps) and not 33_366 <= steps.min() <= 33_367:
        raise ValueError("wrong OpenDD cadence")
    trailers = set(df.actor[df.kind == "Trailer"])
    linked = set()
    for value in df.trailer.dropna().unique():
        if not re.fullmatch(r"[0-9]+(, *[0-9]+)*", value):
            raise ValueError("invalid trailer reference")
        linked.update(map(int, value.split(",")))
    if linked.intersection(df.actor[df.kind != "Trailer"]):
        raise ValueError("ambiguous trailer class")
    return (
        df,
        clock,
        dict(
            trailer_rows=int((df.kind == "Trailer").sum()),
            trailer_ids=len(trailers),
            unresolved_trailer_ids=len(linked - trailers),
            unlinked_trailer_ids=len(trailers - linked),
        ),
    )


def tune_clock(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or any(int(r["frame_id"]) != i for i, r in enumerate(rows)):
        raise ValueError("invalid frame order")
    # Parse decimal epoch seconds before rounding. Binary floats lose precision here.
    ticks = [Decimal(r["timestamp"]) * 1_000_000_000 for r in rows]
    if any(
        not t.is_finite() or t < 0 or t > 9_000_000_000_000_000_000 or t != int(t)
        for t in ticks
    ):
        raise ValueError("invalid decimal timestamp")
    ns = np.array(ticks, np.int64)
    clock = (ns + 500) // 1000
    if (np.diff(clock) <= 0).any():
        raise ValueError("non-increasing frame clock")
    sensitivity = {}
    for us in (800_000, 2_000_000, 3_000_000):
        exact = ns.searchsorted(ns + us * 1000)
        sensitivity[str(us)] = int((exact != clock.searchsorted(clock + us)).sum())
    return clock, sensitivity


def visits(root):
    """Keep each label file separate. Unite intervals only for group accounting."""
    location = {}
    for seq in ET.parse(root / "sequences.xml").getroot():
        key = seq.findtext("lidar_seq_id")
        if key in SEQUENCES:
            code = seq.findtext("location")
            if key in location or code not in ("3", "4", "5", "6", "7"):
                raise ValueError("invalid tuning location")
            location[key] = code
    if set(location) != set(SEQUENCES):
        raise ValueError("missing tuning sequence")
    clocks = {k: tune_clock(root / "timestamps" / f"{k}.txt") for k in SEQUENCES}
    links = defaultdict(set)
    with (root / MAPPING).open() as f:
        for row in csv.DictReader(f):
            k = row["lidar_seq_id"]
            if k in location:
                clip = "rgb-" + row["rgbt_seq_id"]
                links[k].add(clip)
                links[clip].add(k)
    if not set(location) <= links.keys():
        raise ValueError("missing visit mapping")
    order = sorted(location, key=lambda k: clocks[k][0][0])
    for a, b in zip(order, order[1:]):
        delta = clocks[b][0][0] - clocks[a][0][-1]
        if delta <= 0:
            raise ValueError("overlapping visits")
        if delta <= 8_000_000:
            links[a].add(b)
            links[b].add(a)
    groups = {}
    for k in SEQUENCES:
        todo = [k]
        while todo:
            key = todo.pop()
            if key not in groups:
                groups[key] = "visit-" + k
                todo.extend(links[key])
    return [(k, groups[k], location[k], *clocks[k]) for k in SEQUENCES]


def tune_rows(path, clock, sensitivity):
    rows = []
    with path.open() as f:
        for line in f:
            a = line.split()
            if len(a) != 18 or not 0 <= int(a[0]) < len(clock) or not a[1].isdigit():
                raise ValueError("invalid track label")
            rows.append((clock[int(a[0])], int(a[1]), a[2], float(a[13]), float(a[14])))
    df = pd.DataFrame(rows, columns=["t", "actor", "kind", "x", "y"])
    if df.t.nunique() != len(clock):
        raise ValueError("unrepresented frame in tuning clock")
    return df, clock, dict(rounding_sensitive_frames=sensitivity)


def roster(role, scene, df, clock, audit):
    """No cross-file interpolation. Keep ambiguous observations on the clock only."""
    if (
        df.empty
        or df.duplicated(["actor", "t"]).any()
        or df.actor.min() < 0
        or not set(df.kind.unique()) <= CLASSES[role]
    ):
        raise ValueError("invalid ID, duplicate timestamp or class")
    coincident = df.duplicated(["t", "kind", "x", "y"], keep=False).to_numpy()
    visible = (df.kind != "Trailer").to_numpy() & ~coincident
    x, ref = association.prepare(
        df,
        df.t.to_numpy(),
        df[["x", "y"]].to_numpy(float),
        GAPS[role],
        "actor",
        "kind",
        visible,
        scene,
    )
    y = association.targets(x, ref)
    actors = df.actor[visible].nunique()
    quality = dict(
        rows=len(df),
        classes=df.kind.value_counts().to_dict(),
        kind_labels=df.kind.unique().tolist(),
        actors=actors,
        class_changes=int((df.groupby("actor").kind.nunique() > 1).sum()),
        coincident_rows=int(coincident.sum()),
        excluded_rows=int((~visible).sum()),
        first_us=int(clock[0]),
        last_us=int(clock[-1]),
        frames=len(clock),
        clock_gaps=int((np.diff(clock) > GAPS[role]).sum()),
        breaks=len(ref.tracks) - actors,
        **audit,
    )
    returned = y["status"] == 4
    known = y["known"][:, 2]
    rival = returned & (x["pool"] >= 2)
    counts = dict(
        starts=len(returned),
        moving=int(x["moving"].sum()),
        **{s: int((y["status"] == i).sum()) for i, s in enumerate(association.STATUS)},
        broken=int(y["broken"].sum()),
        rivals=int(rival.sum()),
        hard=int(y["hard"].sum()),
        outside_four=int((y["truth"] >= 4).sum()),
        absent_with_candidate=int(((y["status"] == 1) & (x["pool"] > 0)).sum()),
        known_3s=int(known.sum()),
        continuous_3s=int((known & ~y["broken"]).sum()),
        rival_continuous_3s=int((known & rival & ~y["broken"]).sum()),
    )
    return x, y, quality, counts


def build(role, manifest, out, limit=0, seed=23):
    if limit < 0 or (role == "tune" and limit):
        raise ValueError("only fit allows subsampling")
    digest = records.digest(manifest)
    root = sources(manifest, role)
    index = dict(
        version=1,
        role=role,
        manifest_sha256=digest,
        inventory={},
        seed=seed,
        limit=limit,
        recordings=[],
    )
    total = Counter()
    out.mkdir(mode=0o700)

    def save(key, group, site, data):
        scene = len(index["recordings"])
        x, y, quality, counts = roster(role, scene, *data)
        entry = dict(
            scene=scene, key=key, group=group, site=site, quality=quality, counts=counts
        )
        for side, arrays in (("x", x), ("y", y)):
            path = out / f"{scene:06}-{side}.npz"
            with path.open("xb") as f:
                np.savez(f, allow_pickle=False, **arrays)
            entry[side] = path.name
            entry[side + "_sha256"] = records.digest(path)
        index["recordings"].append(entry)
        total.update(counts)
        print(
            role,
            scene + 1,
            key,
            counts["starts"],
            "starts,",
            total["starts"],
            "total",
            flush=True,
        )

    if role == "fit":
        for site in DATABASES:
            with closing(database(root / f"{site}.sqlite")) as db:
                names, selected = tables(db, site, seed, limit)
                index["inventory"][site] = names
                for key in selected:
                    save(key, site, site, fit_rows(db, key))
    else:
        index["inventory"]["tune"] = list(SEQUENCES)
        for key, group, site, clock, sensitivity in visits(root):
            save(
                key,
                group,
                site,
                tune_rows(root / "labels" / f"{key}.txt", clock, sensitivity),
            )
    if not total["rivals"] or not total["continuous_3s"]:
        raise ValueError("no rivals or no continuous follow-up")
    index["totals"] = dict(total)
    with (out / "index.json").open("x") as f:
        f.write(records.encode(index) + "\n")
    return index


def recordings(out, role, side, index_sha256=None):
    """Read one side of a frozen role in index order. Never dereference the other side."""
    path = out / "index.json"
    if path.is_symlink() or (
        index_sha256 is not None and records.digest(path) != index_sha256
    ):
        raise ValueError("untrusted motion index")
    index = records.read(path)
    if (
        index["version"] != 1
        or role not in ("fit", "tune")
        or index["role"] != role
        or side not in ("x", "y")
    ):
        raise ValueError("wrong schema, role or side")
    expected = list(SEQUENCES)
    if role == "fit":
        expected = []
        for site in DATABASES:
            names, selected = select_tables(
                index["inventory"][site], site, index["seed"], index["limit"]
            )
            if names != index["inventory"][site]:
                raise ValueError("unexpected recording inventory")
            expected.extend(selected)
    elif index["inventory"] != {"tune": expected} or index["limit"] != 0:
        raise ValueError("unexpected tuning inventory")
    if [e["key"] for e in index["recordings"]] != expected:
        raise ValueError("incomplete or reordered recordings")
    for scene, entry in enumerate(index["recordings"]):
        path = out / f"{scene:06}-{side}.npz"
        if (
            entry["scene"] != scene
            or entry[side] != path.name
            or path.is_symlink()
            or records.digest(path) != entry[side + "_sha256"]
        ):
            raise ValueError("archive mismatch")
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        if any(len(a) != entry["counts"]["starts"] for a in arrays.values()) or (
            side == "x" and not (arrays["scene"] == scene).all()
        ):
            raise ValueError("misaligned recording")
        yield entry, arrays


def combine(out, role, side):
    """Concatenate one verified side for a small replay."""
    return association._combine([a for _, a in recordings(out, role, side)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("fit", "tune"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=23)
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
