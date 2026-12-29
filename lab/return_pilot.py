"""S2 artificial gaps in released tracks. Private development diagnostic only."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import records, traffic_data, transfer
from .benchmark import LOCK

TASK = "S2_return"


def lumpi_rows(file):
    """Exclude an entire ambiguous ID before checking correction or visibility."""
    key = "object id"
    xy = ["3D box: center x", "y"]
    df = pd.read_csv(
        file, usecols=[key, "time", "score", "class_id", "visibility", *xy]
    )
    if not np.isfinite(df.to_numpy(dtype=float)).all() or (df.visibility < 0).any():
        raise ValueError("invalid LUMPI table")
    df["time"] = traffic_data._us(df.time)
    ambiguous = df.loc[df.duplicated([key, "time"], keep=False), key].unique()
    drop = df[key].isin(ambiguous)
    info = dict(
        rows=len(df),
        duplicate_ids=len(ambiguous),
        excluded_rows=int(drop.sum()),
        uncorrected=int((~drop & df.score.ne(4)).sum()),
    )
    df = df.loc[~drop & df.score.eq(4)]
    return df, df.time.to_numpy(), df[xy].to_numpy(), 100_000, info


def scene(df, times, xy, gap, key, kind, visible=None):
    """Track segments define supported history. Source ID survives a segment break."""
    if df.empty or df[[key, kind]].isna().any().any() or (df[key] == "").any():
        raise ValueError("missing ID or class")
    ids = pd.factorize(df[key])[0]
    kinds = pd.factorize(df[kind])[0]
    if visible is None:
        visible = np.ones(len(df), dtype=bool)
    frames, frame_index = np.unique(times, return_inverse=True)
    order = frame_index.argsort(kind="stable")
    cuts = np.r_[0, np.bincount(frame_index).cumsum()]
    # Restart at every missed frame, changed class or unsupported clock step.
    tracks, actors = [], []
    for ix in df.groupby(key, sort=False).indices.values():
        if np.any(np.diff(times[ix]) <= 0):
            raise ValueError("non-increasing track clock")
        ix = ix[visible[ix]]
        if not len(ix):
            continue
        breaks = (np.diff(frame_index[ix]) != 1) | (np.diff(kinds[ix]) != 0)
        for part in np.split(ix, np.flatnonzero(breaks) + 1):
            seg = transfer.segments(times[part], xy[part], False, gap)
            tracks.extend(seg)
            actors.extend([(ids[part[0]], kinds[part[0]])] * len(seg))

    rows, features, started, delays = [], [], set(), Counter()
    for now, j, history, _, _ in transfer.starts(tracks, context=False):
        actor, cls = actors[j]
        started.add(actor)
        velocity, _ = transfer.motion(history)
        moving = np.linalg.norm(velocity) >= 1
        t = frames.searchsorted(now + 800_000)
        if t == len(frames) or frames[t] - now > 1_150_000:
            rows.append((moving, "no_frame", -1, False, np.inf, np.inf))
            continue

        delay = (frames[t] - now) / transfer.SECOND
        delays[int(frames[t] - now)] += 1
        group = order[cuts[t] : cuts[t + 1]]
        pool = group[visible[group] & (kinds[group] == cls)]
        points = xy[pool]
        d = np.linalg.norm(points - history[-1] - velocity * delay, axis=1)
        # Coordinate tie-break is independent of identity and source row order.
        rank = np.lexsort((points[:, 1], points[:, 0], d))
        if len(rank) > 2 and np.array_equal(points[rank[1]], points[rank[2]]):
            raise ValueError("indistinguishable candidates at shortlist boundary")
        chosen = rank[:2]
        features.extend(
            transfer.return_features(history, points[i], delay) for i in chosen
        )
        distances = [*d[chosen]] + [np.inf] * (2 - len(chosen))

        # Only now consult the identity at the return frame.
        original = group[ids[group] == actor]
        status, match, closer = "absent", -1, False
        if len(original):
            if not visible[original[0]]:
                status = "invisible"
            elif kinds[original[0]] != cls:
                status = "changed_class"
            else:
                status = "returned"
                target = np.flatnonzero(ids[pool] == actor)[0]
                closer = d[target] > distances[0]
                if target in chosen:
                    match = int(np.argmax(chosen == target))
        rows.append((moving, status, match, closer, *distances))

    info = dict(
        frames=len(frames),
        visible=int(visible.sum()),
        hidden=int((~visible).sum()),
        ids=int(np.unique(ids[visible]).size),
        segments=len(tracks),
        starts=len(rows),
        starting_ids=len(started),
        delays_us=dict(delays),
    )
    return rows, features, info


def metrics(rows, probability=None):
    """Both decisions see the same two slots. A missing slot cannot win."""
    moving, status, match, closer, d0, d1 = map(np.asarray, zip(*rows))
    distance = np.column_stack([d0, d1])
    present = np.isfinite(distance)
    label = match[:, None] == np.arange(2)
    if probability is None:
        # Binary candidate decisions use the 2 m gate. Resolve two passes by distance.
        prob = (distance <= 2).astype(float)
        score = -distance
        threshold = -2.0
    else:
        if np.shape(probability) != (int(present.sum()),):
            raise ValueError("prediction count mismatch")
        prob = np.full(distance.shape, -np.inf)
        prob[present] = probability
        score = prob
        threshold = 0.5
    tied = present[:, 1] & (score[:, 0] == score[:, 1])
    links = (score.max(axis=1) >= threshold) & ~tied
    correct = links & (score.argmax(axis=1) == match)
    returned = status == "returned"
    absent = status == "absent"
    answer = match >= 0
    gate_correct = (d0 <= 2) & (d0 < d1) & (match == 0)

    def summarize(mask):
        def n(test):
            return int(np.count_nonzero(mask & test))

        use = mask[:, None] & present
        pair = transfer.scores(label[use].astype(float), prob[use])
        if pair["known"]:
            pair["correct"] = pair["known"] - pair["positive"] + pair["tp"] - pair["fp"]
        result = dict(
            starts=n(True),
            no_frame=n(status == "no_frame"),
            invisible=n(status == "invisible"),
            changed_class=n(status == "changed_class"),
            ineligible_links=n(links & ~returned & ~absent),
            no_candidates=n(~present[:, 0] & (status != "no_frame")),
            two_candidates=n(present[:, 1]),
            candidate=pair,
            score_ties=n(tied),
            ties_at_threshold_or_above=n(tied & (score[:, 0] >= threshold)),
            absent=n(absent),
            absent_with_candidate=n(absent & present[:, 0]),
            absent_links=n(absent & links),
            returned=n(returned),
            retrieval_miss=n(returned & ~answer),
            in_two=n(answer),
            correct=n(correct),
            wrong=n(returned & links & ~correct),
            abstain=n(returned & ~links),
            wrong_in_two=n(answer & links & ~correct),
            gained=n(correct & ~gate_correct),
            lost=n(gate_correct & ~correct),
            closer=n(closer),
            closer_in_two=n(closer & answer),
            closer_correct=n(closer & correct),
            closer_wrong_in_two=n(closer & links & answer & ~correct),
        )
        return result

    return dict(all=summarize(np.ones(len(rows), bool)), moving=summarize(moving))


def evaluate(data, source, archive, digest, device):
    rows, features, scenes = [], [], []
    if source == "FUT2":
        files = [data / source / f for f in ("D1_AM1_F2.csv", "D1_AM2_F1.csv")]
    else:
        files = [data / source / {"VIS2": "Label.csv", "WRN3": "lank.csv"}[source]]
    for file in files:
        extra = {}
        if source == "VIS2":
            df, t, xy, gap, extra = lumpi_rows(file)
            args = ("object id", "class_id", df.visibility.to_numpy() > 0)
        elif source == "WRN3":
            df, t, xy, gap = traffic_data.lankershim_rows(file)
            args = ("vehicle_id", "v_class")
        else:
            df, t, xy, gap = traffic_data.roundabout_rows(file)
            args = ("track_id", "type")
        r, x, info = scene(df, t, xy, gap, *args)
        scenes.append(
            dict(file=file.name, sha256=records.digest(file), **info, **extra)
        )
        rows.extend(r)
        features.extend(x)
    if not features:
        raise ValueError("no candidate inputs")
    x = np.asarray(features)
    output = dict(
        scenes=scenes,
        input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        target_sha256=hashlib.sha256(
            np.asarray([row[:4] for row in rows], dtype="U16").tobytes()
        ).hexdigest(),
        gate=metrics(rows),
        trials=[],
    )
    for (width, fraction, seed, selected), p in transfer.infer(
        archive, TASK, digest, x, device
    ):
        output["trials"].append(
            dict(
                width=width,
                fraction=fraction,
                seed=seed,
                selected=selected,
                **metrics(rows, p),
            )
        )
    if len(output["trials"]) != 12 or sum(t["selected"] for t in output["trials"]) != 2:
        raise ValueError("incomplete trial matrix")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "data", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("use a fresh output")
    records.check_hash(LOCK)
    lock = args.archive / "lock.json"
    if lock.is_symlink() or records.digest(lock) != LOCK:
        raise ValueError("wrong origin lock")
    digest = records.read(lock)["completed"][TASK]
    torch.set_num_threads(2)
    files = (
        "return_pilot.py",
        "traffic_data.py",
        "transfer.py",
        "benchmark.py",
        "records.py",
        "engine.py",
    )
    output = dict(
        lock=LOCK,
        manifest=digest,
        environment=records.environment(),
        device=args.device,
        code={f: records.digest(Path(__file__).with_name(f)) for f in files},
        sources={},
    )
    for source in ("WRN3", "FUT2", "VIS2"):
        result = evaluate(args.data, source, args.archive, digest, args.device)
        print(source, result["gate"]["all"]["starts"], "starts", flush=True)
        output["sources"][source] = result
    records.save(args.out, records.encode(output) + "\n")
    print(records.digest(args.out), args.out, flush=True)


if __name__ == "__main__":
    main()
