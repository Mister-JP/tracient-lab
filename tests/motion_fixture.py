"""Invented tracks only. Tiny disposable integration check for training and replay."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from lab import motion_sources as source, motion_train as trainer, records


def tracks(scene=0, offset=0):
    # Actor zero jumps to fifth position in the return ranking at 2.8 seconds.
    rows = []
    for i in range(46):
        for k in range(6):
            if k == 4 and i == 14:
                continue
            x = offset + i * (1 + k / 30) + 2 * k + 0.003 * i**2
            if k == 0 and i >= 14:
                x += 22
            rows.append((i * 200_000, k, "Car" if k < 5 else "Bus", x, k * 0.1))
        if i == 14:
            rows.append((i * 200_000, 9, "Car", offset + i, 1))
    df = pd.DataFrame(rows, columns=["t", "actor", "kind", "x", "y"])
    return source.roster("tune", scene, df, np.unique(df.t), {})


def generate(base):
    """Write synthetic v1 receipts with complete role inventories and no external files."""
    args = argparse.Namespace(out=base / "out", device="cpu", budget_seconds=180)
    for role in ("fit", "tune"):
        folder = base / role
        folder.mkdir()
        fit = role == "fit"
        keys = (
            [site + "_0" for site in source.DATABASES]
            if fit
            else list(source.SEQUENCES)
        )
        inventory = (
            {site: [site + "_0"] for site in source.DATABASES}
            if fit
            else {"tune": keys}
        )
        index = dict(
            version=1,
            role=role,
            inventory=inventory,
            limit=0,
            seed=23,
            synthetic=True,
            manifest_sha256=records.sha(["fixture", role]),
            recordings=[],
        )
        totals = Counter()
        x, y, quality, counts = tracks(offset=0 if fit else 1000)
        for i, key in enumerate(keys):
            site = key.split("_")[0] if fit else str(3 + i % 5)
            group = site if fit else f"visit-{key}"
            entry = dict(
                scene=i, key=key, site=site, group=group, counts=counts, quality=quality
            )
            x["scene"].fill(i)
            for side, arrays in [("x", x), ("y", y)]:
                file = folder / f"{i:06}-{side}.npz"
                np.savez(file, allow_pickle=False, **arrays)
                entry[side] = file.name
                entry[side + "_sha256"] = records.digest(file)
            index["recordings"].append(entry)
            totals.update(counts)
        index["totals"] = dict(totals)
        file = folder / "index.json"
        file.write_text(records.encode(index))
        setattr(args, role, folder)
        setattr(args, role + "_sha256", records.digest(file))
    return args


def tiny(args):
    jobs = [
        j
        for j in trainer.schedule()
        if j["fraction"] == 1
        and j["config"]["seed"] in (7, 41)
        and j["config"]["width"] in (0, 16)
    ]
    for job in jobs:
        job["config"]["epochs"] = 2
    with patch.object(trainer, "schedule", return_value=jobs):
        return trainer.train(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    opts = parser.parse_args()
    base = opts.new_directory
    base.mkdir(mode=0o700)
    torch.set_num_threads(1)
    args = generate(base)
    args.device = opts.device
    print("Synthetic manifest", tiny(args))
