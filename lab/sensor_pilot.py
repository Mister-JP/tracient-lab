"""Private development checks on released records. No cross-source matching or fit."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta
import gzip
import io
import json
import os
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile
import zlib

import numpy as np
import pandas as pd

from .traffic_data import lumpi_control


def aveiro(path):
    """Row counts and approximate coordinate ranges, never a position error."""
    cols = ["stationId", "timestamp", "latitude", "longitude", "speedValue"]
    df = pd.read_csv(path, usecols=cols)
    if df.empty or df.stationId.isna().any():
        raise ValueError("missing transmitter")
    result = []
    for _, g in df.groupby("stationId", sort=False):
        t, lat, lon, speed = (g[c].to_numpy(float) for c in cols[1:])
        if not (np.isfinite(t).all() and (np.diff(t) >= 0).all()):
            raise ValueError("invalid CAM clock")
        if not ((np.abs(lat) <= 90).all() and (np.abs(lon) <= 180).all()):
            raise ValueError("invalid coordinates")
        # ETSI TS 102 894-2 SpeedValue. Preserve 16382 (out of range) separately.
        codes = Counter(speed)
        scale = np.pi * 6371000 / 180
        result.append(
            dict(
                rows=len(g),
                span_s=round(float(np.ptp(t)), 6),
                max_gap_s=round(float(np.diff(t).max(initial=0)), 6),
                repeated_time=int((np.diff(t) == 0).sum()),
                distinct_positions=len(g.drop_duplicates(["latitude", "longitude"])),
                north_range_m=round(float(scale * np.ptp(lat)), 2),
                east_range_m=round(
                    float(scale * np.cos(np.deg2rad(lat.mean())) * np.ptp(lon)), 2
                ),
                zero=codes[0],
                unavailable=codes[16383],
                out_of_range=codes[16382],
                positive=int(np.isin(speed, np.arange(1, 16382)).sum()),
                invalid=int((~np.isin(speed, np.arange(16384))).sum()),
            )
        )
    return result


def radar_prefix(path):
    """Inspect only headers and extents in this bounded partial gzip stream."""
    with path.open("rb") as f:
        payload = f.read(10_000_001)
    if len(payload) != 10_000_000:
        raise ValueError("expected the 10 MB development prefix")
    raw = zlib.decompressobj(31).decompress(payload, 64_000_000)
    if len(raw) >= 64_000_000:
        raise ValueError("tar exceeds bound")
    return frame_counts(raw)


def frame_counts(raw):
    offset = files = 0
    frames = defaultdict(set)
    while offset + 512 <= len(raw):
        header = raw[offset : offset + 512]
        if not any(header):
            break
        entry = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
        if (
            entry.type not in {tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE}
            or entry.size < 0
        ):
            raise ValueError("unsupported tar member")
        offset += 512 + ((entry.size + 511) // 512) * 512
        if offset > len(raw):
            break
        if entry.isdir():
            continue
        match = re.fullmatch(
            r"train/[\d-]+/-?\d+/\d+(_camera\d+\.jpg|_radar\.pcd|\.pcd|\.yaml)",
            entry.name,
        )
        if not match or not entry.size:
            raise ValueError("unexpected train member")
        suffix = match[1]
        key = entry.name[: -len(suffix)]
        frames[key].add("camera" if suffix.startswith("_camera") else suffix)
        files += 1
    if not files:
        raise ValueError("no complete train files")
    return dict(
        files=files,
        frame_keys=len(frames),
        camera_and_radar=sum({"camera", "_radar.pcd"} <= v for v in frames.values()),
        all_four=sum(len(v) == 4 for v in frames.values()),
        incomplete_member=int(offset > len(raw)),
    )


def yellow_pairs(text):
    """UT DOT dictionary H, J, Q. Pair timestamps in the same yellow record."""
    pairs = {}
    counts = Counter()
    header = False
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        if row[0].startswith("Sig Grp#") and len(row) > 1:
            header = (
                len(row) == 20
                and "Msg Timestamp" in row[7]
                and "Msg RX Timestamp" in row[9]
                and "Msg TS" in row[16]
            )
            continue
        if not row[0].strip().isdigit():
            continue
        if (
            not header
            or len(row) != 20
            or row[11].strip() not in {"Prot-Yellow", "Perm-Yellow"}
        ):
            raise ValueError("unexpected yellow report format")
        counts["rows"] += 1
        if not (row[7].strip() and row[9].strip()):
            counts["missing"] += 1
            continue
        rx = datetime.strptime(row[9].strip(), "%Y/%m/%d %H:%M:%S.%f")
        day, clock = re.split(r"d - | day, ", row[7].strip())
        time = datetime.strptime(clock, "%H:%M:%S.%f").time()
        # MOY+DSec zero-based day, inferred year only for this same-year sample.
        if not 0 <= int(day) <= 365:
            raise ValueError("bad day")
        tx = datetime.combine(datetime(rx.year, 1, 1), time) + timedelta(days=int(day))
        if tx.year != rx.year or abs(rx - tx) >= timedelta(days=1):
            raise ValueError("ambiguous year or clock")
        ms = (rx - tx) / timedelta(milliseconds=1)
        pairs[tx, rx] = ms
        counts["negative"] += ms < 0
        reported = float(row[16])
        counts["absolute_agreement"] += abs(ms) == reported
    if not pairs:
        raise ValueError("no paired yellow times")
    return counts, list(pairs.values())


def utah(path):
    rows, values = Counter(), []
    negative_files = all_negative = 0
    with ZipFile(path) as z:
        reports = [
            m
            for m in z.infolist()
            if re.fullmatch(
                r"TSC_SPaT_Msg_YP_Perf_Analysis_\d+\.csv", Path(m.filename).name
            )
        ]
        if len({Path(m.filename).name for m in reports}) != 8 or len(reports) != 8:
            raise ValueError("expected eight yellow reports")
        for m in reports:
            if m.file_size > 1_000_000:
                raise ValueError("report exceeds bound")
            stats, paired = yellow_pairs(z.read(m).decode())
            negative_files += any(x < 0 for x in paired)
            all_negative += all(x < 0 for x in paired)
            rows.update(stats)
            values.extend(paired)
    return dict(
        files=len(reports),
        files_with_negative=negative_files,
        files_all_negative=all_negative,
        rows=rows["rows"],
        missing=rows["missing"],
        negative_rows=rows["negative"],
        absolute_agreement=rows["absolute_agreement"],
        pairs=len(values),
        negative_pairs=sum(v < 0 for v in values),
        min_median_max_ms=[min(values), float(np.median(values)), max(values)],
    )


def persistence(a, b, green, cap_s):
    """One group. Count UTC whole-second starts with continuous known [t,t+3s]."""
    valid = (green >= 0) & (b - a < cap_s * 1000)
    s, e, color = a[valid], b[valid], green[valid]
    counts = Counter(
        excluded_long=int(((green >= 0) & ~valid).sum()),
        starts=int((((e + 999) // 1000) - ((s + 999) // 1000)).sum()),
    )
    if not len(s):
        return counts
    # Between successive boundaries neither endpoint's state can change.
    # Count grid instants per segment without expanding months of second ticks.
    edges = np.unique(np.concatenate([s, e, s - 3000, e - 3000]))
    weight = np.diff((edges + 999) // 1000)
    t = edges[:-1]
    i = np.searchsorted(s, t, side="right") - 1
    j = np.searchsorted(s, t + 3000, side="right") - 1
    run = np.cumsum(np.r_[True, s[1:] != e[:-1]])
    keep = (i >= 0) & (t < e[i]) & (t + 3000 < e[j]) & (run[i] == run[j])
    for code, key in enumerate(
        ("other_other", "other_green", "green_other", "green_green")
    ):
        counts[key] = int(weight[keep & (2 * color[i] + color[j] == code)].sum())
    return counts


def signal_groups(stream):
    """Bound memory by holding one complete signal group and one CSV chunk."""
    pending = []
    current = None
    seen = set()
    for chunk in pd.read_csv(stream, chunksize=250_000):
        if chunk.signal_group_id.isna().any():
            raise ValueError("missing signal group")
        for key, g in chunk.groupby("signal_group_id", sort=False):
            if key != current:
                if key in seen:
                    raise ValueError("repeated group block")
                if pending:
                    yield pd.concat(pending)
                seen.add(key)
                pending = []
                current = key
            pending.append(g)
    if not pending:
        raise ValueError("empty signal file")
    yield pd.concat(pending)


def salzburg(path):
    totals = Counter()
    caps = {3600: Counter(), 300: Counter()}
    longest = 0
    states = {"green": 1, "yellow": 0, "red": 0, "red-yellow": 0, "unknown": -1}
    with (
        ZipFile(path) as z,
        z.open("signal_states.csv.gz") as f,
        gzip.GzipFile(fileobj=f) as stream,
    ):
        for df in signal_groups(stream):
            times = df[["start_timestamp_ms", "end_timestamp_ms"]]
            totals.update(
                groups=1,
                rows=len(df),
                unknown=int((df.signal_state == "unknown").sum()),
            )
            if times.isna().any().any():
                if times.isna().sum().sum() != 1 or not pd.isna(times.iloc[-1, 1]):
                    raise ValueError("missing interval boundary")
                totals["open_end"] += 1
                times = times.iloc[:-1]
            if not df.signal_state.isin(states).all():
                raise ValueError("undocumented signal state")
            if (
                not np.isfinite(times).all().all()
                or not np.equal(times, np.floor(times)).all().all()
            ):
                raise ValueError("nonintegral clock")
            a, b = times.to_numpy(np.int64).T
            green = df.signal_state.iloc[: len(a)].map(states).to_numpy(np.int8)
            gap = a[1:] - b[:-1]
            if (b <= a).any() or (gap < 0).any():
                raise ValueError("overlapping or reversed states")
            duration = b - a
            longest = max(longest, int(duration.max(initial=0)))
            day_long = duration >= 86_400_000
            totals.update(
                unknown_ms=int(duration[green < 0].sum()),
                day_long_known=int((day_long & (green >= 0)).sum()),
                day_long_unknown=int((day_long & (green < 0)).sum()),
                day_long_green=int((day_long & (green == 1)).sum()),
                day_long_known_ms=int(duration[day_long & (green >= 0)].sum()),
            )
            totals.update(gaps=int((gap > 0).sum()), gap_ms=int(gap.sum()))
            for cap, counts in caps.items():
                counts.update(persistence(a, b, green, cap))
    return dict(**totals, longest_ms=longest, by_exclusive_cap_s=caps)


def gyor(path):
    typ, value = "Safety Indicator Type", "Safety Indicator Value(seconds)"
    df = pd.read_csv(path, usecols=[typ, value, "Date"])
    if (
        df.isna().any().any()
        or not np.isfinite(df[value]).all()
        or set(df[typ]) != {"PET", "TTC"}
    ):
        raise ValueError("incomplete indicator sample")
    return dict(
        rows=len(df),
        dates=df.Date.nunique(),
        indicators={
            name: dict(
                rows=len(g), dates=g.Date.nunique(), median_s=float(g[value].median())
            )
            for name, g in df.groupby(typ)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", required=True, type=Path, help="private pilot data directory"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="new private JSON file"
    )
    args = parser.parse_args()
    d = args.data
    result = {
        "POS2": aveiro(d / "POS2/cam.csv"),
        "POS3": radar_prefix(d / "POS3/prefix"),
        "SIG1": utah(
            d / "SIG1/Utah Department of Transportation SMART Grant Final Dataset.zip"
        ),
        "SIG3": salzburg(d / "SIG3/signals.zip"),
        "WRN4": gyor(d / "WRN4/safety.csv"),
        "VIS2": lumpi_control(d),
    }
    summary = json.dumps(result, indent=2, allow_nan=False)
    with os.fdopen(
        os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
    ) as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
