"""Private development tracks. Preserve recording boundaries and unfilled gaps.

Released estimates may be smoothed upstream. Class bit follows the training
convention (pedestrian or cyclist). Never infer it from later rows.
"""

from collections.abc import Iterator
import io
import json
from pathlib import Path
import re
import tarfile
import zipfile

import numpy as np
import pandas as pd
import polars as pl

from .transfer import SECOND, Track, segments

Scene = tuple[str, list[Track], int | None, bool]
_FLUID = "derived_data/traj/20250529_video-1_Traj.csv"
_AV2 = re.compile(r"train/([a-f0-9-]{36})/scenario_\1\.parquet")
_AV2_COLUMNS = [
    "scenario_id",
    "track_id",
    "timestep",
    "observed",
    "object_type",
    "position_x",
    "position_y",
]


def _us(seconds):
    seconds = np.asarray(seconds, dtype=float)
    if not np.isfinite(seconds).all() or (seconds < 0).any() or (seconds > 4e9).any():
        raise ValueError("invalid sample time")
    return np.rint(seconds * SECOND).astype(np.int64)


def _tracks(df, key, times, xy, vr, max_gap):
    """Preserve per-ID order. Reject duplicate or reversed clocks within each ID."""
    if df.empty or df[key].isna().any() or (df[key] == "").any():
        raise ValueError("missing tracks or ID")
    vr = np.broadcast_to(vr, (len(df),))
    tracks = []
    for indices in df.groupby(key, sort=False).indices.values():
        tracks.extend(segments(times[indices], xy[indices], vr[indices], max_gap))
    return tracks


def _nashville(raw):
    # Prefix ends mid-record. Flat objects contain numeric arrays. Parse all
    # complete records together so a corrupt interior object is fatal.
    end = raw.rfind(b"}")
    if end < 0:
        raise ValueError("no complete Nashville record")
    rows = json.loads(raw[: end + 1] + b"]")
    if len({r["intersection_id"] for r in rows}) != 1:
        raise ValueError("mixed Nashville installations")
    result, seen = [], set()
    for r in rows:
        if type(r["object_id"]) is not int or r["classification"] not in {
            "PERSON",
            "BICYCLE",
            "VEHICLE",
            "UNKNOWN",
        }:
            raise ValueError("invalid Nashville ID or class")
        # Some IDs overlap or change class. Keep only first record in file order.
        if r["object_id"] in seen:
            continue
        seen.add(r["object_id"])
        xy = np.column_stack([r["utm_x"], r["utm_y"]])
        vr = r["classification"] in {"PERSON", "BICYCLE"}
        result.extend(segments(_us(r["ts"]), xy, vr, 150_000))
    return result


def roundabout_rows(file):
    df = pd.read_csv(file, usecols=["track_id", "time", "lon", "lat", "type"])
    t = pd.to_timedelta(df.time, errors="raise")
    if t.isna().any() or not df.type.isin(["Car", "Truck", "Bus"]).all():
        raise ValueError("invalid roundabout time or class")
    times = t.to_numpy(dtype="timedelta64[us]").astype(np.int64)
    if (times < 0).any() or (times >= 86400 * SECOND).any():
        raise ValueError("invalid local time")
    lon, lat = np.deg2rad(df[["lon", "lat"]].to_numpy()).T
    if (np.abs(lon) > np.pi).any() or (np.abs(lat) >= np.pi / 2).any():
        raise ValueError("invalid WGS84 position")
    # WGS84 principal radii at the first observation, never a full-scene mean.
    i = times.argmin()
    a, inv_f = 6378137.0, 298.257223563
    e2 = (2 - 1 / inv_f) / inv_f
    w = np.sqrt(1 - e2 * np.sin(lat[i]) ** 2)
    east = (lon - lon[i]) * a / w * np.cos(lat[i])
    north = (lat - lat[i]) * a * (1 - e2) / w**3
    # Hundredth-second export at ~30 Hz gives 30 or 40 ms steps.
    return df, times, np.column_stack([east, north]), 40_000


def _roundabout(file):
    df, times, xy, gap = roundabout_rows(file)
    return _tracks(df, "track_id", times, xy, False, gap)


def _dlr(file):
    labels = [
        "classifications_" + s
        for s in ("pedestrian", "bicycle", "motorbike", "car", "van", "truck")
    ]
    xy = ["center_easting", "center_northing"]
    df = pd.read_csv(file, usecols=["timestamp", "id", "interpolated", *xy, *labels])
    if df.interpolated.dtype != bool:
        raise ValueError("invalid interpolation flag")
    df = df.loc[~df.interpolated]
    t = pd.to_datetime(df.timestamp, utc=True, format="%Y-%m-%d %H:%M:%S.%f%z")
    if t.isna().any():
        raise ValueError("missing DLR timestamp")
    times = t.dt.as_unit("us").astype(np.int64).to_numpy()
    p = df[labels].to_numpy()
    if (
        not ((0 <= p) & (p <= 1)).all()
        or ((p == p.max(axis=1, keepdims=True)).sum(axis=1) != 1).any()
    ):
        raise ValueError("ambiguous DLR classification")
    return _tracks(df, "id", times, df[xy].to_numpy(), p.argmax(axis=1) < 2, 50_000)


def _varied(file):
    df = pd.read_csv(file, usecols=["trackID", "type", "time", "x_c", "y_c"])
    if not df.type.isin(
        [
            "Pedestrian",
            "Bicycle",
            "Motorcycle",
            "Car",
            "Medium Vehicle",
            "Bus",
            "Heavy Vehicle",
        ]
    ).all():
        raise ValueError("invalid varieD class")
    vr = df.type.isin(["Pedestrian", "Bicycle"]).to_numpy()
    return _tracks(
        df, "trackID", _us(df.time), df[["x_c", "y_c"]].to_numpy(), vr, 50_000
    )


def _av2(stream):
    """Read exactly 25 complete train scenarios from the uncompressed tar prefix."""
    seen = set()
    with tarfile.open(fileobj=stream, mode="r:") as archive:
        for member in archive:
            if not member.name.endswith(".parquet"):
                continue
            match = _AV2.fullmatch(member.name)
            if (
                not match
                or not member.isfile()
                or member.size > 4 * 1024**2
                or match[1] in seen
            ):
                raise ValueError("unexpected AV2 member")
            with archive.extractfile(member) as f:
                buf = f.read(member.size)
            if len(buf) != member.size:
                raise ValueError("truncated AV2 scenario")
            table = pl.read_parquet(
                io.BytesIO(buf), columns=_AV2_COLUMNS, n_rows=100_001
            )
            if (
                table.height > 100_000
                or not table.height
                or sum(table.null_count().row(0))
            ):
                raise ValueError("invalid AV2 table")
            df = pd.DataFrame(table.to_dict(as_series=False))
            step = df.timestep
            if (
                not df.scenario_id.eq(match[1]).all()
                or set(step) != set(range(110))
                or not df.observed.eq(step <= 49).all()
            ):
                raise ValueError("wrong AV2 scene, clock or observed mask")
            df = df.loc[
                df.object_type.isin(
                    ["vehicle", "bus", "motorcyclist", "cyclist", "pedestrian"]
                )
            ]
            vr = df.object_type.isin(["pedestrian", "cyclist"]).to_numpy()
            xy = df[["position_x", "position_y"]].to_numpy()
            tracks = _tracks(
                df, "track_id", df.timestep.to_numpy() * 100_000, xy, vr, 100_000
            )
            seen.add(match[1])
            yield match[1], tracks, 4_900_000, True
            if len(seen) == 25:
                return
    raise ValueError("fewer than 25 AV2 scenarios")


def lankershim_rows(file):
    xy = ["global_x", "global_y"]
    df = pd.read_csv(
        file, usecols=["location", "global_time", "vehicle_id", "v_class", *xy]
    )
    df = df.loc[df.location == "lankershim"]
    if not df.v_class.isin([1, 2, 3]).all() or df.global_time.dtype.kind not in "iu":
        raise ValueError("invalid NGSIM class or millisecond clock")
    # US survey feet in California State Plane.
    return (
        df,
        _us(df.global_time / 1000),
        df[xy].to_numpy() * (1200 / 3937),
        100_000,
    )


def _lankershim(file):
    df, times, xy, gap = lankershim_rows(file)
    return _tracks(df, "vehicle_id", times, xy, False, gap)


def _fluid(file):
    xy = ["cx_m", "cy_m"]
    with zipfile.ZipFile(file) as archive:
        if (
            archive.namelist().count(_FLUID) != 1
            or archive.getinfo(_FLUID).file_size > 32 * 1024**2
        ):
            raise ValueError("missing, ambiguous or oversized FLUID trajectory file")
        with archive.open(_FLUID) as f:
            df = pd.read_csv(f, usecols=["id", "time", "type", "isReal", *xy])
    if not df.isReal.isin([0, 1]).all():
        raise ValueError("invalid FLUID observation flag")
    df = df.loc[df.isReal == 1]
    if not df.type.isin(
        [
            "pedestrian",
            "bicycle",
            "moped",
            "tricycle",
            "car",
            "truck",
            "bus",
            "van",
            "trailer",
        ]
    ).all():
        raise ValueError("invalid FLUID class")
    vr = df.type.isin(["pedestrian", "bicycle"]).to_numpy()
    return _tracks(df, "id", _us(df.time), df[xy].to_numpy(), vr, 100_000)


def lumpi_control(data: Path) -> dict[str, int]:
    """VIS2 identity ambiguity counts only. Do not link or score these records."""
    keys = ["object id", "time"]
    df = pd.read_csv(Path(data) / "VIS2" / "Label.csv", usecols=keys)
    ambiguous = df.loc[df.duplicated(keys, keep=False)]
    return {
        "rows": len(df),
        "ids": df["object id"].nunique(),
        "ambiguous_ids": ambiguous["object id"].nunique(),
        "ambiguous_keys": len(ambiguous.drop_duplicates()),
        "ambiguous_rows": len(ambiguous),
    }


def scenes(data: Path, source: str) -> Iterator[Scene]:
    """Yield scene name, segments, optional cutoff in microseconds and peer access."""
    folder = Path(data) / source
    if source == "FUT1":
        yield "prefix", _nashville((folder / "prefix").read_bytes()), None, False
    elif source == "FUT5":
        with (folder / "prefix").open("rb") as stream:
            yield from _av2(stream)
    elif source == "WRN3":
        yield "lank", _lankershim(folder / "lank.csv"), None, True
    elif source == "WRN5":
        yield Path(_FLUID).stem, _fluid(folder / "derived_data.zip"), None, True
    else:
        readers = {
            "FUT2": ("D*.csv", _roundabout),
            "FUT3": ("trajectories_*.csv", _dlr),
            "FUT4": ("trajectory_sample_*.csv", _varied),
        }
        if source not in readers:
            raise ValueError(f"unsupported traffic source {source!r}")
        pattern, read = readers[source]
        files = sorted(folder.glob(pattern))
        if not files:
            raise FileNotFoundError(folder / pattern)
        for file in files:
            yield file.stem, read(file), None, True
