"""Validate small prepared splits and account for every decision before fitting."""

from fractions import Fraction
import hashlib
import io
import math
from numbers import Real
import os
from pathlib import Path
import unicodedata
import zipfile
import zlib

import numpy as np

_IDS = ("case", "group", "site")
_FLOATS = ("x", "y", "concept", "nuisance")
_FLAGS = ("known", "available", "night")
_CLOCKS = ("time", "arrival", "issue")
_FIELDS = _IDS + _FLOATS + _FLAGS + _CLOCKS
_LIMIT = 512 * 1024**2  # Per split, both on disk and unpacked. Keep this lab in memory.


def _read_array(archive, name):
    """Check the NPY byte count before NumPy allocates a header-specified shape."""
    with archive.open(name + ".npy") as stream:
        fmt = np.lib.format
        reader = {(1, 0): fmt.read_array_header_1_0, (2, 0): fmt.read_array_header_2_0}
        version = fmt.read_magic(stream)
        if version not in reader:
            raise ValueError(f"{name}: expected NPY version 1 or 2")
        shape, _, dtype = reader[version](stream)
        if (
            dtype.kind not in "Ufib"
            or not dtype.itemsize
            or not 1 <= len(shape) <= 3
            or min(shape) <= 0
        ):
            raise ValueError(f"{name}: invalid dtype or shape")
        if (
            stream.tell() + math.prod(shape) * dtype.itemsize
            != archive.getinfo(name + ".npy").file_size
        ):
            raise ValueError(f"{name}: inconsistent array byte count")
        stream.seek(0)
        return fmt.read_array(stream, allow_pickle=False)


def load(path, digest, task):
    """Read a pinned NPZ (512 MiB maximum, NPY 1/2, trimmed NFC identifiers).

    Hash and decode the same bytes. The lowercase SHA-256 digest must come
    from a trusted manifest, independent of the supplied file.
    """
    with Path(path).open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        if size > _LIMIT:
            raise ValueError("file exceeds split size limit")
        raw = source.read(size + 1)
        if len(raw) != size:
            raise ValueError("split size changed during read")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("SHA-256 digest mismatch")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            if sorted(archive.namelist()) != sorted(key + ".npy" for key in _FIELDS):
                raise ValueError("expected each split field exactly once")
            if sum(entry.file_size for entry in archive.infolist()) > _LIMIT:
                raise ValueError("unpacked split exceeds size limit")
            data = {key: _read_array(archive, key) for key in _FIELDS}
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, OSError) as exc:
        raise ValueError("cannot read split NPZ") from exc
    _validate(data, task)
    return data


def _validate(data, task):
    x, y = data["x"], data["y"]
    if x.ndim != 3 or min(x.shape[1:]) < 2:
        raise ValueError("x requires at least two steps and two features")
    n, steps, _ = x.shape
    if y.ndim != 2 or len(y) != n or task not in ("binary", "regression"):
        raise ValueError("expected y of shape [N,K] and binary or regression task")
    for name, array in data.items():
        if name not in ("x", "y"):
            shape = (n, steps) if name in ("time", "arrival") else (n,)
            if array.shape != shape:
                raise ValueError(f"{name}: expected shape {shape}")
        if name in _IDS:
            if array.dtype.kind != "U" or any(
                not s
                or s != s.strip()
                or "\0" in s
                or not unicodedata.is_normalized("NFC", s)
                for s in array.tolist()
            ):
                raise ValueError(f"{name}: expected nonempty, trimmed NFC Unicode IDs")
        elif name in _FLOATS:
            if array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"{name}: expected finite float32")
        elif array.dtype != (np.bool_ if name in _FLAGS else np.int64):
            raise ValueError(f"{name}: invalid dtype")

    if len(set(data["case"])) != n:
        raise ValueError("duplicate case")
    sites = {}
    for group, site in zip(data["group"], data["site"]):
        if sites.setdefault(group, site) != site:
            raise ValueError("group spans multiple sites")
    if task == "binary" and y.shape[1] != 1:
        raise ValueError("binary y requires one target")
    for name in ("concept", "nuisance") + (("y",) if task == "binary" else ()):
        if not np.all((data[name] == 0) | (data[name] == 1)):
            raise ValueError(f"{name}: expected binary values")
    if y[~data["known"]].any() or x[~data["available"]].any():
        raise ValueError("missing targets and unavailable inputs must be zero")
    _require_support(data)
    time, arrival = data["time"], data["arrival"]
    # Compare directly. Signed differences can overflow at int64 boundaries.
    if (time[:, 1:] <= time[:, :-1]).any():
        raise ValueError("capture time must strictly increase")
    if (arrival < time).any() or (arrival > data["issue"][:, None]).any():
        raise ValueError("arrival must lie between capture and issue")


def _require_support(data):
    if not (data["known"] & data["available"]).any():
        raise ValueError("no usable supervised cases")


def disjoint(*splits):
    """Reject incompatible shapes, reused IDs or identical available inputs across splits.

    Exact equality is conservative for repeated motion. It cannot detect near
    duplicates or certify that site-family assignments are correct.
    """
    seen = {key: set() for key in (*_IDS, "history")}
    for split in splits:
        if any(split[k].shape[1:] != splits[0][k].shape[1:] for k in ("x", "y")):
            raise ValueError("incompatible split dimensions")
        # Ignore timestamps and labels. Neither enters the model. Normalize -0.
        histories = {
            hashlib.sha256((row + np.float32(0)).tobytes()).digest()
            for row, available in zip(split["x"], split["available"])
            if available
        }
        for name in seen:
            values = histories if name == "history" else set(split[name])
            if not seen[name].isdisjoint(values):
                raise ValueError(f"{name} overlap between splits")
            seen[name].update(values)


def _counts(split, mask, task):
    known = mask & split["known"]
    usable = known & split["available"]
    targets = split["y"][known]
    result = dict(
        cases=int(mask.sum()),
        groups=len(set(split["group"][mask])),
        sites=len(set(split["site"][mask])),
        known=len(targets),
        unknown=int((mask & ~known).sum()),
        available=int((mask & split["available"]).sum()),
        unavailable=int((mask & ~split["available"]).sum()),
        usable=int(usable.sum()),
        known_unavailable=int((known & ~usable).sum()),
    )
    if task == "binary":
        result.update(
            positive=int(targets.sum(dtype=np.int64)),
            negative=int((targets == 0).sum()),
        )
    else:
        result.update(
            target_mean=targets.mean(axis=0, dtype=np.float64).tolist()
            if len(targets)
            else None,
            target_std=targets.std(axis=0, dtype=np.float64).tolist()
            if len(targets)
            else None,
        )
    return result


def health(split, task):
    """Count all cases, including known no-input cases, in each label summary."""
    if task not in ("binary", "regression"):
        raise ValueError("unknown task")
    night, site = split["night"], split["site"]
    summary = _counts(split, np.ones_like(night), task)
    # Use unsigned differences after validating order. Even a valid elapsed
    # interval can exceed int64 when the clock crosses zero.
    observed = split["available"]
    capture = split["time"][observed].astype(np.uint64)
    arrival = split["arrival"][observed].astype(np.uint64)
    issue = split["issue"][observed].astype(np.uint64)
    summary["max_arrival_delay_ms"] = int((arrival - capture).max())
    summary["max_latest_capture_age_ms"] = int((issue - capture[:, -1]).max())
    summary["by_site"] = {
        str(s): _counts(split, site == s, task) for s in np.unique(site)
    }
    summary["by_light"] = {
        "day": _counts(split, ~night, task),
        "night": _counts(split, night, task),
    }
    return summary


def group_count(total, fraction):
    """Ceiling of the recipe's decimal proportion, avoiding binary product drift."""
    return math.ceil(total * Fraction(str(fraction)))


def subset(split, fraction, seed):
    """Keep ceil(fraction * group count) whole groups in original row order.

    For a fixed seed the samples nest and are independent of row ordering.
    Fail on a draw without usable labels rather than resampling on targets.
    """
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, Real)
        or not 0 < fraction <= 1
    ):
        raise ValueError("fraction must be in (0, 1]")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    groups = np.unique(split["group"])
    chosen = np.random.default_rng(seed).permutation(groups)[
        : group_count(len(groups), fraction)
    ]
    mask = np.isin(split["group"], chosen)
    sample = {key: value[mask] for key, value in split.items()}
    _require_support(sample)
    return sample
