"""Private, append-only events and replaceable local views. Use a trusted local filesystem."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def read(path):
    def distinct(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate JSON key")
        return dict(pairs)

    value = json.loads(path.read_bytes(), object_pairs_hook=distinct)
    encode(value)
    return value


def sha(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint():
    files = [
        ROOT / "run.py",
        ROOT / "requirements.txt",
        *sorted((ROOT / "lab").glob("*.py")),
        ROOT / "lab/window.html",
    ]
    return sha({str(f.relative_to(ROOT)): digest(f) for f in files})


def environment():
    return dict(
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        system=platform.system(),
        machine=platform.machine(),
        release=platform.release(),
        threads=torch.get_num_threads(),
        cuda=torch.version.cuda,
    )


def check_hash(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected SHA-256 in lowercase hex")


def save(path, text):
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def manifest(folder):
    result = {}
    state = read(folder / "run.json")
    # A custodian can add a separately sealed examination to a prepared suite.
    fit_only = state["phase"] == "suite" and state.get("demo") is False
    for f in sorted(folder.rglob("*")):
        relative = f.relative_to(folder)
        if (
            fit_only
            and len(relative.parts) >= 2
            and relative.parts[0] in state["stages"]
            and relative.parts[1] == "exam"
        ):
            continue
        if f.is_symlink():
            raise ValueError("unexpected symlink")
        if f.is_file() and f != folder / "manifest.json":
            result[f.relative_to(folder).as_posix()] = digest(f)
    return result


def verify(folder, expected):
    """Use a digest retained independently of this directory."""
    check_hash(expected)
    file = folder / "manifest.json"
    if file.is_symlink() or digest(file) != expected or read(file) != manifest(folder):
        raise ValueError("artifact verification failed")
    return read(folder / "run.json")


class Window:
    def __init__(self, folder, phase):
        self.folder = folder
        self.state = dict(phase=phase, status="running", trials=[], health={})
        self.start = time.monotonic()

    def __enter__(self):
        self.folder.mkdir(parents=True, mode=0o700)
        self.emit("opened")
        return self

    def emit(self, event, **detail):
        self.state.update(
            updated=datetime.now(timezone.utc).isoformat(),
            seconds=time.monotonic() - self.start,
            event=event,
        )
        item = dict(event=event, utc=self.state["updated"], **detail)
        with (self.folder / "events.jsonl").open("a", encoding="utf8") as f:
            print(encode(item), file=f)
        raw = encode(self.state)
        save(self.folder / "run.json", raw + "\n")
        template = (ROOT / "lab/window.html").read_text(encoding="utf8")
        refresh = (
            '<meta http-equiv="refresh" content="5">'
            if self.state["status"] == "running"
            else ""
        )
        html = template.replace("<!--refresh-->", refresh).replace(
            "/*payload*/", raw.replace("<", r"\u003c")
        )
        save(self.folder / "index.html", html)

    def __exit__(self, kind, error, tb):
        if error is None:
            self.state["status"] = "complete"
        else:
            self.state.update(
                status="failed",
                error=f"{kind.__name__} · {error}",
                failed_after=self.state["event"],
            )
        self.emit(self.state["status"], error=self.state.get("error"))
        save(self.folder / "manifest.json", encode(manifest(self.folder)) + "\n")
        print(
            self.folder,
            self.state["status"],
            digest(self.folder / "manifest.json"),
            file=sys.stderr,
            flush=True,
        )
