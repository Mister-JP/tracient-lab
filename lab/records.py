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


def _display(value):
    """JSON in a browser rounds integers outside this range."""
    if isinstance(value, dict):
        return {k: _display(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_display(v) for v in value]
    if type(value) is int and abs(value) >= 2**53:
        return str(value)
    return value


class Window:
    def __init__(self, folder, phase):
        self.folder = folder
        self.state = dict(phase=phase, status="running", trials=[], health={})
        self.start = time.monotonic()
        self.outcome = None
        if phase in ("fit", "exam"):
            self.state["checks"] = "UNKNOWN"
        self.writes = {}
        self.journal = hashlib.sha256()

    def track(self, file):
        name = file.relative_to(self.folder).as_posix()
        if name in self.writes:
            raise ValueError("duplicate artifact")
        self.writes[name] = digest(file)
        return self.writes[name]

    def required(self):
        s = self.state
        needed = set()
        if s["phase"] == "fit":
            for row in s["trials"]:
                prefix = row["id"] + "/"
                names = ["initial.pt", "membership.npy", "val.npz"]
                names.extend(
                    f"epoch-{e}.pt" for e in range(1, row["config"]["epochs"] + 1)
                )
                names.extend(
                    f"probe-{e}.json"
                    for e in {0, 1, row["best"], row["config"]["epochs"]}
                )
                needed.update(prefix + n for n in names)
            needed.update(s["transfer"]["files"])
        elif s["phase"] == "exam":
            needed.update(x + ".npz" for x in s["selected"])
        elif s["phase"] == "suite":
            for stage in s["stages"]:
                for key in ["fit", "exam"] if s["demo"] else ["fit"]:
                    file = f"{stage}/{key}/manifest.json"
                    needed.add(file)
                    verify(self.folder / stage / key, self.writes[file])
        return needed

    def reconcile(self):
        s = self.state
        if set(self.writes) != self.required():
            raise ValueError("incomplete evidence inventory")
        for name, expected in self.writes.items():
            file = self.folder / name
            if file.is_symlink() or not file.is_file() or digest(file) != expected:
                raise ValueError(f"evidence lost or changed: {name}")
        if digest(self.folder / "events.jsonl") != self.journal.hexdigest():
            raise ValueError("journal changed before sealing")
        s["write_digests"] = self.writes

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
        line = (encode(item) + "\n").encode()
        self.journal.update(line)
        with (self.folder / "events.jsonl").open("ab") as f:
            f.write(line)
        raw = encode(self.state)
        save(self.folder / "run.json", raw + "\n")
        template = (ROOT / "lab/window.html").read_text(encoding="utf8")
        refresh = (
            '<meta http-equiv="refresh" content="5">'
            if self.state["status"] == "running"
            else ""
        )
        html = template.replace("<!--refresh-->", refresh).replace(
            "/*payload*/", encode(_display(self.state)).replace("<", r"\u003c")
        )
        save(self.folder / "index.html", html)

    def __exit__(self, kind, error, tb):
        if error is None:
            try:
                self.reconcile()
            except Exception as closure:
                self.__exit__(type(closure), closure, closure.__traceback__)
                raise
            self.state["status"] = "complete"
            if self.outcome is not None:
                self.state["checks"] = self.outcome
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
