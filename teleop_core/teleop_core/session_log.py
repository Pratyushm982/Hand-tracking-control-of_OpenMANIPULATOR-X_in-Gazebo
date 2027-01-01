"""JSONL session logs: one file per run, ready for analysis and behaviour cloning.

Line 1: {"type":"meta", "created": iso-time, "arm_id":..., ...metadata (config snapshot,
calibration, clock offset, git hash)}. Every following line: {"type":"tick", ...one control tick}.
numpy arrays and scalars are written as plain lists/numbers.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np


def _plain(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "value") and hasattr(x, "name"):   # Enum
        return x.value
    return x


class SessionLogger:
    def __init__(self, path: str | Path, meta: dict | None = None, arm_id: str = "a1",
                 flush_every: int = 50):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "x", encoding="utf-8", newline="\n")  # never overwrite a run
        self._n = 0
        self._flush_every = max(1, flush_every)
        head = {"type": "meta", "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "arm_id": arm_id}
        head.update(_plain(meta or {}))
        self._write(head)
        self._f.flush()

    @staticmethod
    def new_path(directory: str | Path, arm_id: str = "a1", tag: str = "session") -> Path:
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        return Path(directory) / f"{tag}_{arm_id}_{stamp}.jsonl"

    def _write(self, rec: dict) -> None:
        self._f.write(json.dumps(rec, separators=(",", ":"), allow_nan=True) + "\n")

    def log(self, **record: Any) -> None:
        rec = {"type": "tick"}
        rec.update(_plain(record))
        self._write(rec)
        self._n += 1
        if self._n % self._flush_every == 0:
            self._f.flush()

    def event(self, kind: str, **record: Any) -> None:
        """A rare line of its own type (for example "trial"), written to disk at once."""
        self._write({"type": kind, **_plain(record)})
        self._f.flush()

    @property
    def count(self) -> int:
        return self._n

    def close(self) -> None:
        if not self._f.closed:
            self._f.flush()
            self._f.close()

    def __enter__(self) -> "SessionLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_session(path: str | Path) -> tuple[dict, list[dict]]:
    meta: dict = {}
    ticks: list[dict] = []
    for rec in iter_records(path):
        if rec.get("type") == "meta":
            meta = rec
        elif rec.get("type") == "tick":
            ticks.append(rec)
    return meta, ticks


def iter_records(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    return  # a run killed mid-write leaves a partial last line
