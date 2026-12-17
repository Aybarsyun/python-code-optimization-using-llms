from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmopt.errors import ConfigurationError


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


class RunStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        try:
            self.root.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ConfigurationError(f"Output directory already exists: {self.root}") from exc
        os.chmod(self.root, 0o700)
        (self.root / "candidates").mkdir()
        (self.root / "jobs").mkdir()
        self.sequence = 0

    def write(self, name: str, value: Any) -> None:
        atomic_json(self.root / name, value)

    def text(self, name: str, value: str) -> None:
        atomic_text(self.root / name, value)

    def event(self, kind: str, **payload: Any) -> None:
        self.sequence += 1
        record = {
            "sequence": self.sequence,
            "time": datetime.now(timezone.utc).isoformat(),
            "event": kind,
            **payload,
        }
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
