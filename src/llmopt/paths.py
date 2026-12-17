from __future__ import annotations

import hashlib
import os
import shutil
import stat
from pathlib import Path, PurePosixPath

from llmopt.errors import ConfigurationError
from llmopt.models import ProjectSpec

EXCLUDED = {".git", ".hg", ".svn", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache"}


def relative_path(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (
        not value or path.is_absolute() or "\\" in value or "\x00" in value
        or ":" in value or any(part in {"", ".", ".."} for part in value.split("/"))
        or any(ord(char) < 32 for char in value)
    ):
        raise ValueError(f"Expected a normalized relative POSIX path, got {value!r}.")
    return path


def contained_path(root: Path, value: str, *, must_exist: bool = False) -> Path:
    relative = relative_path(value)
    root = root.resolve()
    candidate = root.joinpath(*relative.parts)
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise ValueError(f"Symlinks are not allowed: {value}")
    resolved = candidate.resolve(strict=must_exist)
    if root not in resolved.parents:
        raise ValueError(f"Path escapes project: {value}")
    return candidate


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def file_hash(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def tree_hashes(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ConfigurationError(f"Symlink found in snapshot: {path}")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = file_hash(path)
    return result


def snapshot_project(root: Path, target: Path, spec: ProjectSpec) -> dict[str, str]:
    if target.exists():
        raise ConfigurationError(f"Snapshot already exists: {target}")
    target.mkdir(parents=True)
    copied: set[str] = set()
    total = 0
    for entry in spec.include:
        source = contained_path(root, entry, must_exist=True)
        paths = [source] if source.is_file() else sorted(source.rglob("*"))
        for path in paths:
            relative = path.relative_to(root)
            if any(part in EXCLUDED for part in relative.parts):
                continue
            if any(part.startswith(".env") for part in relative.parts):
                continue
            if path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}:
                continue
            if path.is_symlink():
                raise ConfigurationError(f"Symlinks are not allowed in snapshots: {relative}")
            if not path.is_file():
                continue
            key = relative.as_posix()
            if key in copied:
                continue
            total += path.stat().st_size
            if total > spec.max_snapshot_bytes or len(copied) >= spec.max_snapshot_files:
                raise ConfigurationError("Snapshot size limit exceeded. Narrow project.include.")
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            os.chmod(destination, 0o444 | (stat.S_IMODE(path.stat().st_mode) & 0o111))
            copied.add(key)
    for required in spec.editable + spec.context:
        if required not in copied:
            raise ConfigurationError(f"Required file not covered by project.include: {required}")
    for folder in [target, *[path for path in target.rglob("*") if path.is_dir()]]:
        os.chmod(folder, 0o755)
    return tree_hashes(target)


def copy_snapshot(source: Path, destination: Path) -> None:
    if destination.exists():
        raise ConfigurationError(f"Candidate directory already exists: {destination}")
    shutil.copytree(source, destination, symlinks=False)
