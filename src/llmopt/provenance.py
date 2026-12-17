"""Where and on what a run executed, so reported numbers can be traced and repeated."""
from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Any

# Only these Slurm variables are recorded; the environment can hold secrets.
SLURM_KEYS = (
    "SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_CPUS_ON_NODE",
    "SLURM_JOB_ACCOUNT", "SLURM_CLUSTER_NAME",
)


def slurm_record() -> dict[str, str] | None:
    record = {key: os.environ[key] for key in SLURM_KEYS if key in os.environ}
    return record or None


def host_affinity() -> list[int] | None:
    getter = getattr(os, "sched_getaffinity", None)
    return sorted(getter(0)) if getter else None


def source_revision(source: Path | None = None) -> dict[str, Any] | None:
    """The git commit llmopt was imported from, and whether its tree was modified."""
    root = source or Path(__file__).resolve().parent

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *arguments], capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": commit, "modified": dirty}


def host_record() -> dict[str, Any]:
    return {
        "hostname": platform.node(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
        "host_cpu_affinity": host_affinity(), "slurm": slurm_record(),
        "llmopt_source": source_revision(),
    }
