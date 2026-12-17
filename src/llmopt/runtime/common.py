from __future__ import annotations

import importlib.util
import json
import math
import os
import resource
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


HASH_ENV = {
    "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
}


def limit_resources(request: dict[str, Any]) -> None:
    limits = request["limits"]
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    memory = int(limits["memory_mb"]) * 1024 * 1024
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    cpu = max(1, math.ceil(float(limits["timeout_seconds"])))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    file_limit = max(int(limits["output_limit_bytes"]), 4_000_000)
    resource.setrlimit(resource.RLIMIT_FSIZE, (file_limit, file_limit))
    affinity = limits.get("cpu_affinity")
    if affinity and hasattr(os, "sched_setaffinity"):
        cpus: set[int] = set()
        for piece in affinity.split(","):
            bounds = piece.split("-")
            if len(bounds) == 1:
                cpus.add(int(bounds[0]))
            else:
                cpus.update(range(int(bounds[0]), int(bounds[1]) + 1))
        os.sched_setaffinity(0, cpus)


def read_request(path: Path) -> dict[str, Any]:
    value: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    limit_resources(value)
    return value


def configure_project(request: dict[str, Any]) -> Path:
    project = Path(request["project"]).resolve()
    roots = [str((project / relative).resolve()) for relative in request["import_roots"]]
    sys.path[:0] = roots
    os.chdir(project)
    return project


def load_adapter(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_llmopt_workload", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load workload adapter.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def peak_rss_bytes() -> int:
    if sys.platform.startswith("linux"):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                _, value, unit = line.split()
                if unit != "kB":
                    raise RuntimeError(f"Unexpected VmHWM unit: {unit}")
                return int(value) * 1024
        raise RuntimeError("Linux process status does not expose VmHWM.")
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def peak_rss_method() -> str:
    return "proc-status-VmHWM" if sys.platform.startswith("linux") else "getrusage-ru_maxrss"


def write_result(request: dict[str, Any], value: Any) -> None:
    target = Path(request["output"]) / "result.json"
    text = json.dumps(value, allow_nan=False, ensure_ascii=False)
    if len(text.encode("utf-8")) > request["limits"]["output_limit_bytes"]:
        raise ValueError("Observation exceeds output limit; use a compact task-specific observer.")
    target.write_text(text, encoding="utf-8")
