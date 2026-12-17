from __future__ import annotations

import cProfile
import importlib.metadata
import os
import platform
import pstats
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llmopt.runtime.binding import bound_digest
from llmopt.runtime.timing import BOUND_VALUE, measure_operation
from llmopt.runtime.common import (
    configure_project,
    load_adapter,
    peak_rss_bytes,
    peak_rss_method,
    read_request,
    write_result,
)


def execute(request: dict[str, Any]) -> dict[str, Any]:
    project = configure_project(request)
    # v2 confirmation samples: small objects of many sizes kept alive for the whole action, so
    # object addresses differ from an unpadded process (absent from every other request).
    padding = [tuple([None] * size) for size in range(64) for _ in range(int(request.get("heap_padding") or 0))]
    try:
        return _execute(request, project)
    finally:
        del padding


def _execute(request: dict[str, Any], project: Path) -> dict[str, Any]:
    action = request["action"]
    if action == "environment":
        return {
            "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "machine": platform.machine(), "cpu_count": os.cpu_count(),
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "packages": sorted(
                {f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()}
            ),
            "hash_seed": os.environ.get("PYTHONHASHSEED"),
        }
    if action == "checks":
        command = [sys.executable if item == "{python}" else item for item in request["command"]]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(str(project / item) for item in request["import_roots"])
        completed = subprocess.run(command, cwd=project, env=env, check=False)
        return {"passed": completed.returncode == 0, "returncode": completed.returncode}
    if action in {"contract", "growth", "line_profile"}:
        # v2 contract engine: observes the original before the first model call.
        from llmopt.runtime.contract_probe import run_action

        return run_action(project, Path(request["adapter"]), request)
    adapter = load_adapter(Path(request["adapter"]))
    if action == "small_scope":
        from llmopt.runtime.proxies import execute as small_scope

        return small_scope(project, adapter, request["small_scope"])
    if action == "observe_batch":
        return observe_batch(adapter, project, request)
    if action == "coverage":
        return coverage_batch(adapter, project, request)
    if action == "argument_digests":
        return argument_digests(adapter, project, request)
    case = request["case"]["params"]
    if action == "observe":
        return {"observation": adapter.observe(project, case)}
    operation = adapter.prepare(project, case)
    if not callable(operation):
        raise TypeError("adapter.prepare(project, params) must return a zero-argument callable.")
    if action == "bench":
        if request.get("bind") is True or request["benchmark"].get("bind_timed_outputs") is True:
            # With binding on, every bench (search too) times in the bound regime, so search
            # and validation timings are comparable; only a "bind" request reports a digest.
            measured = measure_operation(
                operation, request["benchmark"], bind=True, snapshot=lambda value: bound_digest(adapter, value))
            snapshot = measured.pop(BOUND_VALUE)
            if request.get("bind") is True:
                measured["binding"] = {**measured["binding"], **snapshot}
            else:
                del measured["binding"]
            return measured
        return measure_operation(operation, request["benchmark"])
    if action == "memory":
        programs = getattr(adapter, "MEMORY_SCOPE", None) == "child-processes"
        if programs:
            from llmopt.runtime.program import reset_program_peaks

            reset_program_peaks()
        result = operation()
        peak = peak_rss_bytes()
        # Digested after the peak is read, so binding never changes the measured memory.
        binding = bound_digest(adapter, result) if request.get("bind") is True else None
        del result
        if programs:
            # Whole programs run in a child interpreter (runtime/program.py): measure that one,
            # from inside it (its own VmHWM), since a child's ru_maxrss inherits the worker's.
            from llmopt.runtime.program import peak_child_rss_bytes, program_peak_rss_bytes

            own = program_peak_rss_bytes()
            measured_memory: dict[str, Any] = {
                "peak_rss_bytes": own, "method": "launcher-VmHWM-at-exit",
                "scope": "the program's own peak RSS (its VmHWM read inside it at exit, or its largest "
                         "waited-for child's ru_maxrss if larger); excludes the worker",
            } if own is not None else {
                "peak_rss_bytes": peak_child_rss_bytes(), "method": "fallback-getrusage-RUSAGE_CHILDREN-ru_maxrss",
                "scope": "FALLBACK (the program reported no peak, e.g. it ended with os._exit): largest child "
                         "ru_maxrss, an upper bound that includes the worker's high-water mark inherited at exec",
            }
            if binding is not None:
                measured_memory["binding"] = binding
            return measured_memory
        measured_memory = {
            "peak_rss_bytes": peak, "method": peak_rss_method(),
            "scope": "worker process lifetime; one prepared operation; excludes child processes",
        }
        if binding is not None:
            measured_memory["binding"] = binding
        return measured_memory
    if action == "profile":
        profiler = cProfile.Profile()
        profiler.runcall(operation)
        stats: Any = pstats.Stats(profiler)
        hotspots = []
        for (filename, line, function), (primitive, total, self_time, cumulative, _) in stats.stats.items():
            try:
                relative = Path(filename).resolve().relative_to(project).as_posix()
            except ValueError:
                continue
            hotspots.append({
                "file": relative, "line": line, "function": function, "calls": total,
                "primitive_calls": primitive, "self_seconds": self_time,
                "cumulative_seconds": cumulative,
            })
        hotspots.sort(key=lambda item: item["cumulative_seconds"], reverse=True)
        return {"hotspots": hotspots[:20]}
    raise ValueError(f"Unsupported worker action: {action}")


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:500]}"


def _exception_limit(exc: BaseException) -> str | None:
    from llmopt.runtime.observations import exception_limit

    return exception_limit(f"{type(exc).__module__}.{type(exc).__qualname__}", str(exc))


def _per_case(request: dict[str, Any], observe_one: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
    """The batch actions' loop: per case in order, ``observe_one``'s fields; an ``error`` (with
    ``limit`` when the exception is a resource limit) when the adapter or the observed code raised;
    or ``skipped`` once ``budget_seconds`` has elapsed, so a batch ends before the executor's
    timeout would kill it. MemoryError is re-raised: after a memory limit the process state is
    suspect, so the whole batch fails and the host retries cases one at a time."""
    budget = request.get("budget_seconds")
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for case in request["cases"]:
        if budget is not None and results and time.perf_counter() - started > budget:
            results.append({"name": case["name"], "skipped": True})
            continue
        try:
            results.append({"name": case["name"], **observe_one(case)})
        except MemoryError:
            raise
        except Exception as exc:
            limit = _exception_limit(exc)
            results.append({"name": case["name"], "error": _error_text(exc), **({"limit": limit} if limit else {})})
    return {"results": results}


# Extended inputs (oracle.Extended, v2): deep recursion runs in a thread with this stack and
# recursion limit. CPython 3.11 needs the large stack (a raised limit on the 8 MB main stack
# segfaults); 3.12+ stops memoized recursion near 3,333 levels whatever the stack. On 3.11-3.13
# this pair ends deeper recursion with RecursionError, never a crash (32 MB already held 10,000
# memoized levels on 3.11); the stack counts toward the worker's address-space limit.
DEEP_STACK_BYTES = 64 * 1024 * 1024
DEEP_RECURSION_LIMIT = 20_000


def memoize_modules(names: list[str]) -> list[Any]:
    """The memoized reference: each module-level function defined in the named modules, rebound
    to ``functools.cache`` of itself, so recursive calls (which resolve the global name) hit the
    cache. Returns the caches, cleared between cases so cases stay independent."""
    import functools
    import importlib
    import inspect

    caches: list[Any] = []
    for name in names:
        module = importlib.import_module(name)
        for attribute, value in list(vars(module).items()):
            if inspect.isfunction(value) and value.__module__ == module.__name__:
                cached = functools.cache(value)
                setattr(module, attribute, cached)
                caches.append(cached)
    return caches


def in_deep_stack(function: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """``function()`` in a thread with DEEP_STACK_BYTES of stack and DEEP_RECURSION_LIMIT."""
    import threading

    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = function()
        except BaseException as exc:  # re-raised in the calling thread
            outcome["error"] = exc

    sys.setrecursionlimit(DEEP_RECURSION_LIMIT)
    threading.stack_size(DEEP_STACK_BYTES)
    thread = threading.Thread(target=target, name="llmopt-deep-stack")
    thread.start()
    threading.stack_size(0)  # threads the observed code starts get the default stack
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    value: dict[str, Any] = outcome["value"]
    return value


def observe_batch(adapter: Any, project: Path, request: dict[str, Any]) -> dict[str, Any]:
    """Observe many cases in this one process (the oracle's batch action, ``_per_case``).

    Per case the SHA-256 digest of the canonical observation (and the observation itself when
    ``full`` is set). Limits are classified here, where they happen
    (``observations.resource_limit``): an item whose observation records one carries ``limit``
    (outside the digest). ``exception_identity`` "type" (v2) digests the observation's normal
    form without exception messages; absent, the digest is of the whole observation, as before.
    Extended inputs (v2; absent from every other request): ``memoize`` names the modules whose
    functions become the memoized reference (the original only), and ``deep_stack`` runs the
    batch in a thread with a large stack and recursion limit (both sides).
    """
    from llmopt.runtime import observations

    full = bool(request.get("full"))
    identity = str(request.get("exception_identity") or "message")
    observations.RECORD_INPUTS = bool(request.get("inputs"))
    caches = memoize_modules(list(request["memoize"])) if request.get("memoize") else []

    def observe_one(case: dict[str, Any]) -> dict[str, Any]:
        for cache in caches:
            cache.cache_clear()
        observations.LAST_INPUTS.clear()
        started = time.perf_counter()
        observation = adapter.observe(project, case["params"])
        item: dict[str, Any] = {"digest": observations.digest(observation, identity),
                                "seconds": time.perf_counter() - started}
        limit = observations.resource_limit(observation)
        if limit:
            item["limit"] = limit
        if full:
            item["observation"] = observation
        if observations.RECORD_INPUTS and observations.LAST_INPUTS:
            item["input"] = observations.LAST_INPUTS[0]
        return item

    if request.get("deep_stack"):
        return in_deep_stack(lambda: _per_case(request, observe_one))
    return _per_case(request, observe_one)


def argument_digests(adapter: Any, project: Path, request: dict[str, Any]) -> dict[str, Any]:
    """The exact input of each case, as a digest, without running project code (held-out inputs).

    ``adapter.observe`` builds the case's input and calls ``capture_call`` (or ``capture_program``),
    which in arguments-only mode raises ``ArgumentsCaptured`` before the call. Per case in order
    (``_per_case``): ``digest`` (None when the adapter never reached a capture), an ``error`` when
    building the input failed, or ``skipped``.
    """
    from llmopt.runtime import observations

    def digest_one(case: dict[str, Any]) -> dict[str, Any]:
        try:
            adapter.observe(project, case["params"])
        except observations.ArgumentsCaptured as captured:
            return {"digest": captured.digest}
        return {"digest": None}

    observations.ARGUMENTS_ONLY = True
    try:
        return _per_case(request, digest_one)
    finally:
        observations.ARGUMENTS_ONLY = False


def coverage_batch(adapter: Any, project: Path, request: dict[str, Any]) -> dict[str, Any]:
    """Which of the given project lines each case executes (the oracle's directed size search).

    The first case is observed once unrecorded, so module-level lines run by the first import
    do not count as executed by it.
    """
    from llmopt.runtime.coverage import record_lines

    targets = {
        str((project / relative).resolve()): set(lines) for relative, lines in request["files"].items()
    }
    names = {str((project / relative).resolve()): relative for relative in request["files"]}
    use_monitoring = request.get("use_monitoring")
    cases = request["cases"]
    if cases:
        try:
            adapter.observe(project, cases[0]["params"])
        except MemoryError:
            raise
        except Exception:
            pass

    def lines_of(case: dict[str, Any]) -> dict[str, Any]:
        hits, _ = record_lines(targets, lambda: adapter.observe(project, case["params"]), use_monitoring=use_monitoring)
        return {"lines": {names[filename]: sorted(lines) for filename, lines in hits.items() if lines}}

    return _per_case(request, lines_of)


def main() -> int:
    request = read_request(Path(sys.argv[1]))
    try:
        result = execute(request)
        write_result(request, {"ok": True, "data": result})
        return 0
    except Exception as exc:
        traceback.print_exc()
        failure: dict[str, Any] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if _exception_limit(exc):
            # Read by the executor (ExecutionError.kind): a resource limit, not a crash.
            failure["kind"] = "limit"
        write_result(request, failure)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
