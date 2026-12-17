from __future__ import annotations

import gc
import math
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from typing import Any

# The key under which a bound measurement hands the drawn call's snapshot (the ``snapshot``
# callable's return value) to the worker, which removes the key before writing anything.
BOUND_VALUE = "_bound_value"
# OS entropy for the binding draws, the source random.SystemRandom uses. Bound here, when the
# worker imports this module and before any project code is imported, so code under test
# cannot make a draw predictable by patching os.urandom or random afterwards.
_urandom = os.urandom


def _secret_below(entropy: bytes, bound: int) -> int:
    # 64 random bits reduced modulo bound: the bias is at most bound / 2**64.
    return int.from_bytes(entropy, "big") % bound


def _identity(value: Any) -> Any:
    return value


def measure_operation(
    operation: Callable[[], Any], config: dict[str, Any], bind: bool = False,
    snapshot: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Time ``operation`` in calibrated batches.

    Without ``bind`` this is v1's timer, unchanged: each call's result is dropped inside the
    timed loop.

    With ``bind`` ("timed = checked"), every batch (calibration, warmups and values) runs the
    same batch function, which appends every call's result to a list the harness owns; the
    list is released only after the batch's timer has stopped. Nothing is decided before or
    during a batch: there is no secret position, no "kept" call and no variable named or
    valued by a draw while code under test runs. After each warmup and values batch ends
    (timer stopped), one of its calls is drawn from OS entropy (os.urandom, as
    random.SystemRandom does) and that call's retained result is passed to ``snapshot`` at
    once, before the operation runs again, so a later call cannot rewrite it; then the
    batch's results are released. After the LAST batch, one values batch is drawn the same
    way, and its snapshot is returned under ``BOUND_VALUE`` with ``binding`` =
    ``{"batch", "call", "loops"}``. Every batch has identical code, frames and retained
    references, so the reported values are timed in one regime and the drawn call is a
    uniformly random call of the values batches, independent of everything code under test
    could observe before it returned.

    ``snapshot`` (the worker passes the binding digest) defaults to the identity, which
    keeps the raw object and so does not protect it against later mutation: tests only.

    Threat model: a candidate whose values-batch calls return a result that differs from the
    checked observation on a fraction ``p`` of calls is caught in a process with probability
    ``p``, whatever it learns from frames, reference counts, weak references or timing,
    because each draw happens after the calls it chooses from have returned. Out of scope:
    code that acts outside its own calls (threads, signal handlers, finalizers, gc callbacks)
    or that patches the worker or this module (sys.modules, monkeypatching llmopt); local
    mode runs model code unsandboxed anyway, and the introspection scan flags the common
    forms (integrity.py).
    """
    target = float(config["min_time_seconds"])
    maximum = int(config["max_loops"])
    # Bound path only: the last batch's result list, held until after its timer stopped.
    retained: list[list[Any]] = []
    take = snapshot if snapshot is not None else _identity

    if not bind:
        def batch(loops: int) -> float:
            start = time.perf_counter_ns()
            for _ in range(loops):
                operation()
            elapsed = (time.perf_counter_ns() - start) / 1_000_000_000
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("Timer returned a non-positive or non-finite duration.")
            return elapsed
    else:
        # One batch function for every batch. The list outlives the timed loop, so no
        # result is freed while the timer runs; the caller drops it after the timer stops.
        def batch(loops: int) -> float:
            results: list[Any] = []
            append = results.append
            start = time.perf_counter_ns()
            for _ in range(loops):
                append(operation())
            elapsed = (time.perf_counter_ns() - start) / 1_000_000_000
            retained.append(results)
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("Timer returned a non-positive or non-finite duration.")
            return elapsed

    def drawn(loops: int) -> tuple[int, Any]:
        # After the batch's timer stopped: draw one of its calls, snapshot that call's result
        # before the operation runs again, then release the batch's results.
        results = retained.pop()
        if len(results) != loops:
            raise RuntimeError("A bound batch did not retain one result per call.")
        call = _secret_below(_urandom(8), loops)
        taken = take(results[call])
        del results
        return call, taken

    def timed(loops: int) -> float:
        seconds = batch(loops)
        retained.clear()
        return seconds

    loops = 1
    calibration = []
    for _ in range(30):
        duration = timed(loops) if bind else batch(loops)
        calibration.append({"loops": loops, "seconds": duration})
        if duration >= target:
            break
        if loops >= maximum:
            raise RuntimeError("Calibration hit max_loops before min_time_seconds; increase max_loops.")
        loops = min(maximum, max(loops + 1, min(loops * 10, math.ceil(loops * target / duration * 1.1))))
    else:
        raise RuntimeError("Timing calibration did not converge.")
    count = int(config["values_per_process"])
    binding: dict[str, Any] | None = None
    if bind:
        warmups = []
        for _ in range(int(config["warmups"])):
            warmups.append(batch(loops) / loops)
            drawn(loops)  # the same post-batch step as a values batch; discarded
        values = []
        draws: list[tuple[int, Any]] = []
        for _ in range(count):
            values.append(batch(loops) / loops)
            draws.append(drawn(loops))
        # After the last batch: which values batch's snapshot is reported.
        position = _secret_below(_urandom(8), count)
        call, taken = draws[position]
        del draws
        binding = {"batch": position, "call": call, "loops": loops}
    else:
        warmups = [batch(loops) / loops for _ in range(int(config["warmups"]))]
        values = [batch(loops) / loops for _ in range(count)]
    result: dict[str, Any] = {
        "engine": "builtin", "seconds": statistics.median(values), "values": values,
        "loops": loops, "warmups": warmups, "calibration": calibration,
        "metadata": {
            "python": sys.version, "platform": platform.platform(),
            "timer": time.get_clock_info("perf_counter").implementation,
            "timer_resolution": time.get_clock_info("perf_counter").resolution,
            "gc_enabled": gc.isenabled(), "hash_seed": os.environ.get("PYTHONHASHSEED"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        },
    }
    if binding is not None:
        result["binding"] = binding
        result[BOUND_VALUE] = taken
    return result
