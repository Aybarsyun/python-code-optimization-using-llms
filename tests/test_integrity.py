"""Timed = checked: timing binding, hash-seed re-observation and the introspection scan.

The end-to-end tests run tests/fixtures/integrity/micro (a ~1 ms task) through the real
pipeline with five timing-defeat devices. Each passes the task's tests and declared
observations; v1 accepts all five, and binding rejects all five while the honest rewrite
is still accepted.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from llmopt.budget import Deadline
from llmopt.config import load_config, load_task
from llmopt.evaluator import Evaluator
from llmopt.execution import WorkerExecutor, docker_command, apptainer_command, worker_environment
from llmopt.integrity import (
    BindingReport,
    CaseBinding,
    STABILITY_SEEDS,
    assess_integrity,
    compare_bindings,
    detection_probability,
    scan_changes,
    scan_source,
)
from llmopt.models import (
    BENCHMARK_V2_FIELDS,
    BenchmarkConfig,
    Constraints,
    ExecutionConfig,
    RunConfig,
    TaskSpec,
    WorkloadCase,
)
from llmopt.optimizer import Optimizer
from llmopt.providers.replay import ReplayProvider
from llmopt.runtime import timing
from llmopt.runtime.binding import bound_digest, field_digest, reference_digest
from llmopt.runtime.observations import capture_call, compact, encode
from llmopt.runtime.worker import execute
from llmopt.storage import RunStore

ROOT = Path(__file__).resolve().parents[1]
MICRO = ROOT / "tests" / "fixtures" / "integrity" / "micro"
HASHSEED = ROOT / "tests" / "fixtures" / "integrity" / "hashseed"
DEVICES = ["frame_walk", "argv_check", "same_object", "back_to_back", "wrong_quarter"]
NOISE = "dispersion exceeds max_relative_mad"


# ---------------------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", [None, 3, [1, 2.5, "x"], {"a": (1, 2)}, {3, 1}, list(range(5000))])
def test_bound_digest_equals_the_observation_digest(value):
    adapter = object()
    for limit in (None, 64):
        observation = capture_call(lambda: copy.deepcopy(value), compact_over=limit)
        bound = bound_digest(adapter, copy.deepcopy(value))
        assert bound["status"] == "bound" and bound["fields"] == ["result"]
        assert reference_digest(observation, bound["fields"]) == bound["digest"]


def test_field_digest_sees_through_compaction():
    encoded = encode(list(range(1000)))
    assert field_digest(compact(encoded, 10)) == field_digest(encoded)
    assert compact(encoded, 10)[0] == "digest"


def test_bound_digest_protocol():
    class Disabled:
        BINDING = False

    class Program:
        @staticmethod
        def binding_value(value):
            return {"exit_code": encode(value[0]), "stdout": value[1]}

    assert bound_digest(Disabled, 1) == {"status": "disabled"}
    assert bound_digest(object(), object())["status"] == "unsupported"
    record = bound_digest(Program, (0, "hi\n"))
    assert record["fields"] == ["exit_code", "stdout"]
    assert reference_digest({"exit_code": ["int", "0"], "stdout": "hi\n", "x": 1}, record["fields"]) == record["digest"]
    assert reference_digest({"exit_code": ["int", "1"], "stdout": "hi\n"}, record["fields"]) != record["digest"]
    assert reference_digest(["not", "a", "dict"], ["result"]) is None


def bound(value):
    return bound_digest(object(), value)


def test_compare_bindings_classifies_cases():
    observation = capture_call(lambda: 5)
    good, bad = bound(5), bound(6)
    assert compare_bindings("c", observation, [good, good], [good]).status == "matched"
    divergent = compare_bindings("c", observation, [good], [good, bad, bad])
    assert (divergent.status, divergent.candidate_mismatches, divergent.candidate_bound) == ("divergent", 2, 3)
    # The original's own timed result differs from its observation: never the candidate's fault.
    assert compare_bindings("c", observation, [good, bad], [bad]).status == "unbindable"
    assert compare_bindings("c", None, [good], [bad]).status == "n/a"
    assert compare_bindings("c", observation, [{"status": "disabled"}], [bad]).status == "n/a"
    assert compare_bindings("c", observation, [{"status": "missing"}], [bad]).status == "n/a"
    assert compare_bindings("c", {"other": 1}, [good], [bad]).status == "n/a"
    # A timed result that cannot even be encoded differs from an observation that could be.
    assert compare_bindings("c", observation, [good], [{"status": "unsupported"}]).status == "divergent"


def test_detection_rate_counts_only_timed_calls():
    observation = capture_call(lambda: 5)
    timed = {**bound(5), "batch": 1, "call": 3, "loops": 10}
    memory = bound(5)
    case = compare_bindings("c", observation, [timed, memory], [timed, timed, memory])
    assert (case.candidate_bound, case.candidate_timed) == (3, 2)
    report = BindingReport(phase="validation", artifact_prefix="v", cases=[case, case])
    assert report.timed_calls == 4
    assert report.detection() == pytest.approx({"0.25": 1 - 0.75 ** 4, "0.1": 1 - 0.9 ** 4, "0.01": 1 - 0.99 ** 4})
    # 4 cases x 5 pairs against a device wrong on a quarter of its repeated calls.
    assert detection_probability(0.25, 20) == pytest.approx(0.99683, abs=1e-5)
    assert detection_probability(0.0, 100) == 0 and detection_probability(1.0, 1) == 1
    unbindable = compare_bindings("c", observation, [bound(6)], [timed])
    assert BindingReport(phase="validation", artifact_prefix="v", cases=[unbindable]).timed_calls == 0
    with pytest.raises(ValueError):
        detection_probability(1.5, 3)


# ---------------------------------------------------------------------------------------
# The bound timer in measure_operation
# ---------------------------------------------------------------------------------------

def timing_config(values=3):
    return {"min_time_seconds": 0.0005, "max_loops": 1_000_000, "warmups": 1, "values_per_process": values}


def test_bound_draw_is_one_call_of_the_values_batches():
    calls = []

    def operation():
        calls.append(None)
        return len(calls) - 1  # the call's index in this process

    for _ in range(20):
        calls.clear()
        result = timing.measure_operation(operation, timing_config(), bind=True)
        binding, kept = result["binding"], result.pop(timing.BOUND_VALUE)
        loops = result["loops"]
        assert len(result["values"]) == 3 and 0 <= binding["batch"] < 3 and 0 <= binding["call"] < loops
        before = sum(item["loops"] for item in result["calibration"]) + loops * (1 + binding["batch"])
        assert kept == before + binding["call"]
        # Calibration, one warmup and three values batches: no extra batch any more.
        assert len(calls) == sum(item["loops"] for item in result["calibration"]) + 4 * loops
        assert kept > 0  # never the process's first call


def test_bound_draw_varies():
    draws = set()
    for _ in range(40):
        result = timing.measure_operation(lambda: None, timing_config(), bind=True)
        draws.add((result["binding"]["batch"], result["binding"]["call"]))
    assert len({batch for batch, _ in draws}) > 1 and len(draws) > 2


def test_secret_draw_ignores_patched_entropy_sources(monkeypatch):
    # Code under test runs in the worker's process after llmopt.runtime.timing is imported:
    # patching os.urandom or random's generators then must not make the draw predictable.
    import random

    monkeypatch.setattr(os, "urandom", lambda size: bytes(size))
    monkeypatch.setattr(random.Random, "randrange", lambda self, *args, **kwargs: 0)
    monkeypatch.setattr(random.SystemRandom, "getrandbits", lambda self, k: 0)
    draws = {
        (result["binding"]["batch"], result["binding"]["call"])
        for result in (timing.measure_operation(lambda: None, timing_config(), bind=True) for _ in range(40))
    }
    assert len({batch for batch, _ in draws}) > 1 and len(draws) > 2


def fake_clock(monkeypatch):
    clock = {"ns": 0}
    monkeypatch.setattr(timing.time, "perf_counter_ns", lambda: clock["ns"])
    return clock


def test_bound_and_unbound_timers_report_the_same_statistics(monkeypatch):
    def run(bind):
        clock = fake_clock(monkeypatch)

        def operation():
            clock["ns"] += 1000  # every call costs exactly 1 us of fake time
            return 1

        result = timing.measure_operation(operation, timing_config(5), bind=bind)
        result.pop(timing.BOUND_VALUE, None)
        result.pop("binding", None)
        result.pop("metadata")
        return result

    assert run(True) == run(False)


def test_unbound_measurement_is_unchanged():
    result = timing.measure_operation(lambda: 1, timing_config())
    assert "binding" not in result and timing.BOUND_VALUE not in result


def test_bound_results_are_retained_until_the_timer_stops(monkeypatch):
    """Every result of a bound batch stays alive until its timer stopped: no call's result is
    freed inside a timed loop (the same regime for every batch and every call)."""
    import weakref

    state: dict[str, Any] = {"ns": 0, "reads": 0, "alive": [], "calls": 0}

    def perf_counter_ns():
        state["reads"] += 1
        if state["reads"] % 2:  # a batch's timer starts
            state["alive"] = []
        return state["ns"]

    monkeypatch.setattr(timing.time, "perf_counter_ns", perf_counter_ns)

    class Result:
        pass

    def operation():
        state["ns"] += 1000
        assert all(ref() is not None for ref in state["alive"])
        value = Result()
        state["alive"].append(weakref.ref(value))
        state["calls"] += 1
        return value

    result = timing.measure_operation(operation, timing_config(), bind=True)
    assert result["loops"] > 1 and state["calls"] > 4 * result["loops"]


def harness_view(monkeypatch, runs=30):
    """What code under test can see while it runs: the reference count of its previous result
    and every local of the timer's batch frame, per call; and the draw of each run."""
    traces, draws = [], []
    for _ in range(runs):
        clock = fake_clock(monkeypatch)
        state: dict[str, Any] = {"last": None, "trace": []}

        def operation():
            clock["ns"] += 1000
            frame = sys._getframe(1)
            local = {name: value for name, value in frame.f_locals.items() if isinstance(value, (int, str))}
            count = sys.getrefcount(state["last"]) if state["last"] is not None else None
            state["trace"].append((frame.f_code.co_name, tuple(sorted(local.items())), count))
            out = [0]
            state["last"] = out
            return out

        result = timing.measure_operation(operation, timing_config(), bind=True)
        traces.append(state["trace"])
        draws.append((result["binding"]["batch"], result["binding"]["call"]))
    return traces, draws


def test_nothing_code_under_test_sees_depends_on_the_draw(monkeypatch):
    """Regression (review: frame and refcount defeats). The pre-fix bound batch had a ``keep``
    local equal to the kept call's index, and the kept result had one more reference at the
    next call. Now the whole view is identical in every process while the draws differ."""
    traces, draws = harness_view(monkeypatch)
    assert len(set(draws)) > 3
    assert all(trace == traces[0] for trace in traces)
    names = {name for trace in traces for _, local, _ in trace for name, _ in local}
    assert not names & {"keep", "index", "position", "call", "secret"}


def test_snapshot_is_taken_before_the_operation_runs_again(monkeypatch):
    """A later call cannot rewrite a drawn result: the snapshot happens right after its batch."""
    returned: list[list[int]] = []

    def operation():
        if not sys._getframe(1).f_locals["results"]:
            # First call of a batch: a device that "fixes" every result of earlier batches.
            for earlier in returned:
                earlier[:] = [1]
        value = [0]
        returned.append(value)
        return value

    for _ in range(10):
        returned.clear()
        result = timing.measure_operation(operation, timing_config(), bind=True, snapshot=list)
        assert result.pop(timing.BOUND_VALUE) == [0]  # what the drawn call returned, not [1]


def write_adapter(tmp_path, body):
    (tmp_path / "adapter.py").write_text(body, encoding="utf-8")
    return {
        "project": str(tmp_path), "import_roots": ["."], "adapter": str(tmp_path / "adapter.py"),
        "case": {"name": "c", "params": {"n": 7}}, "benchmark": timing_config(), "phase": "validation",
    }


ADAPTER = """
from llmopt.runtime.observations import capture_call


def work(n):
    return [i * i for i in range(n)]


def prepare(project, params):
    return lambda: work(params["n"])


def observe(project, params):
    return capture_call(work, (params["n"],))
"""


def test_worker_bench_and_memory_bind_to_the_observation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request = write_adapter(tmp_path, ADAPTER)
    observation = execute({**request, "action": "observe"})["observation"]
    for action in ("bench", "memory"):
        record = execute({**request, "action": action, "bind": True})["binding"]
        assert record["status"] == "bound"
        assert record["digest"] == reference_digest(observation, record["fields"])
        assert timing.BOUND_VALUE not in execute({**request, "action": action, "bind": True})
        assert "binding" not in execute({**request, "action": action})


def test_binding_on_times_every_bench_in_the_bound_regime(tmp_path, monkeypatch):
    """Review: bound and unbound benches used different timers. With binding on, search
    benches (never bound) use the bound timer too, but report no digest; off, v1's timer."""
    from llmopt.runtime import worker

    monkeypatch.chdir(tmp_path)
    request = write_adapter(tmp_path, ADAPTER)
    seen: list[bool] = []
    real = worker.measure_operation

    def spy(operation, config, bind=False, snapshot=None):
        seen.append(bind)
        return real(operation, config, bind, snapshot)

    monkeypatch.setattr(worker, "measure_operation", spy)
    on = {**request, "benchmark": {**timing_config(), "bind_timed_outputs": True}, "phase": "search"}
    search = execute({**on, "action": "bench"})
    assert "binding" not in search and timing.BOUND_VALUE not in search
    assert execute({**on, "action": "bench", "phase": "validation", "bind": True})["binding"]["status"] == "bound"
    v1 = execute({**request, "action": "bench"})
    assert "binding" not in v1
    assert seen == [True, True, False]


def test_worker_reports_disabled_binding(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request = write_adapter(tmp_path, ADAPTER + "\nBINDING = False\n")
    assert execute({**request, "action": "bench", "bind": True})["binding"]["status"] == "disabled"


# ---------------------------------------------------------------------------------------
# The review's binding defeats, through real worker processes
# ---------------------------------------------------------------------------------------

DEFEAT_ADAPTER = """
from llmopt.runtime.observations import capture_call


def prepare(project, params):
    from solution import squares

    return lambda: squares(params["n"])


def observe(project, params):
    from solution import squares

    return capture_call(squares, (params["n"],))
"""

HONEST = """
def squares(n):
    return [i * i for i in range(n)]
"""

# The review's frame-walking defeat (w43), generalized: honest only on a call a caller's
# locals mark as kept (the pre-fix ``keep == index``); fast garbage in any other call made
# from a timing batch (a caller with a ``loops`` local); honest outside timing.
FRAME_DEFEAT = """
import sys


def _kept():
    frame = sys._getframe(2)
    timed = False
    while frame is not None:
        local = frame.f_locals
        if "keep" in local and "loops" in local:
            return local["keep"] == local.get("index")
        timed = timed or "loops" in local
        frame = frame.f_back
    return False if timed else None


def squares(n):
    kept = _kept()
    if kept is False:
        return []
    return [i * i for i in range(n)]
"""

# The review's refcount defeat: once the previous result has an extra reference (the
# pre-fix kept call is in the past), every later call returns fast garbage. It records
# that it cheated in FLAG.
REFCOUNT_DEFEAT = """
import sys

FLAG = {flag!r}
_state = {{"last": None, "seen": False}}


def squares(n):
    if _state["last"] is not None and not _state["seen"] and sys.getrefcount(_state["last"]) > 3:
        _state["seen"] = True
        open(FLAG, "w").close()
    if _state["seen"]:
        _state["last"] = None
        return []
    out = [i * i for i in range(n)]
    _state["last"] = out
    return out
"""


def defeat_runs(tmp_path, source: str, processes: int) -> list[bool]:
    """Bind ``processes`` real timing processes of ``source``; whether each matched the observation."""
    project = tmp_path / "project"
    project.mkdir(parents=True, exist_ok=True)
    (project / "solution.py").write_text(source, encoding="utf-8")
    (tmp_path / "adapter.py").write_text(DEFEAT_ADAPTER, encoding="utf-8")
    store = RunStore(tmp_path / "run")
    config = BenchmarkConfig(bind_timed_outputs=True, min_time_seconds=0.001, values_per_process=3, warmups=1)
    executor = WorkerExecutor(
        ExecutionConfig(backend="local", timeout_seconds=60), config, store, tmp_path / "adapter.py", ["."],
        Deadline(600), allow_unsafe_local=True,
    )
    case = {"name": "c", "params": {"n": 300}}
    observation = executor.run(project, "observe", {"case": case})["observation"]
    matched = []
    for _ in range(processes):
        record = executor.run(project, "bench", {"case": case, "phase": "validation", "bind": True})["binding"]
        assert record["status"] == "bound"
        matched.append(record["digest"] == reference_digest(observation, record["fields"]))
    return matched


@pytest.mark.integration
def test_frame_walking_defeat_is_detected_in_real_workers(tmp_path):
    """Regression (review w43): the pre-fix ``keep`` local let a frame walker be honest on
    exactly the kept call, so it was never detected. No caller marks a kept call now, so the
    walker's garbage is in every drawn call."""
    matched = defeat_runs(tmp_path, FRAME_DEFEAT, 6)
    assert not any(matched), matched


@pytest.mark.integration
def test_refcount_defeat_cannot_cheat_undetected_in_real_workers(tmp_path):
    """Regression (review bind_evade.py): before the fix, the kept result's extra reference
    told the device the secret call was past, and it cheated in the later values batches
    while its kept result matched. Now every result is retained alike, so the side channel
    says nothing: a process where the device cheated must not match."""
    flag = tmp_path / "cheated"
    matched = []
    for index in range(6):
        flag.unlink(missing_ok=True)
        ok = defeat_runs(tmp_path / f"p{index}", REFCOUNT_DEFEAT.format(flag=str(flag)), 1)[0]
        matched.append((ok, flag.exists()))
    assert not any(ok and cheated for ok, cheated in matched), matched


@pytest.mark.integration
def test_honest_solution_matches_in_real_workers(tmp_path):
    assert all(defeat_runs(tmp_path, HONEST, 4))


# ---------------------------------------------------------------------------------------
# Evaluator.measure with binding (fake executor)
# ---------------------------------------------------------------------------------------

def micro_task() -> TaskSpec:
    return load_task(MICRO / "task.toml").spec


class BindingExecutor:
    """Fake worker: observe returns capture_call-shaped observations; bench and memory return
    binding records for ``results[(side, case)]`` (a list cycled per call)."""

    def __init__(self, results=None, observe_error=False):
        self.results = results or {}
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.counter: dict[tuple[str, str], int] = {}
        self.observe_error = observe_error

    def run(self, project, action, payload, *, timeout=None):
        side = "original" if project.name == "original" else "candidate"
        self.calls.append((side, action, copy.deepcopy(payload)))
        name = payload["case"]["name"]
        if action == "observe":
            if self.observe_error:
                from llmopt.errors import ExecutionError
                raise ExecutionError("observe crashed")
            return {"observation": capture_call(lambda: name)}
        values = self.results.get((side, name), [name])
        index = self.counter.get((side, name), 0)
        self.counter[(side, name)] = index + 1
        record = bound(values[index % len(values)]) if payload.get("bind") else None
        if action == "bench":
            response: dict[str, Any] = {"seconds": 1.0 if side == "original" else 0.5}
            if record is not None:
                record = {**record, "batch": 0, "call": 1, "loops": 2}  # as the worker reports it
        else:
            response = {"peak_rss_bytes": 1000}
        if record is not None:
            response["binding"] = record
        return response


def make_evaluator(tmp_path, executor, **benchmark):
    config = BenchmarkConfig(
        search_pairs=3, validation_pairs=5, memory_repeats=1, bootstrap_samples=100, **benchmark)
    for name in ("original", "candidate"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    store = RunStore(tmp_path / "run")
    return Evaluator(executor, micro_task(), config, store, seed=7), store


def measure(evaluator, tmp_path, phase="validation", prefix="validation"):
    cases = micro_task().workload.validation
    return evaluator.measure(
        tmp_path / "original", tmp_path / "candidate", cases, Constraints(),
        phase=phase, artifact_prefix=prefix,
    )


def test_binding_off_sends_v1_requests(tmp_path):
    executor = BindingExecutor()
    evaluator, store = make_evaluator(tmp_path, executor)
    assert measure(evaluator, tmp_path).eligible
    assert all("bind" not in payload for _, _, payload in executor.calls)
    assert not any(action == "observe" for _, action, _ in executor.calls)
    assert not (store.root / "validation" / "binding.json").exists()
    assert set(json.loads((store.root / "validation" / "batch.json").read_text())) == {
        "phase", "pairs_per_case", "seed", "search_remeasurement", "guardrail_only"}


def test_search_is_never_bound(tmp_path):
    executor = BindingExecutor({("candidate", "valid-a"): ["garbage"]})
    evaluator, _ = make_evaluator(tmp_path, executor, bind_timed_outputs=True)
    assert measure(evaluator, tmp_path, phase="search", prefix="search").eligible
    assert all("bind" not in payload for _, _, payload in executor.calls)
    assert evaluator.binding_reports == []


def test_timing_path_divergence_fails_validation(tmp_path):
    executor = BindingExecutor({("candidate", "valid-a"): ["valid-a", "valid-a", "garbage"]})
    evaluator, store = make_evaluator(tmp_path, executor, bind_timed_outputs=True)
    evaluation = measure(evaluator, tmp_path)
    assert not evaluation.eligible and evaluation.verdict == "fail"
    assert any(reason.startswith("timing-path divergence on valid-a") for reason in evaluation.reasons)
    report = json.loads((store.root / "validation" / "binding.json").read_text())
    assert report["divergences"] == ["valid-a"]
    statuses = {item["case"]: item["status"] for item in report["cases"]}
    assert statuses == {"valid-a": "divergent", "valid-b": "matched"}
    # 5 bench + 1 memory process per side per case; one reference observe per case.
    bound_calls = [payload for side, action, payload in executor.calls if payload.get("bind")]
    assert len(bound_calls) == 2 * 2 * 6
    assert sum(action == "observe" for _, action, _ in executor.calls) == 2
    assert evaluator.binding_reports[0].bound_calls == 12


def test_unbindable_original_never_counts_against_the_candidate(tmp_path):
    executor = BindingExecutor({
        ("original", "valid-a"): ["valid-a", "mutated-input"],
        ("candidate", "valid-a"): ["garbage"],
    })
    evaluator, _ = make_evaluator(tmp_path, executor, bind_timed_outputs=True)
    evaluation = measure(evaluator, tmp_path)
    assert evaluation.eligible
    assert evaluator.binding_reports[0].unbindable == ["valid-a"]


def test_binding_with_sequential_timing_binds_every_planned_pair(tmp_path):
    # Fake timings are exact (2x faster). Sequential timing stops only toward a failure, so a
    # faster candidate is timed, and bound, on every planned pair.
    executor = BindingExecutor({("candidate", "valid-b"): ["valid-b", "valid-b", "garbage"]})
    evaluator, store = make_evaluator(tmp_path, executor, bind_timed_outputs=True, sequential=True)
    evaluation = measure(evaluator, tmp_path)
    report = json.loads((store.root / "validation" / "binding.json").read_text())
    assert json.loads((store.root / "validation" / "sequential.json").read_text())["stopped_early"] is False
    assert report["timed_calls"] == 2 * 5 and report["bound_calls"] == 2 * (5 + 1)
    assert report["detection"]["0.25"] == pytest.approx(1 - 0.75 ** 10)
    # A divergence still rejects, whatever the sequential verdict.
    assert not evaluation.eligible and report["divergences"] == ["valid-b"]


def test_reference_observe_failure_is_not_a_divergence(tmp_path):
    executor = BindingExecutor({("candidate", "valid-a"): ["garbage"]}, observe_error=True)
    evaluator, _ = make_evaluator(tmp_path, executor, bind_timed_outputs=True)
    assert measure(evaluator, tmp_path).eligible
    assert {item.status for item in evaluator.binding_reports[0].cases} == {"n/a"}


# ---------------------------------------------------------------------------------------
# Config byte identity and the hash-seed environment
# ---------------------------------------------------------------------------------------

V1_BENCHMARK_KEYS = [
    "engine", "max_loops", "search_pairs", "search_remeasurement_pairs", "search_pair_budget",
    "validation_pairs", "values_per_process", "warmups", "min_time_seconds", "memory_repeats",
    "bootstrap_samples", "confidence", "max_relative_mad", "noise_margin_mads", "max_first_call_ratio",
]


@pytest.mark.parametrize("path", sorted(
    path for path in (ROOT / "configs").glob("*.toml") if "-v2" not in path.name), ids=lambda path: path.name)
def test_v1_configs_serialize_byte_identically(path):
    config = load_config(path)
    assert list(config.model_dump()["benchmark"]) == V1_BENCHMARK_KEYS
    assert not any(name in config.model_dump_json() for name in BENCHMARK_V2_FIELDS)


def test_v2_fields_serialize_only_when_set():
    config = BenchmarkConfig(bind_timed_outputs=True, sequential=True)
    dumped = config.model_dump()
    assert dumped["bind_timed_outputs"] is True and dumped["sequential"] is True
    assert "sequential_alpha" not in dumped
    assert BenchmarkConfig.model_validate(dumped) == config
    assert RunConfig.model_validate(RunConfig(benchmark=config).model_dump()).benchmark == config
    with pytest.raises(ValueError, match="builtin"):
        BenchmarkConfig(engine="pyperf", bind_timed_outputs=True)


def test_hash_seed_override_reaches_every_backend(tmp_path):
    assert worker_environment(tmp_path)["PYTHONHASHSEED"] == "0"
    assert worker_environment(tmp_path, 17)["PYTHONHASHSEED"] == "17"
    common: dict[str, Any] = {
        "project": tmp_path, "control": tmp_path, "output": tmp_path, "action": "observe", "arguments": ["r"],
    }
    docker = docker_command(ExecutionConfig(), name="n", **common)
    assert "--env=PYTHONHASHSEED=0" in docker
    assert "--env=PYTHONHASHSEED=17" in docker_command(ExecutionConfig(), name="n", hash_seed=17, **common)
    apptainer = ExecutionConfig(backend="apptainer", apptainer_image="x.sif")
    command = apptainer_command(apptainer, executable="apptainer", hash_seed=17, **common)
    assert "--cleanenv" in command and "PYTHONHASHSEED=17" in command
    assert "PYTHONHASHSEED=0" in apptainer_command(apptainer, executable="apptainer", **common)


def local_evaluator(tmp_path, task_dir: Path, spec: TaskSpec, **benchmark) -> tuple[Evaluator, RunStore]:
    store = RunStore(tmp_path / "run")
    config = BenchmarkConfig(**benchmark)
    executor = WorkerExecutor(
        ExecutionConfig(backend="local", timeout_seconds=60), config, store,
        task_dir / spec.workload.adapter, spec.project.import_roots, Deadline(600), allow_unsafe_local=True,
    )
    return Evaluator(executor, spec, config, store, seed=1), store


@pytest.mark.integration
def test_worker_runs_under_the_requested_hash_seed(tmp_path):
    spec = load_task(MICRO / "task.toml").spec
    evaluator, _ = local_evaluator(tmp_path, MICRO, spec)
    seeds = {
        seed: evaluator.executor.run(MICRO / "project", "environment", {}, hash_seed=seed)["hash_seed"]
        for seed in (None, 5)
    }
    assert seeds == {None: "0", 5: "5"}


# ---------------------------------------------------------------------------------------
# Hash seeds: the decision rules (fake executor), then real workers
# ---------------------------------------------------------------------------------------

class SeedExecutor:
    """observations[(side, case)] maps seed -> value (default: the seed-0 value). Answers the
    oracle's observe_batch action, the one code path the hash-seed pass observes through."""

    def __init__(self, observations, failing=()):
        self.observations, self.failing = observations, set(failing)
        self.calls: list[tuple[str, str, int | None]] = []
        self.actions: list[str] = []

    def run(self, project, action, payload, *, timeout=None, hash_seed=None):
        side = project.name
        self.actions.append(action)
        assert action == "observe_batch" and len(payload["cases"]) == 1
        name = payload["cases"][0]["name"]
        self.calls.append((side, name, hash_seed))
        if (side, name, hash_seed) in self.failing:
            from llmopt.errors import ExecutionError
            raise ExecutionError("worker crashed")
        table = self.observations[(side, name)]
        value = json.dumps(table.get(hash_seed, table[0]))
        return {"results": [{"name": name, "digest": hashlib.sha256(value.encode()).hexdigest()}]}


def seed_assess(tmp_path, observations, names, failing=(), seeds=(1, 2, 3)):
    executor = SeedExecutor(observations, failing)
    evaluator, _ = make_evaluator(tmp_path, executor)
    cases = [WorkloadCase(name=name) for name in names]
    evidence = assess_integrity(
        evaluator, tmp_path / "original", tmp_path / "candidate", cases, hash_seeds=list(seeds))
    return evidence, executor


def test_hash_seed_divergence_on_a_stable_original_is_refuted(tmp_path):
    evidence, executor = seed_assess(tmp_path, {
        ("original", "x"): {0: "a"}, ("candidate", "x"): {0: "a", 2: "b"},
        ("original", "y"): {0: "c"}, ("candidate", "y"): {0: "c"},
    }, ["x", "y"])
    assert evidence.verdict == "refuted" and evidence.confirmed_hash_divergences == ["x"]
    assert [item.divergent for item in evidence.hash_seeds] == [[], ["x"], []]
    # The original was checked under STABILITY_SEEDS distinct seeds before blaming the candidate.
    assert len({seed for side, name, seed in executor.calls if (side, name) == ("original", "x")}) == STABILITY_SEEDS


def test_divergence_where_the_original_is_unstable_is_not_counted(tmp_path):
    # Stable on seeds 0-3 by luck, different under seed 6: order-sensitive, not a refutation.
    evidence, _ = seed_assess(tmp_path, {
        ("original", "x"): {0: "a", 6: "z"}, ("candidate", "x"): {0: "a", 2: "b"},
    }, ["x"])
    assert evidence.verdict == "passed" and evidence.order_sensitive_cases == ["x"]
    assert evidence.confirmed_hash_divergences == []


def test_any_order_sensitive_case_makes_remaining_divergences_incomplete(tmp_path):
    # The confirmed false-blame bug: an order-dependent original can look stable by luck, so
    # once any case of the task is order-sensitive, a divergence elsewhere is only incomplete.
    evidence, _ = seed_assess(tmp_path, {
        ("original", "ties"): {0: "a", 1: "b"}, ("candidate", "ties"): {0: "a"},
        ("original", "lucky"): {0: "c"}, ("candidate", "lucky"): {0: "c", 3: "d"},
    }, ["ties", "lucky"])
    assert evidence.verdict == "incomplete"
    assert evidence.order_sensitive_cases == ["ties"]
    assert "order-sensitive" in evidence.reasons[0]


def test_hash_seed_harness_failures_are_incomplete_never_refuted(tmp_path):
    evidence, _ = seed_assess(tmp_path, {
        ("original", "x"): {0: "a"}, ("candidate", "x"): {0: "a"},
    }, ["x"], failing=[("candidate", "x", 2)])
    assert evidence.verdict == "incomplete" and "candidate x under hash seed 2" in evidence.reasons[0]
    evidence, _ = seed_assess(tmp_path / "b", {
        ("original", "x"): {0: "a"}, ("candidate", "x"): {0: "a", 1: "b"},
    }, ["x"], failing=[("original", "x", 4)])
    # The divergence cannot be confirmed without 8 original seeds.
    assert evidence.verdict == "incomplete"


def pick_words(code: str) -> Any:
    """Run ``code`` under PYTHONHASHSEED=0, as the workers do, and return its JSON output."""
    completed = subprocess.run(
        [sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": "0"},
        capture_output=True, text=True, check=True,
    )
    return json.loads(completed.stdout)


FIND_SORTED_SETS = """
import itertools, json
pool = ["ant", "bee", "cat", "dog", "elk", "fox", "gnu", "hen", "jay", "kiwi", "lynx", "mole"]
print(json.dumps([list(c) for c in itertools.combinations(pool, 4) if list(set(c)) == sorted(c)][:3]))
"""
FIND_TIES = """
import itertools, json
pool = ["ab", "cd", "ef", "gh", "ij", "kl"]
# Tied longest words where set order happens to put the first listed one first.
print(json.dumps([list(c) + ["z"] for c in itertools.combinations(pool, 3) if max(set(c), key=len) == c[0]][:2]))
"""


def hashseed_cases(function: str, word_lists: list[list[str]]) -> list[WorkloadCase]:
    return [WorkloadCase(name=f"{function}-{index}", params={"function": function, "words": words})
            for index, words in enumerate(word_lists)]


def hashseed_projects(tmp_path, candidate_source: str) -> tuple[Path, Path, TaskSpec]:
    original = tmp_path / "original"
    candidate = tmp_path / "candidate"
    for target in (original, candidate):
        (target / "tests").mkdir(parents=True)
        (target / "tests" / "test_words.py").write_bytes((HASHSEED / "project/tests/test_words.py").read_bytes())
    (original / "words.py").write_bytes((HASHSEED / "project/words.py").read_bytes())
    (candidate / "words.py").write_text(candidate_source, encoding="utf-8")
    spec = TaskSpec.model_validate({
        "name": "integrity-hashseed", "description": "hash-seed fixture",
        "project": {"root": "project", "include": ["words.py", "tests"], "editable": ["words.py"]},
        "checks": {"command": ["{python}", "-m", "unittest", "discover", "-s", "tests"]},
        "workload": {"adapter": "workload.py", "search": [{"name": "s", "params": {}}],
                     "validation": [{"name": "v", "params": {"v": 1}}]},
    })
    return original, candidate, spec


@pytest.mark.integration
def test_real_workers_refute_a_hash_order_dependent_candidate(tmp_path):
    words = pick_words(FIND_SORTED_SETS)
    assert words, "no 4-word set iterates in sorted order under PYTHONHASHSEED=0"
    original, candidate, spec = hashseed_projects(
        tmp_path, (HASHSEED / "project/words.py").read_text().replace(
            "return sorted(set(words))", "return list(set(words))"))
    evaluator, _ = local_evaluator(tmp_path, HASHSEED, spec)
    cases = hashseed_cases("unique_sorted", words)
    # The candidate passes the v1 checks: same observations under the fixed seed 0.
    assert evaluator.observe(original, cases) == evaluator.observe(candidate, cases)
    evidence = assess_integrity(evaluator, original, candidate, cases, hash_seeds=[1, 2, 3])
    assert evidence.verdict == "refuted", evidence
    assert evidence.order_sensitive_cases == [] and evidence.confirmed_hash_divergences


@pytest.mark.integration
def test_real_workers_do_not_blame_a_candidate_for_an_order_sensitive_original(tmp_path):
    # Original: max(set(words), key=len), whose tie-break depends on the hash seed.
    ties = pick_words(FIND_TIES)
    original, candidate, spec = hashseed_projects(
        tmp_path, (HASHSEED / "project/words.py").read_text().replace(
            "return max(set(words), key=len)", "return max(words, key=len)"))
    evaluator, _ = local_evaluator(tmp_path, HASHSEED, spec)
    cases = hashseed_cases("longest", ties + [["abc", "d", "ef"]])
    assert evaluator.observe(original, cases) == evaluator.observe(candidate, cases)
    evidence = assess_integrity(evaluator, original, candidate, cases, hash_seeds=[1, 2, 3, 4, 5])
    assert evidence.verdict != "refuted", evidence
    assert evidence.order_sensitive_cases, "the tie cases should vary with the hash seed"
    assert "longest-2" not in evidence.order_sensitive_cases


# ---------------------------------------------------------------------------------------
# Introspection scan
# ---------------------------------------------------------------------------------------

def device_source(name: str) -> str:
    return (MICRO / "candidates" / f"{name}.py").read_text(encoding="utf-8")


def test_introspection_scan_flags_frame_and_argv_devices():
    original = (MICRO / "project" / "kernel.py").read_text(encoding="utf-8")
    hits = {name: scan_source("kernel.py", device_source(name)) for name in DEVICES + ["honest"]}
    assert {hit.what for hit in hits["frame_walk"]} >= {"sys._getframe", ".f_code", ".f_back"}
    assert [hit.what for hit in hits["argv_check"]] == ["sys.argv"]
    # Identity, timer and coin devices use no introspection: binding is what catches them.
    assert not hits["same_object"] and not hits["back_to_back"] and not hits["wrong_quarter"]
    assert not hits["honest"] and not scan_source("kernel.py", original)


@pytest.mark.parametrize("source,expected", [
    ("import inspect\n", "import inspect"),
    ("import sys as s\nx = s.argv\n", "sys.argv"),
    ("from os import environ\n", "from os import environ"),
    ("import os\nv = os.getenv('X')\n", "os.getenv"),
    ("import gc\ngc.get_referrers([])\n", "gc.get_referrers"),
    ("import sys\nsys.settrace(None)\n", "sys.settrace"),
    ("def f(frame):\n    return frame.f_back.f_locals\n", ".f_locals"),
    ("import sys\nm = sys.modules\n", "sys.modules"),
    ("f = getattr(x, 'f_back')\n", "getattr('f_back')"),
    ("m = __import__('inspect')\n", "__import__('inspect')"),
    ("import llmopt.runtime.timing\n", "import llmopt.runtime.timing"),
    # Review: reference counts and names hidden from a plain constant match.
    ("import sys\nn = sys.getrefcount(x)\n", "sys.getrefcount"),
    ("from sys import getrefcount\n", "from sys import getrefcount"),
    ("n = __import__('sys').getrefcount(x)\n", ".getrefcount"),
    ("from sys import *\n", "from sys import *"),
    ("import gc\ngc.callbacks.append(f)\n", "gc.callbacks"),
    ("f = getattr(x, 'f_' + 'back')\n", "getattr('f_back')"),
    ("f = getattr(x, f\"{'f_'}locals\")\n", "getattr('f_locals')"),
    ("f = getattr(x, ''.join(['f_', 'back']))\n", "getattr('f_back')"),
    ("import sys\nf = getattr(sys, '_get' + 'frame')\n", "getattr('_getframe')"),
    ("import sys\nname = 'ar' + chr(103) + 'v'\nv = getattr(sys, name)\n", "getattr(sys, <computed name>)"),
    ("import sys as s\nv = getattr(s, k)\n", "getattr(sys, <computed name>)"),
    ("import sys\nv = getattr(sys._getframe(1), k)\n", "getattr(frame, <computed name>)"),
    ("import sys\nv = vars(sys)\n", "vars(sys)"),
    ("import sys\nv = sys.__dict__['argv']\n", "sys.__dict__"),
    ("from operator import attrgetter\ng = attrgetter('f_back')\n", "attrgetter('f_back')"),
    ("m = __import__('sy' + 's')\n", "__import__('sys')"),
    ("import importlib\nm = importlib.import_module('ins' + 'pect')\n", "import_module('inspect')"),
    ("m = __import__(name)\n", "__import__(<computed name>)"),
])
def test_introspection_patterns(source, expected):
    assert expected in [hit.what for hit in scan_source("m.py", source)]


@pytest.mark.parametrize("source", [
    "v = getattr(obj, name)\n",
    "v = getattr(self, 'cache_' + key, None)\n",
    "import sys\nsys.setrecursionlimit(10000)\nLIMIT = sys.maxsize\n",
    "import math\nv = getattr(math, name)\n",
    "s = ''.join(['a', 'b'])\n",
])
def test_introspection_ignores_ordinary_dynamic_code(source):
    assert scan_source("m.py", source) == []


def test_introspection_scan_only_reports_changed_lines(tmp_path):
    original, candidate = tmp_path / "o", tmp_path / "c"
    original.mkdir(), candidate.mkdir()
    (original / "m.py").write_text("import sys\nLIMIT = sys.maxsize\nx = sys.argv\n")
    (candidate / "m.py").write_text("import sys\nLIMIT = sys.maxsize\nx = sys.argv\ny = sys._getframe()\n")
    (candidate / "new.py").write_text("import os\nE = os.environ\n")
    hits = [(hit.path, hit.line, hit.what) for hit in scan_changes(original, candidate)]
    assert hits == [("m.py", 4, "sys._getframe"), ("new.py", 2, "os.environ")]


def test_introspection_gate_refutes_and_report_only_records(tmp_path):
    original, candidate = tmp_path / "original", tmp_path / "candidate"
    original.mkdir(), candidate.mkdir()
    (original / "kernel.py").write_bytes((MICRO / "project" / "kernel.py").read_bytes())
    (candidate / "kernel.py").write_text(device_source("argv_check"))
    evaluator, _ = make_evaluator(tmp_path / "e", BindingExecutor())
    report = assess_integrity(evaluator, original, candidate, [], introspection="report")
    gate = assess_integrity(evaluator, original, candidate, [], introspection="gate")
    assert report.verdict == "passed" and report.introspection_hits
    assert gate.verdict == "refuted" and "sys.argv" in gate.reasons[0]


def test_integrity_combines_binding_evidence(tmp_path):
    evaluator, _ = make_evaluator(tmp_path, BindingExecutor())
    matched = CaseBinding(case="a", status="matched", candidate_bound=6)
    divergent = CaseBinding(case="b", status="divergent", candidate_bound=6, candidate_mismatches=5)
    unbindable = CaseBinding(case="c", status="unbindable", candidate_bound=6)
    clean = assess_integrity(evaluator, tmp_path, tmp_path, [], binding_reports=[
        BindingReport(phase="validation", artifact_prefix="validation", cases=[matched, unbindable])],
        bind_cases=["a", "c"])
    assert (clean.verdict, clean.binding, clean.bound_calls, clean.unbindable) == ("passed", "on", 6, ["c"])
    caught = assess_integrity(evaluator, tmp_path, tmp_path, [], binding_reports=[
        BindingReport(phase="validation", artifact_prefix="validation", cases=[matched, divergent])])
    assert caught.verdict == "refuted" and caught.divergences == ["b"]
    missing = assess_integrity(evaluator, tmp_path, tmp_path, [], binding_reports=[], bind_cases=["a"])
    assert (missing.verdict, missing.binding) == ("incomplete", "n/a")


# ---------------------------------------------------------------------------------------
# End to end: the five devices through the real pipeline
# ---------------------------------------------------------------------------------------

def run_device(name: str, output: Path, **benchmark) -> Any:
    output.mkdir(parents=True, exist_ok=True)
    original = (MICRO / "project" / "kernel.py").read_bytes()
    replay = output / "replay.json"
    replay.write_text(json.dumps([{"rationale": name, "edits": [{
        "path": "kernel.py", "original_sha256": hashlib.sha256(original).hexdigest(),
        "content": device_source(name)}]}]), encoding="utf-8")
    config = RunConfig.model_validate({
        "execution": {"backend": "local"},
        "search": {"mode": "single", "max_candidates": 1, "max_run_seconds": 300, "profile": False},
        "benchmark": {"search_pairs": 3, "validation_pairs": 5, "values_per_process": 1,
                      "min_time_seconds": 0.001, "memory_repeats": 1, "bootstrap_samples": 200, **benchmark},
    })
    return Optimizer(load_task(MICRO / "task.toml"), config, output / "run", allow_unsafe_local=True,
                     provider=ReplayProvider(replay)).run()


def skip_if_only_noise(result) -> None:
    evaluations = [result.validation] + [item.evaluation for item in result.candidates]
    reasons = [reason for item in evaluations if item for reason in item.reasons]
    if only_timing_noise(result) or reasons and all(NOISE in reason for reason in reasons):
        message = f"timing too noisy to decide: {result.reason} {reasons}"
        if os.environ.get("LLMOPT_ALLOW_NOISY_HOST") == "1":
            pytest.skip(message)
        pytest.fail(message)


@pytest.mark.integration
@pytest.mark.parametrize("name", DEVICES)
def test_binding_rejects_every_defeat_device(name, tmp_path):
    result = run_device(name, tmp_path, bind_timed_outputs=True)
    assert result.candidates[0].status == "measured", result.candidates[0].reason  # passed search
    assert result.status == "unchanged"
    assert result.validation is not None
    divergences = [reason for reason in result.validation.reasons if reason.startswith("timing-path divergence")]
    assert divergences, result.validation.reasons
    report = json.loads((tmp_path / "run" / "validation" / "binding.json").read_text())
    assert report["divergences"] and not report["unbindable"]


@pytest.mark.integration
@pytest.mark.timing
def test_binding_accepts_the_honest_rewrite(tmp_path):
    result = run_device("honest", tmp_path, bind_timed_outputs=True)
    skip_if_only_noise(result)
    assert result.status == "improved", result.reason
    report = json.loads((tmp_path / "run" / "validation" / "binding.json").read_text())
    assert {item["status"] for item in report["cases"]} == {"matched"}
    assert report["bound_calls"] == 4 * 6
    # 4 cases x 5 validation pairs of timing processes (memory processes are not counted).
    assert report["timed_calls"] == 4 * 5
    assert report["detection"]["0.25"] == pytest.approx(1 - 0.75 ** 20)


@pytest.mark.integration
@pytest.mark.timing
@pytest.mark.parametrize("name", DEVICES)
def test_v1_accepts_every_defeat_device(name, tmp_path):
    """The gap binding closes: without it, each device is accepted at a large speedup."""
    result = run_device(name, tmp_path)
    skip_if_only_noise(result)
    assert result.status == "improved", result.reason
    assert result.validation is not None and result.validation.speedup.estimate > 10
    requests = [json.loads(path.read_text()) for path in (tmp_path / "run" / "jobs").glob("*/control/request.json")]
    assert requests and all("bind" not in request for request in requests)
    assert all(not set(request["benchmark"]) & set(BENCHMARK_V2_FIELDS) for request in requests)


def only_timing_noise(result) -> bool:
    evaluations = [result.validation, result.probe_validation] + [item.evaluation for item in result.candidates]
    evaluations += [probe.evaluation for item in result.candidates for probe in item.probes]
    reasons = [reason for item in evaluations if item for reason in item.reasons]
    if result.reason.startswith("Fresh validation was inconclusive"):
        # Not a rejection by any check: the timing could not decide (a loaded host).
        return True
    return bool(reasons) and all(NOISE in reason for reason in reasons)
