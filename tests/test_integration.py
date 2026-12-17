import importlib.util
import json
import os

import pytest

from llmopt.budget import Deadline
from llmopt.execution import WorkerExecutor
from llmopt.evaluator import Evaluator
from llmopt.models import ExecutionConfig, TaskSpec
from llmopt.patches import apply_proposal
from llmopt.paths import snapshot_project
from llmopt.storage import RunStore


@pytest.mark.integration
def test_real_worker_checks_profile_observation_and_memory(task, config, tmp_path):
    store = RunStore(tmp_path / "run")
    original = store.root / "original"
    snapshot_project(task.project, original, task.spec.project)
    executor = WorkerExecutor(
        config.execution, config.benchmark, store, task.adapter, ["."], Deadline(90), allow_unsafe_local=True,
    )
    case = task.spec.workload.search[0].model_dump()
    result = executor.run(original, "checks", {"command": task.spec.checks.command})
    assert result["passed"]
    assert executor.run(original, "observe", {"case": case})["observation"]["exception"] is None
    assert executor.run(original, "memory", {"case": case})["peak_rss_bytes"] > 0
    profile = executor.run(original, "profile", {"case": case})
    assert any(item["function"] == "unique_in_order" for item in profile["hotspots"])


@pytest.mark.integration
def test_real_builtin_benchmark(task, config, tmp_path):
    store = RunStore(tmp_path / "run")
    original = store.root / "original"
    snapshot_project(task.project, original, task.spec.project)
    executor = WorkerExecutor(
        config.execution, config.benchmark, store, task.adapter, ["."], Deadline(30), allow_unsafe_local=True,
    )
    result = executor.run(original, "bench", {"case": task.spec.workload.search[0].model_dump(), "phase": "search"})
    assert result["seconds"] > 0
    assert len(result["values"]) == config.benchmark.values_per_process
    assert (store.root / result["artifact"]).is_file()


@pytest.mark.integration
def test_real_probe_behavior_and_guard_measurement(task, config, good_proposal, tmp_path):
    data = task.spec.model_dump()
    data["workload"].update({
        "probe_dimensions": ["size"],
        "probes": [{"name": "probe", "params": {"size": 80, "distinct": 50, "seed": 401}}],
    })
    spec = TaskSpec.model_validate(data)
    store = RunStore(tmp_path / "run")
    original, candidate = store.root / "original", store.root / "candidate"
    snapshot_project(task.project, original, spec.project)
    apply_proposal(good_proposal, original, candidate, spec.project.editable, spec.constraints)
    executor = WorkerExecutor(
        config.execution, config.benchmark, store, task.adapter, ["."], Deadline(90), allow_unsafe_local=True,
    )
    evaluator = Evaluator(executor, spec, config.benchmark, store, config.search.seed)
    probes = spec.workload.probes
    baseline = evaluator.check(original, probes, None, require_determinism=True)
    assert baseline.passed
    checked = evaluator.check(candidate, probes, baseline.observations, include_failure_evidence=True)
    assert checked.passed
    evaluation = evaluator.measure(
        original, candidate, probes, spec.constraints,
        phase="search", artifact_prefix="probes", guardrail_only=True,
    )
    # Exercise real processes without treating noisy machine timing as a test oracle.
    assert evaluation.guardrail_only
    assert evaluation.cases[0].name == "probe"
    assert evaluation.cases[0].pairs == config.benchmark.search_pairs
    assert json.loads((store.root / "probes/batch.json").read_text())["guardrail_only"]


@pytest.mark.integration
def test_optional_pyperf_benchmark(task, config, tmp_path):
    if importlib.util.find_spec("pyperf") is None:
        pytest.skip("Optional pyperf dependency is not installed.")
    store = RunStore(tmp_path / "run")
    original = store.root / "original"
    snapshot_project(task.project, original, task.spec.project)
    benchmark = config.benchmark.model_copy(update={"engine": "pyperf"})
    executor = WorkerExecutor(
        config.execution, benchmark, store, task.adapter, ["."], Deadline(60), allow_unsafe_local=True,
    )
    result = executor.run(original, "bench", {"case": task.spec.workload.search[0].model_dump(), "phase": "search"})
    assert result["seconds"] > 0


@pytest.mark.docker
def test_docker_worker(task, config, tmp_path):
    if os.environ.get("LLMOPT_DOCKER_TESTS") != "1":
        pytest.skip("Set LLMOPT_DOCKER_TESTS=1 after building the runner image.")
    store = RunStore(tmp_path / "run")
    original = store.root / "original"
    snapshot_project(task.project, original, task.spec.project)
    executor = WorkerExecutor(
        ExecutionConfig(backend="docker"), config.benchmark, store, task.adapter, ["."], Deadline(60),
    )
    result = executor.run(original, "checks", {"command": task.spec.checks.command})
    assert result["passed"]
    assert executor.image_id.startswith("sha256:")
