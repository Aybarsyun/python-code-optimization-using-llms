import json

import pytest

from conftest import FakeExecutor
from llmopt.context import SourceContext
from llmopt.errors import ConfigurationError
from llmopt.evaluator import Evaluator, stable_seed
from llmopt.models import WorkloadCase
from llmopt.paths import snapshot_project
from llmopt.storage import RunStore


def test_context_omits_holdout_and_tests(task, tmp_path):
    original = tmp_path / "original"
    snapshot_project(task.project, original, task.spec.project)
    result = SourceContext(100000).build(task.spec, original, {})
    text = json.dumps(result)
    assert "unseen-scale" not in text
    assert "duplicate-heavy" not in text
    assert "test_randomized" not in text
    assert result["files"][0]["original_sha256"]


def test_context_budget_fails_without_truncating_code(task, tmp_path):
    original = tmp_path / "original"
    snapshot_project(task.project, original, task.spec.project)
    with pytest.raises(ConfigurationError, match="exceeds"):
        SourceContext(10).build(task.spec, original, {})


def test_failed_tests_prevent_observation(task, config, tmp_path):
    fake = FakeExecutor()
    fake.original_fails = True
    original = tmp_path / "original"
    snapshot_project(task.project, original, task.spec.project)
    evaluator = Evaluator(fake, task.spec, config.benchmark, RunStore(tmp_path / "run"), 1)
    assert not evaluator.check(original, task.spec.workload.search, None).passed
    assert [item[1] for item in fake.calls] == ["checks"]


def test_behavior_mismatch_rejected(task, config, tmp_path):
    fake = FakeExecutor()
    original = tmp_path / "original"
    candidate = tmp_path / "001" / "project"
    snapshot_project(task.project, original, task.spec.project)
    snapshot_project(task.project, candidate, task.spec.project)
    evaluator = Evaluator(fake, task.spec, config.benchmark, RunStore(tmp_path / "run"), 1)
    expected = evaluator.check(original, task.spec.workload.search, None)
    fake.mismatch_names.add("medium")
    result = evaluator.check(candidate, task.spec.workload.search, expected.observations)
    assert not result.passed
    assert "medium" in result.reason
    assert result.failure is None


def test_search_behavior_feedback_identifies_differing_value(task, config, tmp_path):
    fake = FakeExecutor()
    original, candidate = tmp_path / "original", tmp_path / "001" / "project"
    snapshot_project(task.project, original, task.spec.project)
    snapshot_project(task.project, candidate, task.spec.project)
    evaluator = Evaluator(fake, task.spec, config.benchmark, RunStore(tmp_path / "run"), 1)
    expected = evaluator.check(original, task.spec.workload.search, None)
    fake.mismatch_names.add("medium")

    result = evaluator.check(
        candidate, task.spec.workload.search, expected.observations, include_failure_evidence=True,
    )

    assert not result.passed
    assert result.failure.kind == "behavior"
    assert result.failure.total_mismatches == 1
    example, = result.failure.counterexamples
    assert example.case_name == "medium"
    assert json.loads(example.params_json) == task.spec.workload.search[0].params
    assert example.observation_path == "/1"
    assert example.expected_json == "false"
    assert example.actual_json == "true"
    assert example.expected_present and example.actual_present


def test_failed_tests_include_bounded_stdout_and_stderr(task, config, tmp_path):
    class FailedTests(FakeExecutor):
        def run(self, project, action, payload, *, timeout=None):
            assert action == "checks"
            return {"passed": False, "stdout": "x" * 5000 + "AssertionError: expected ValueError",
                    "stderr": "y" * 5000 + "test diagnostic"}

    original = tmp_path / "original"
    snapshot_project(task.project, original, task.spec.project)
    evaluator = Evaluator(FailedTests(), task.spec, config.benchmark, RunStore(tmp_path / "run"), 1)

    result = evaluator.check(original, task.spec.workload.search, None, include_failure_evidence=True)

    assert not result.passed
    assert result.failure.kind == "tests"
    assert len(result.failure.stdout) == len(result.failure.stderr) == 2000
    assert result.failure.stdout.endswith("AssertionError: expected ValueError")
    assert result.failure.stderr.endswith("test diagnostic")
    assert result.failure.stdout_truncated and result.failure.stderr_truncated


def test_failed_tests_reason_uses_stdout_when_stderr_empty(task, config, tmp_path):
    class FailedTests(FakeExecutor):
        def run(self, project, action, payload, *, timeout=None):
            assert action == "checks"
            return {"passed": False, "stdout": "AssertionError: wrong output", "stderr": ""}

    original = tmp_path / "original"
    snapshot_project(task.project, original, task.spec.project)
    evaluator = Evaluator(FailedTests(), task.spec, config.benchmark, RunStore(tmp_path / "run"), 1)

    result = evaluator.check(original, task.spec.workload.search, None)

    assert "AssertionError: wrong output" in result.reason
    assert result.failure is None


@pytest.mark.parametrize("use_mixed_cases", [False, True])
def test_holdout_cases_cannot_be_requested_as_failure_feedback(task, config, tmp_path, use_mixed_cases):
    fake = FakeExecutor()
    evaluator = Evaluator(fake, task.spec, config.benchmark, RunStore(tmp_path / "run"), 1)
    cases = task.spec.workload.validation
    if use_mixed_cases:
        cases = task.spec.workload.search + cases

    with pytest.raises(ValueError, match="restricted to declared search workloads"):
        evaluator.check(tmp_path, cases, {}, include_failure_evidence=True)
    assert not fake.calls


def test_search_name_cannot_disguise_holdout_parameters(task, config, tmp_path):
    fake = FakeExecutor()
    evaluator = Evaluator(fake, task.spec, config.benchmark, RunStore(tmp_path / "run"), 1)
    disguised = task.spec.workload.search[0].model_copy(
        update={"params": task.spec.workload.validation[0].params},
    )
    with pytest.raises(ValueError, match="restricted to declared search workloads"):
        evaluator.check(tmp_path, [disguised], {}, include_failure_evidence=True)
    assert not fake.calls


@pytest.mark.parametrize("expected_value,actual_value,path,expected_json,actual_json", [
    ({"a/b~c": [0, 1]}, {"a/b~c": [0, 2]}, "/a~1b~0c/1", "1", "2"),
    (False, 0, "", "false", "0"),
    ({"result": None}, {}, "/result", "null", ""),
    ([1], [1, None], "/1", "", "null"),
])
def test_feedback_differences_preserve_paths_types_and_missing_values(
    task, config, tmp_path, monkeypatch, expected_value, actual_value, path, expected_json, actual_json,
):
    original = tmp_path / "original"
    snapshot_project(task.project, original, task.spec.project)
    evaluator = Evaluator(FakeExecutor(), task.spec, config.benchmark, RunStore(tmp_path / "run"), 1)
    case = task.spec.workload.search[0]
    monkeypatch.setattr(evaluator, "observe", lambda project, cases: {case.name: actual_value})

    result = evaluator.check(
        original, [case], {case.name: expected_value}, include_failure_evidence=True,
    )

    example, = result.failure.counterexamples
    assert example.observation_path == path
    assert example.expected_json == expected_json
    assert example.actual_json == actual_json
    assert example.expected_present is bool(expected_json)
    assert example.actual_present is bool(actual_json)


def test_feedback_skips_common_prefix_and_bounds_large_evidence(task, config, tmp_path, monkeypatch):
    cases = [WorkloadCase(name=f"search-{index}", params={"data": "p" * 2000}) for index in range(4)]
    spec = task.spec.model_copy(update={"workload": task.spec.workload.model_copy(update={"search": cases})})
    original = tmp_path / "original"
    snapshot_project(task.project, original, task.spec.project)
    evaluator = Evaluator(FakeExecutor(), spec, config.benchmark, RunStore(tmp_path / "run"), 1)
    common = list(range(2000))
    key = "long-key" * 100
    expected = {case.name: {"a-common": common, key: "e" * 5000} for case in cases}
    actual = {case.name: {"a-common": common, key: "a" * 5000} for case in cases}
    monkeypatch.setattr(evaluator, "observe", lambda project, cases: actual)

    result = evaluator.check(original, cases, expected, include_failure_evidence=True)

    assert result.failure.total_mismatches == 4
    assert len(result.failure.counterexamples) == 3
    for example in result.failure.counterexamples:
        assert example.path_truncated and len(example.observation_path) == 512
        assert example.params_truncated and len(example.params_json) == 1024
        assert example.expected_truncated and len(example.expected_json) == 1024
        assert example.actual_truncated and len(example.actual_json) == 1024
        assert example.expected_json.startswith('"eee')
        assert example.actual_json.startswith('"aaa')


def test_passing_checks_do_not_invent_failure_evidence(task, config, tmp_path):
    original = tmp_path / "original"
    snapshot_project(task.project, original, task.spec.project)
    evaluator = Evaluator(FakeExecutor(), task.spec, config.benchmark, RunStore(tmp_path / "run"), 1)
    result = evaluator.check(original, task.spec.workload.search, None, include_failure_evidence=True)
    assert result.passed
    assert result.failure is None


def test_stable_seed_is_not_process_hash_randomized():
    assert stable_seed(42, "a", "b") == stable_seed(42, "a", "b")
    assert stable_seed(42, "a", "b") != stable_seed(42, "a", "c")


def test_measurement_lock_rejects_concurrent_runs(tmp_path, monkeypatch, real_measurement_lock):
    from llmopt.errors import ExecutionError

    measurement_lock = real_measurement_lock
    monkeypatch.setattr("llmopt.evaluator.tempfile.gettempdir", lambda: str(tmp_path))
    with measurement_lock():
        with pytest.raises(ExecutionError, match="Another"):
            with measurement_lock():
                pass
    with measurement_lock():
        pass


def test_measurement_lock_is_per_host_in_a_shared_temporary_directory(tmp_path, monkeypatch, real_measurement_lock):
    # Batch jobs on different nodes can share TMPDIR (network storage): each host has its own lock.
    from llmopt.errors import ExecutionError

    measurement_lock = real_measurement_lock
    monkeypatch.setattr("llmopt.evaluator.tempfile.gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr("llmopt.evaluator.socket.gethostname", lambda: "node-a")
    with measurement_lock():
        monkeypatch.setattr("llmopt.evaluator.socket.gethostname", lambda: "node-b")
        with measurement_lock():
            pass
        monkeypatch.setattr("llmopt.evaluator.socket.gethostname", lambda: "node-a")
        with pytest.raises(ExecutionError, match="Another"):
            with measurement_lock():
                pass


def test_search_remeasurement_uses_reserved_pairs_and_distinct_artifacts(
    task, config, tmp_path, monkeypatch,
):
    from llmopt.statistics import summarize

    benchmark = config.benchmark.model_copy(update={"search_remeasurement_pairs": 7})
    original, candidate = tmp_path / "original", tmp_path / "001" / "project"
    snapshot_project(task.project, original, task.spec.project)
    snapshot_project(task.project, candidate, task.spec.project)
    fake = FakeExecutor()
    store = RunStore(tmp_path / "run")
    evaluator = Evaluator(fake, task.spec, benchmark, store, 42)
    seeds = []

    def capture_seed(*args, seed, phase):
        seeds.append(seed)
        return summarize(*args, seed=seed, phase=phase)

    monkeypatch.setattr("llmopt.evaluator.summarize", capture_seed)
    initial = evaluator.measure(
        original, candidate, task.spec.workload.search, task.spec.constraints,
        phase="search", artifact_prefix="candidate",
    )
    followup = evaluator.measure(
        original, candidate, task.spec.workload.search, task.spec.constraints,
        phase="search", artifact_prefix="candidate/remeasurement", search_remeasurement=True,
    )

    assert all(case.pairs == 3 for case in initial.cases)
    assert all(case.pairs == 7 for case in followup.cases)
    assert len(seeds) == 2 and seeds[0] != seeds[1]
    calls = [payload for _, action, payload in fake.calls if action == "bench"]
    assert len(calls) == 2 * (3 + 7) * len(task.spec.workload.search)
    assert {payload["phase"] for payload in calls} == {"search"}
    for prefix, expected_pairs in (("candidate", 3), ("candidate/remeasurement", 7)):
        data = json.loads((store.root / prefix / "measurements.json").read_text())
        assert all(len(case["pairs"]) == expected_pairs for case in data)
        assert (store.root / prefix / "evaluation.json").is_file()


@pytest.mark.parametrize("phase,reserve", [("validation", 7), ("search", 0)])
def test_search_remeasurement_rejects_invalid_phase_or_disabled_reserve_before_workers(
    task, config, tmp_path, phase, reserve,
):
    benchmark = config.benchmark.model_copy(update={"search_remeasurement_pairs": reserve})
    fake = FakeExecutor()
    evaluator = Evaluator(fake, task.spec, benchmark, RunStore(tmp_path / "run"), 42)
    with pytest.raises(ValueError):
        evaluator.measure(
            tmp_path / "original", tmp_path / "candidate", task.spec.workload.search,
            task.spec.constraints, phase=phase, artifact_prefix="candidate/remeasurement",
            search_remeasurement=True,
        )
    assert not fake.calls
