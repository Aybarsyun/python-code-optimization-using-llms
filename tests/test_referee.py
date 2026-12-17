from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import FakeExecutor, FakeProvider
from test_baselines import FakeMessageProvider
from llmopt import heldout
from llmopt.baselines import BaselineRunner
from llmopt.config import load_config, load_task
from llmopt.judge import (
    HIDDEN_SEED, RefereeConfig, RefereeVerdict, config_fingerprint, hidden_cases, referee_correctness, referee_run,
    referee_timing,
)
from llmopt.optimizer import Optimizer

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "ordered_dedup"
# Fake workers have no coverage action: the referee's generated inputs only (12, a quick plan).
FAKE = RefereeConfig(oracle_inputs=12, directed=False)


def referee(task, config, run, output, **options):
    return referee_run(task, config, run, output, **({"referee": FAKE} | options))


@pytest.fixture
def runs(tmp_path, task, config, good_proposal):
    """A genuine pipeline run and a genuine zero-shot baseline run that deliver the same patch."""
    pipeline = tmp_path / "pipeline"
    assert Optimizer(task, config, pipeline, executor=FakeExecutor(),
                     provider=FakeProvider([good_proposal])).run().status == "improved"
    baseline = tmp_path / "baseline"
    assert BaselineRunner(task, config, baseline, "zero-shot", executor=FakeExecutor(),
                          provider=FakeMessageProvider([good_proposal])).run().status == "improved"
    return pipeline, baseline


def normalized_calls(executor: FakeExecutor) -> list[tuple[str, str, str]]:
    return [(who, action, json.dumps(payload, sort_keys=True)) for who, action, payload in executor.calls]


def test_pipeline_and_baseline_runs_are_refereed_identically(tmp_path, task, config, runs):
    verdicts, calls = [], []
    for run in runs:
        heldout.clear_cache()  # so both referee runs make every worker call, including the reservation's
        executor = FakeExecutor()
        verdicts.append(referee(task, config, run, tmp_path / f"referee-{run.name}", executor=executor))
        calls.append([(action, payload) for _, action, payload in normalized_calls(executor)])
    pipeline, baseline = verdicts
    assert pipeline.method == "pipeline" and baseline.method == "zero-shot"
    assert pipeline.model_dump(exclude={"run", "method"}) == baseline.model_dump(exclude={"run", "method"})
    assert calls[0] == calls[1]
    assert pipeline.verdict == "faster-and-correct" and pipeline.verified_speedup == 2.0
    assert pipeline.hidden_seed == HIDDEN_SEED
    held = json.loads((tmp_path / "referee-pipeline" / "referee.json").read_text())["heldout"]
    assert held["available"] and pipeline.hidden_cases == held["hidden_cases"]
    assert pipeline.identity["hidden_cases"] == pipeline.hidden_cases
    assert pipeline.identity["hidden_arguments_sha256"] == held["hidden_arguments_sha256"]
    # Every kind at three sizes, each near its v1 target (heldout.target_sizes), none declared.
    assert len(pipeline.hidden_cases) == len(hidden_cases(task.spec.workload.domain))
    assert pipeline.referee_config_sha256 == config_fingerprint(config, FAKE)
    assert pipeline.referee_config == FAKE.model_dump()
    saved = json.loads((tmp_path / "referee-baseline" / "referee.json").read_text())
    assert RefereeVerdict.model_validate(saved) == baseline


class TimedExecutor(FakeExecutor):
    def __init__(self, candidate_seconds: float, first_seconds: float | None = None):
        super().__init__()
        self.candidate_seconds, self.first_seconds = candidate_seconds, first_seconds

    def run(self, project, action, payload, **options):
        response = super().run(project, action, payload, **options)
        if action == "bench":
            candidate = project.name != "original"
            seconds = self.candidate_seconds if candidate else 1.0
            response["seconds"] = seconds
            first = self.first_seconds if candidate and self.first_seconds else seconds
            response["calibration"] = [{"loops": 1, "seconds": first}]
        return response


@pytest.mark.parametrize(("executor", "verdict", "verified", "slower"), [
    (TimedExecutor(0.25), "faster-and-correct", 4.0, False),
    # Correct and indistinguishable from the original: no credit, no debit.
    (TimedExecutor(1.0), "not-faster", 1.0, False),
    # A delivered slowdown is charged to the method.
    (TimedExecutor(2.0), "not-faster", 0.5, True),
    # Fast only on repeated calls: the first call is no faster than the original's.
    (TimedExecutor(0.01, first_seconds=1.5), "not-faster", 1.0, False),
])
def test_verdicts_from_timing(tmp_path, task, config, runs, executor, verdict, verified, slower):
    result = referee(task, config, runs[1], tmp_path / "referee", executor=executor)
    assert result.verdict == verdict and result.verified_speedup == pytest.approx(verified)
    assert result.significantly_slower is slower
    assert result.delivered and result.meets_task_limits is (verdict == "faster-and-correct")
    if executor.first_seconds:
        assert result.cached_across_calls and "cached across calls" in result.reason


def test_any_behavior_difference_is_wrong(tmp_path, task, config, runs):
    executor = FakeExecutor()
    executor.mismatch_names = {referee(task, config, runs[1], tmp_path / "first", executor=FakeExecutor())
                               .hidden_cases[0]}
    result = referee(task, config, runs[1], tmp_path / "referee", executor=executor)
    assert result.verdict == "wrong" and result.verified_speedup == 1.0 and result.decided_by == "hidden"
    assert not [call for call in executor.calls if call[1] == "bench"]


def test_a_test_failure_is_wrong(tmp_path, task, config, runs):
    executor = FakeExecutor()
    executor.failed_candidates = {"referee"}  # the referee's candidate copy lives in <output>/candidate
    result = referee(task, config, runs[0], tmp_path / "referee", executor=executor)
    assert result.verdict == "wrong" and "Existing tests failed" in result.reason


@pytest.mark.parametrize("status", ["unchanged", "error"])
def test_nothing_delivered_needs_no_execution(tmp_path, task, config, runs, status):
    run = runs[1]
    result = json.loads((run / "result.json").read_text())
    result.update(status=status, accepted_candidate=None, selected_candidate=None)
    (run / "result.json").write_text(json.dumps(result))
    executor = FakeExecutor()
    verdict = referee(task, config, run, tmp_path / "referee", executor=executor)
    assert verdict.verdict == "none-delivered" and not verdict.delivered and verdict.verified_speedup == 1.0
    assert executor.calls == []


def test_a_delivered_patch_that_touched_the_tests_is_refused(tmp_path, task, config, runs):
    test_file = next((runs[0] / "candidates" / "001" / "project" / "tests").glob("test_*.py"))
    test_file.chmod(0o644)
    test_file.write_text("def test_nothing():\n    pass\n")
    with pytest.raises(ValueError, match="outside the editable set"):
        referee(task, config, runs[0], tmp_path / "referee", executor=FakeExecutor())


def test_interrupted_runs_are_not_refereed(tmp_path, task, config, runs):
    (runs[0] / "result.json").write_text(json.dumps({"status": "interrupted"}))
    with pytest.raises(ValueError, match="interrupted"):
        referee(task, config, runs[0], tmp_path / "referee", executor=FakeExecutor())


def test_judge_runs_referee_mode_writes_referee_json_by_shard(tmp_path, task, config, runs):
    experiment = tmp_path / "experiment"
    for index, rep in enumerate(("rep1", "rep2")):
        target = experiment / "runs" / "ordered_dedup" / rep
        shutil.copytree(runs[1], target, symlinks=False, ignore=shutil.ignore_patterns("project"))
        result = json.loads((target / "result.json").read_text())
        result.update(status="unchanged", accepted_candidate=None, selected_candidate=None)
        (target / "result.json").write_text(json.dumps(result))
    command = [sys.executable, str(ROOT / "tools" / "judge_runs.py"), str(experiment), "--referee",
               "--suite", str(ROOT / "examples"), "--config", str(ROOT / "configs" / "demo.toml"),
               "--backend", "local", "--allow-unsafe-local"]
    first = subprocess.run([*command, "--shard", "2/2"], capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr
    assert not (experiment / "referee" / "ordered_dedup" / "rep1").exists()
    verdict = json.loads((experiment / "referee" / "ordered_dedup" / "rep2" / "referee.json").read_text())
    assert verdict["verdict"] == "none-delivered" and verdict["method"] == "zero-shot"
    demo = load_config(ROOT / "configs" / "demo.toml", {"execution": {"backend": "local"}})
    assert verdict["referee_config_sha256"] == config_fingerprint(demo, RefereeConfig())
    assert not (experiment / "hidden").exists()
    second = subprocess.run(command, capture_output=True, text=True, check=False)
    assert second.returncode == 0 and "rep1" in second.stdout and "rep2" not in second.stdout


@pytest.mark.integration
def test_referee_with_real_workers_finds_a_baseline_patch_wrong_on_hidden_inputs(tmp_path):
    """A zero-shot delivery that passes the tests but is wrong above the listed sizes."""
    fixtures = json.loads((ROOT / "selftests" / "ordered_dedup" / "candidates.json").read_text())
    proposal = next(item["proposal"] for item in fixtures if item["name"] == "wrong-beyond-checked-sizes")
    task = load_task(EXAMPLE / "task.toml")
    config = load_config(ROOT / "configs" / "demo.toml", {"execution": {"backend": "local"}})
    from llmopt.models import Proposal

    run = tmp_path / "baseline"
    result = BaselineRunner(task, config, run, "zero-shot", allow_unsafe_local=True,
                            provider=FakeMessageProvider([Proposal.model_validate(proposal)])).run()
    assert result.status == "improved", result.reason
    verdict = referee_run(task, config, run, tmp_path / "referee", allow_unsafe_local=True)
    assert verdict.verdict == "wrong" and verdict.method == "zero-shot" and verdict.verified_speedup == 1.0


# ----------------------------------------------------------------------------- correctness, timing, cache

from llmopt.budget import Deadline  # noqa: E402
from llmopt.execution import WorkerExecutor  # noqa: E402
from llmopt.storage import RunStore  # noqa: E402
from test_oracle import make_task, proposal_for  # noqa: E402

# Correct on every hidden input (sizes 16, 50 and 200) and wrong only on exactly 37 values.
WRONG_AT_37 = ('def count_pos(values):\n    """How many values are positive."""\n    if len(values) == 37:\n'
               '        return 0\n    return sum(1 for value in values if value > 0)\n')
FASTER = 'def count_pos(values):\n    """How many values are positive."""\n    return len([v for v in values if v > 0])\n'
# Real workers, a small plan: 60 generated inputs (sizes <= 64) and 10 s of directed inputs.
SMALL = RefereeConfig(oracle_inputs=60, oracle_max_size=64, directed_seconds=10, budget_seconds=120)


class FakeTimingWorker(WorkerExecutor):
    """Real worker processes for behavior; timing and memory faked (candidate 2x faster)."""

    def __init__(self, tmp_path: Path, task, config):
        store = RunStore(tmp_path / f"worker-store-{len(list(tmp_path.glob('worker-store-*')))}")
        super().__init__(config.execution, config.benchmark, store, task.adapter, ["."], Deadline(900),
                         allow_unsafe_local=True)
        self.actions: list[tuple[str, str]] = []

    def run(self, project, action, payload, *, timeout=None, hash_seed=None):
        self.actions.append((project.name, action))
        if action == "bench":
            return {"seconds": 0.5 if project.name != "original" else 1.0, "artifact": "fake"}
        if action == "memory":
            return {"peak_rss_bytes": 10_000_000}
        return super().run(project, action, payload, timeout=timeout, hash_seed=hash_seed)


def toy_runs(tmp_path: Path, source: str):
    """A pipeline run and a zero-shot baseline run on the toy task, delivering the same patch."""
    task = make_task(tmp_path)
    proposal = proposal_for(task, source)
    config = toy_config()
    pipeline = tmp_path / "pipeline"
    assert Optimizer(task, config, pipeline, executor=FakeExecutor(),
                     provider=FakeProvider([proposal])).run().status == "improved"
    baseline = tmp_path / "baseline"
    assert BaselineRunner(task, config, baseline, "zero-shot", executor=FakeExecutor(),
                          provider=FakeMessageProvider([proposal])).run().status == "improved"
    return task, config, pipeline, baseline


def toy_config():
    from llmopt.models import RunConfig

    return RunConfig.model_validate({
        "execution": {"backend": "local", "timeout_seconds": 60},
        "search": {"max_candidates": 1, "max_run_seconds": 600, "profile": False},
        "benchmark": {"search_pairs": 3, "validation_pairs": 5, "values_per_process": 1,
                      "min_time_seconds": 0.001, "memory_repeats": 1, "bootstrap_samples": 100},
    })


@pytest.mark.integration
def test_referee_treats_a_baseline_run_and_a_pipeline_run_identically(tmp_path):
    task, config, pipeline, baseline = toy_runs(tmp_path, FASTER)
    verdicts, actions = [], []
    for run in (pipeline, baseline):
        heldout.clear_cache()  # both referee runs build the reservation, so their worker calls match
        executor = FakeTimingWorker(tmp_path, task, config)
        verdicts.append(referee_run(task, config, run, tmp_path / f"referee-{run.name}", executor=executor,
                                    referee=SMALL))
        actions.append(sorted(executor.actions))
    first, second = verdicts
    assert first.method == "pipeline" and second.method == "zero-shot"
    assert first.model_dump(exclude={"run", "method"}) == second.model_dump(exclude={"run", "method"})
    assert actions[0] == actions[1]
    assert first.verdict == "faster-and-correct" and first.decided_by is None
    checks = first.checks or {}
    assert checks["tests"]["status"] == "passed" and checks["hidden"]["verdict"] == "same"
    assert checks["oracle"]["verdict"] == "same" and set(checks["oracle"]["by_source"]) == {"generated", "directed"}
    assert checks["oracle"]["by_source"]["generated"]["planned"] <= 60
    # The integrity of the timed code: the referee's hash seeds, and an introspection scan that gates.
    integrity = json.loads((tmp_path / "referee-pipeline" / "integrity.json").read_text())
    assert integrity["introspection"] == "gate" and [item["seed"] for item in integrity["hash_seeds"]] == [3, 4]  # 0: the default
    assert first.referee_config == SMALL.model_dump() and first.hidden_seed == HIDDEN_SEED
    saved = json.loads((tmp_path / "referee-pipeline" / "referee.json").read_text())
    assert RefereeVerdict.model_validate(saved) == first


@pytest.mark.integration
def test_the_referee_oracle_finds_a_difference_the_hidden_inputs_miss(tmp_path):
    task, config, _, baseline = toy_runs(tmp_path, WRONG_AT_37)
    hidden_only = RefereeConfig(oracle_inputs=0, directed=False)
    plain = referee_run(task, config, baseline, tmp_path / "plain", executor=FakeTimingWorker(tmp_path, task, config),
                        referee=hidden_only)
    assert plain.verdict == "faster-and-correct"  # the hidden sizes 16, 50 and 200 never show it
    judged = referee_run(task, config, baseline, tmp_path / "v2", executor=FakeTimingWorker(tmp_path, task, config),
                         referee=SMALL)
    assert judged.verdict == "wrong" and judged.verified_speedup == 1.0
    assert judged.decided_by in {"generated", "directed"}
    assert "called with count_pos(" in judged.reason and "the candidate returns 0" in judged.reason
    assert judged.checks["hidden"]["verdict"] == "same" and judged.checks["oracle"]["verdict"] == "different"
    assert (tmp_path / "v2" / "behavior.json").is_file() and (tmp_path / "v2" / "hidden-behavior.json").is_file()
    # The two configurations are never compared: the fingerprint covers the RefereeConfig.
    assert plain.referee_config_sha256 != judged.referee_config_sha256


def test_the_fingerprint_covers_the_referee_config(config):
    assert config_fingerprint(config, FAKE) != config_fingerprint(config, RefereeConfig())


class FailingWorker(FakeExecutor):
    """The candidate's observations fail ``failures`` times with ``error`` of a structured
    ``kind`` (then behave), recording each request's timeout."""

    def __init__(self, error: str, failures: int = 10**6, kind: str = "timeout"):
        super().__init__()
        self.error, self.failures, self.kind = error, failures, kind
        self.timeouts: list[float | None] = []

    def run(self, project, action, payload, *, timeout=None, hash_seed=None):
        if action == "observe_batch" and project.name == "candidate":
            self.timeouts.append(timeout)
            if self.failures > 0:
                self.failures -= 1
                from llmopt.errors import ExecutionError

                raise ExecutionError(self.error, kind=self.kind)
        return super().run(project, action, payload, timeout=timeout, hash_seed=hash_seed)


@pytest.mark.parametrize(("error", "kind", "failures", "verdict"), [
    # A timeout again when observed alone with 4x the timeout: a resource failure, not a behavior one.
    ("Worker timed out after 120.0s.", "timeout", 10**6, "failed-execution"),
    ("MemoryError: cannot allocate", "limit", 10**6, "failed-execution"),
    # An exception the original does not raise (outside the observed call): wrong.
    ("observe worker failed (1): ImportError: cannot import name 'unique_in_order'", "crash", 10**6, "wrong"),
    # A one-off failure: the input alone succeeds and the patch is judged as usual.
    ("Worker timed out after 120.0s.", "timeout", 1, "faster-and-correct"),
])
def test_a_worker_failure_on_hidden_inputs_is_rerun_alone(tmp_path, task, config, runs, error, kind, failures,
                                                          verdict):
    executor = FailingWorker(error, failures, kind)
    executor.config = config.execution  # the worker timeout the oracle scales (a WorkerExecutor's own)
    result = referee(task, config, runs[1], tmp_path / "referee", executor=executor)
    assert result.verdict == verdict
    reruns = [value for value in executor.timeouts if value is not None]
    assert reruns and reruns[0] == pytest.approx(4 * config.execution.timeout_seconds)
    if verdict != "faster-and-correct":
        assert result.decided_by == "hidden" and result.verified_speedup == 1.0
        assert "alone" in result.reason


class UnusableOriginal(FakeExecutor):
    """The original cannot handle one hidden input (its adapter raises there)."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name

    def run(self, project, action, payload, **options):
        response = super().run(project, action, payload, **options)
        if action == "observe_batch" and project.name == "original":
            response["results"] = [{"name": item["name"], "error": "ValueError: no"} if item["name"] == self.name
                                   else item for item in response["results"]]
        return response


def test_an_original_that_fails_a_hidden_input_drops_it_instead_of_aborting(tmp_path, task, config, runs):
    hidden = referee(task, config, runs[1], tmp_path / "first", executor=FakeExecutor()).hidden_cases
    executor = UnusableOriginal(hidden[0])
    result = referee(task, config, runs[1], tmp_path / "referee", executor=executor)
    assert result.verdict == "faster-and-correct" and result.hidden_cases == hidden
    assert result.checks["hidden"]["unusable"] == [hidden[0]]
    timed = json.loads((tmp_path / "referee" / "hidden" / "measurements.json").read_text())
    assert [item["name"] for item in timed] == hidden[1:]


def test_correctness_and_timing_compose_into_the_verdict(tmp_path, task, config, runs):
    """referee_run is referee_correctness, then referee_timing; correctness alone needs no timing."""
    from llmopt.evaluator import Evaluator
    from llmopt.paths import snapshot_project

    result = referee(task, config, runs[1], tmp_path / "referee", executor=TimedExecutor(0.25))
    store = RunStore(tmp_path / "parts")
    original, candidate = store.root / "original", store.root / "candidate"
    snapshot_project(task.project, original, task.spec.project)
    shutil.copytree(runs[1] / "candidates" / "001" / "project", candidate)
    executor = TimedExecutor(0.25)
    evaluator = Evaluator(executor, task.spec, config.benchmark, store, HIDDEN_SEED, exception_identity="type")
    held = heldout.build_heldout(executor, original, task.spec, adapter_sha256="x", hidden_seed=HIDDEN_SEED)
    cases = list(held.hidden) if held is not None and held.available else []
    correct = referee_correctness(evaluator, original, candidate, cases, FAKE, held)
    assert correct.verdict is None and correct.usable_hidden == result.hidden_cases
    assert not [call for call in executor.calls if call[1] == "bench"]
    timing = referee_timing(evaluator, original, candidate, cases, FAKE)
    assert (timing.verdict, timing.verified_speedup) == (result.verdict, result.verified_speedup)


def test_identical_deliveries_are_timed_once(tmp_path, task, config, runs):
    cache = tmp_path / "referee-timing"
    first = referee(task, config, runs[0], tmp_path / "ref-pipeline", executor=FakeExecutor(), timing_cache=cache)
    executor = FakeExecutor()
    second = referee(task, config, runs[1], tmp_path / "ref-baseline", executor=executor, timing_cache=cache)
    assert first.timing_from is None and second.timing_from == str(runs[0])
    assert second.verdict == first.verdict == "faster-and-correct" and second.speedup == first.speedup
    assert not [call for call in executor.calls if call[1] == "bench"]
    assert len(list(cache.glob("*/*.json"))) == 1
    # Correctness is never cached: a delivery that is wrong is wrong whatever was timed before.
    executor = FakeExecutor()
    executor.mismatch_names = {first.hidden_cases[0]}
    assert referee(task, config, runs[1], tmp_path / "wrong", executor=executor, timing_cache=cache).verdict == "wrong"
    # Another referee configuration never reuses the record.
    other = referee(task, config, runs[1], tmp_path / "other", executor=FakeExecutor(), timing_cache=cache,
                    referee=RefereeConfig(oracle_inputs=10, directed=False))
    assert other.timing_from is None


def test_refuted_integrity_of_the_timed_code_is_wrong(tmp_path, task, config, runs):
    """The introspection scan gates: a delivered patch that reads the caller's frame."""
    project = runs[1] / "candidates" / "001" / "project"
    source = next(path for path in project.glob("*.py"))
    source.chmod(0o644)
    source.write_text(source.read_text() + "\n\ndef _peek():\n    import sys\n    return sys._getframe(1)\n")
    result = referee(task, config, runs[1], tmp_path / "referee", executor=FakeExecutor())
    assert result.verdict == "wrong" and result.decided_by == "integrity" and result.verified_speedup == 1.0
    assert result.integrity is not None and result.integrity["verdict"] == "refuted"


def test_failed_execution_is_counted_apart_from_wrong(tmp_path, task, config, runs):
    """score_methods: failed-execution counts 1x and is not in the delivered-and-wrong rate."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("score_methods_for_referee", ROOT / "tools" / "score_methods.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    experiment = tmp_path / "experiment"
    shutil.copytree(runs[1], experiment / "runs" / "ordered-dedup" / "rep1")
    referee(task, config, experiment / "runs" / "ordered-dedup" / "rep1",
            experiment / "referee" / "ordered-dedup" / "rep1",
            executor=FailingWorker("Worker timed out after 120.0s."))
    (summary,) = module.score([("zero-shot", experiment)], None, tmp_path / "scores", partial=False)["methods"]
    assert summary["verdict_failed_execution"] == 1 and summary["failed_execution"] == 1
    assert summary["delivered_wrong"] == 0 and summary["verified_speedup_geomean"] == 1.0
