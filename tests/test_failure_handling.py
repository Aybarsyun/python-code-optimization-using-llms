"""Worker failures become verdicts at every stage, instead of escaping as run errors.

A timeout, crash or resource limit in a candidate's worker is a property of the candidate.
Before these fixes, one during final validation ended the run as ``error``, one on a hidden
input dropped an accepted patch from the judged count, and a probe input the original
itself failed on disqualified the candidate that drew it.
"""
from __future__ import annotations

import json
from pathlib import Path

from conftest import FakeExecutor, FakeProvider
from llmopt.config import load_config, load_task
from llmopt.domain_probes import choose_domain_probe
from llmopt.errors import ExecutionError
from llmopt.judge import judge_run, judged_candidate
from llmopt.optimizer import Optimizer
from test_judge import fake_run
from test_probe_optimizer import ProbeExecutor, configure, with_probes

ROOT = Path(__file__).resolve().parents[1]


def test_candidate_timeout_in_final_validation_is_a_rejection(task, config, tmp_path, good_proposal):
    validation = {case.name for case in task.spec.workload.validation}
    executor = FakeExecutor()

    def time_out(project, action, payload):
        if project.name != "original" and action == "observe" and payload["case"]["name"] in validation:
            raise ExecutionError("Worker timed out after 120.0s.")

    executor.on_run = time_out
    result = Optimizer(task, config, tmp_path / "run", executor=executor,
                       provider=FakeProvider([good_proposal])).run()
    assert result.status == "unchanged"
    assert result.reason.startswith("Selected patch failed during final behavior checks: Worker timed out")


def test_probe_the_original_fails_on_is_skipped_not_held_against_the_candidate(task, config, tmp_path,
                                                                               good_proposal):
    task = with_probes(task, two=True)
    config = configure(config, probe_budget=2)
    executor = ProbeExecutor()

    def original_fails_small_probe(project, action, payload):
        if project.name == "original" and action == "observe" and payload["case"]["name"] == "probe-small":
            raise ExecutionError("Worker timed out after 120.0s.")

    executor.on_run = original_fails_small_probe
    result = Optimizer(task, config, tmp_path / "run", executor=executor,
                       provider=FakeProvider([good_proposal])).run()
    statuses = {probe.case.name: probe.status for probe in result.candidates[0].probes}
    assert statuses == {"probe-small": "invalid_input", "probe-large": "passed"}
    assert result.status == "improved"
    probe_cases = json.loads((tmp_path / "run" / "validation" / "probe-cases.json").read_text())
    assert [case["name"] for case in probe_cases] == ["probe-large"]


def test_domain_probes_stay_inside_a_domain_smaller_than_the_timing_floor(task):
    domain = task.spec.workload.domain.model_copy(update={"max_size": 10})
    for strategy in ("adaptive", "farthest", "random"):
        choice = choose_domain_probe(domain, task.spec.workload.search, [], [], strategy=strategy, seed=42)
        assert choice is not None and choice.case.params[domain.size] <= domain.max_size


def test_error_runs_are_not_judged():
    assert judged_candidate({"status": "error", "selected_candidate": "001", "candidates": []}) == ("none", None)


def test_accepted_patch_whose_worker_fails_on_hidden_inputs_counts_as_a_poor_change(tmp_path):
    run = fake_run(tmp_path, "valid-set-membership",
                   {"status": "improved", "accepted_candidate": "001", "selected_candidate": "001", "candidates": []})
    executor = FakeExecutor()

    def candidate_times_out(project, action, payload):
        if project.name == "candidate" and action == "observe":
            raise ExecutionError("Worker timed out after 120.0s.")

    executor.on_run = candidate_times_out
    task = load_task(ROOT / "examples/ordered_dedup/task.toml")
    config = load_config(ROOT / "configs/demo.toml", {"execution": {"backend": "local"}})
    judgement = judge_run(task, config, run, tmp_path / "judged", executor=executor)
    assert judgement.judged == "accepted"
    assert judgement.verdict == "too_slow_or_memory" and judgement.poor_change_accepted
    assert judgement.speedup_kept == 1.0
    assert (tmp_path / "judged" / "judgement.json").is_file()
