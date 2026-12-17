from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from llmopt.config import load_config, load_task
from llmopt.domain import domain_case
from llmopt.judge import HIDDEN_SEED, hidden_cases, judge_run, judged_candidate

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "ordered_dedup"


def test_hidden_cases_cover_every_kind_at_three_sizes_with_an_unused_seed():
    domain = load_task(EXAMPLE / "task.toml").spec.workload.domain
    assert domain is not None
    cases = hidden_cases(domain)
    sizes = sorted({case.params[domain.size] for case in cases})
    assert sizes == [16, domain.max_size // 4, domain.max_size]
    assert {case.params["kind"] for case in cases} == set(domain.kinds)
    assert len(cases) == len(domain.kinds) * len(sizes)
    assert all(case.params["seed"] == HIDDEN_SEED for case in cases)
    # Never one of the inputs the pipeline generates: search seed 42 (and 43 for retries), checks 0 and 1.
    pipeline = {
        domain_case(domain, size=size, kind=kind, seed=seed).name
        for size in sizes for kind in domain.kinds for seed in (0, 1, 42, 43)
    }
    assert not pipeline & {case.name for case in cases}


def candidate(candidate_id: str, status: str, low: float | None = None) -> dict:
    evaluation = {"speedup": {"estimate": low, "low": low, "high": low}} if low is not None else None
    return {"candidate_id": candidate_id, "status": status, "evaluation": evaluation}


@pytest.mark.parametrize(("result", "expected"), [
    ({"status": "improved", "accepted_candidate": "002", "selected_candidate": "002",
      "candidates": [candidate("001", "measured", 9.0), candidate("002", "measured", 3.0)]}, ("accepted", "002")),
    # Locked but failed the final check: that locked candidate is the best rejected one.
    ({"status": "unchanged", "selected_candidate": "001",
      "candidates": [candidate("001", "measured", 2.0), candidate("002", "measured", 5.0)]}, ("best_rejected", "001")),
    # Nothing locked: the measured candidate with the highest search lower bound.
    ({"status": "unchanged", "selected_candidate": None,
      "candidates": [candidate("001", "measured", 1.01), candidate("002", "failed_checks"),
                     candidate("003", "measured", 1.04)]}, ("best_rejected", "003")),
    ({"status": "unchanged", "candidates": [candidate("001", "failed_checks")]}, ("none", None)),
    ({"status": "error", "candidates": []}, ("none", None)),
])
def test_judged_candidate(result, expected):
    assert judged_candidate(result) == expected


def fake_run(tmp_path: Path, fixture_name: str, result: dict) -> Path:
    """A finished run directory holding one hand-written candidate as candidate 001."""
    fixtures = json.loads((ROOT / "selftests" / "ordered_dedup" / "candidates.json").read_text(encoding="utf-8"))
    proposal = next(item["proposal"] for item in fixtures if item["name"] == fixture_name)
    run = tmp_path / "run"
    project = run / "candidates" / "001" / "project"
    shutil.copytree(EXAMPLE / "project", project, ignore=shutil.ignore_patterns("__pycache__"))
    for edit in proposal["edits"]:
        (project / edit["path"]).write_text(edit["content"], encoding="utf-8")
    (run / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return run


def test_accepted_change_that_is_wrong_on_hidden_inputs_is_a_poor_change(tmp_path):
    # Correct on every size the task lists (at most 4,500), wrong above 10,000: fixed inputs
    # accept it, the hidden inputs at the largest legal size do not.
    run = fake_run(tmp_path, "wrong-beyond-checked-sizes",
                   {"status": "improved", "accepted_candidate": "001", "selected_candidate": "001", "candidates": []})
    config = load_config(ROOT / "configs" / "demo.toml", {"execution": {"backend": "local"}})
    judgement = judge_run(load_task(EXAMPLE / "task.toml"), config, run, tmp_path / "judged", allow_unsafe_local=True)
    assert judgement.judged == "accepted"
    assert judgement.verdict == "wrong"
    assert judgement.poor_change_accepted and not judgement.missed_speedup
    assert judgement.speedup_kept == 1.0
    saved = json.loads((tmp_path / "judged" / "judgement.json").read_text(encoding="utf-8"))
    assert saved["poor_change_accepted"] is True


def test_run_without_a_measured_candidate_is_not_judged(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"status": "unchanged", "candidates": []}), encoding="utf-8")
    config = load_config(ROOT / "configs" / "demo.toml", {"execution": {"backend": "local"}})
    judgement = judge_run(load_task(EXAMPLE / "task.toml"), config, run, tmp_path / "judged", allow_unsafe_local=True)
    assert judgement.judged == "none" and judgement.verdict is None
    assert not judgement.poor_change_accepted and not judgement.missed_speedup


def test_pipeline_judgement_is_unchanged(tmp_path, monkeypatch, task, config, good_proposal):
    """A golden record of judge_run on a genuine pipeline run, written on main (59a81cc) before the
    referee was added: the baselines branch must not change how pipeline runs are judged."""

    from conftest import FakeExecutor, FakeProvider
    from llmopt.optimizer import Optimizer

    run = tmp_path / "run"
    result = Optimizer(task, config, run, executor=FakeExecutor(), provider=FakeProvider([good_proposal])).run()
    assert result.status == "improved"
    executor = FakeExecutor()
    judgement = judge_run(task, config, run, tmp_path / "judged", executor=executor).model_dump()
    assert judgement.pop("run") == str(run)
    domain = task.spec.workload.domain
    assert judgement == {
        "task": "ordered-dedup", "run_status": "improved", "judged": "accepted", "candidate": "001",
        "verdict": "good", "reason": "Met every limit on hidden inputs.",
        "hidden_cases": [case.name for case in hidden_cases(domain)],
        "speedup": {"estimate": 2.0, "low": 2.0, "high": 2.0},
        "poor_change_accepted": False, "missed_speedup": False, "speedup_kept": 2.0,
    }
    actions = [action for _, action, _ in executor.calls]
    cases = len(hidden_cases(domain))
    assert actions.count("observe") == 3 * cases and actions.count("checks") == 2
    assert actions.count("bench") == 2 * config.benchmark.validation_pairs * cases

    # The same candidate, rejected by a behavior difference the hidden inputs reveal.
    executor = FakeExecutor()
    executor.mismatch_names = {hidden_cases(domain)[-1].name}
    judgement = judge_run(task, config, run, tmp_path / "judged-wrong", executor=executor).model_dump()
    judgement.pop("run")
    assert judgement == {
        "task": "ordered-dedup", "run_status": "improved", "judged": "accepted", "candidate": "001",
        "verdict": "wrong", "reason": f"Behavior differs on: {hidden_cases(domain)[-1].name}.",
        "hidden_cases": [case.name for case in hidden_cases(domain)], "speedup": None,
        "poor_change_accepted": True, "missed_speedup": False, "speedup_kept": 1.0,
    }
