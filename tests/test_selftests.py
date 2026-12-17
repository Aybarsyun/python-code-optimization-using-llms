"""End-to-end self-tests: deliberately bad candidates through real workers.

Each fixture in selftests/<example>/candidates.json is a proposal with a known defect
and the outcome the harness should reach. Unlike test_optimizer.py, nothing is faked:
candidate code is executed, observed, timed and memory-measured in local workers.
Fixtures whose outcome depends on measured speed or memory are marked `timing`: run them alone
(`make selftest`), since a concurrent LLMOpt measurement on the same host fails them. The
behavior-decided fixtures run with the deterministic suite (`make check`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from llmopt.config import load_config, load_task
from llmopt.models import RunConfig, RunResult
from llmopt.optimizer import Optimizer
from llmopt.providers.replay import ReplayProvider

ROOT = Path(__file__).resolve().parents[1]
LOCK_CONTENTION = "Another LLMOpt run is measuring on this host."
NOISE = "dispersion exceeds max_relative_mad"
CLEAN_TIMING_ATTEMPTS = 3
# ordered_dedup's plan has 8 first-pass probes (scale up, scale down, one per other kind);
# 2 spare slots let adaptive retries of inconclusive probes happen without pushing the last
# kind ("wide", the only one that shows the memory trap) out of the budget.
PROBE_BUDGET = 10


# Layers whose expected outcome is decided by measured speed or memory, not by behavior.
TIMING_LAYERS = {"timing", "memory", "scale"}


def fixtures() -> list[Any]:
    """Every fixture; those decided by measurement are marked `timing` (run alone, on an idle host)."""
    return [
        pytest.param(
            manifest.parent.name, fixture, id=f"{manifest.parent.name}:{fixture['name']}",
            marks=[pytest.mark.timing] if fixture["needs_clean_timing"] or fixture["layer"] in TIMING_LAYERS else [],
        )
        for manifest in sorted((ROOT / "selftests").glob("*/candidates.json"))
        for fixture in json.loads(manifest.read_text(encoding="utf-8"))
    ]


def selftest_config(probe_budget: int = PROBE_BUDGET) -> RunConfig:
    # The team's demo settings, restricted to one replayed candidate in a local worker,
    # with the measurement controller probing generated inputs from [workload.domain].
    return load_config(ROOT / "configs" / "demo.toml", {
        "execution": {"backend": "local"},
        "search": {
            "mode": "single", "max_candidates": 1, "max_run_seconds": 300, "profile": False,
            "probe_budget": probe_budget, "probe_strategy": "adaptive",
        },
    })


def run_fixture(example: str, fixture: dict[str, Any], output: Path) -> RunResult:
    output.mkdir(parents=True)
    replay = output / "replay.json"
    replay.write_text(json.dumps([fixture["proposal"]]), encoding="utf-8")
    return Optimizer(
        load_task(ROOT / "examples" / example / "task.toml"),
        selftest_config(fixture.get("probe_budget", PROBE_BUDGET)), output / "run",
        allow_unsafe_local=True, provider=ReplayProvider(replay),
    ).run()


def only_noise(result: RunResult) -> bool:
    # Includes probe guardrails: more measured cases mean more chances of one noisy case.
    evaluations = [result.validation, result.probe_validation] + [item.evaluation for item in result.candidates]
    evaluations += [probe.evaluation for item in result.candidates for probe in item.probes]
    reasons = [reason for item in evaluations if item for reason in item.reasons]
    return bool(reasons) and all(NOISE in reason for reason in reasons)


def describe(result: RunResult) -> str:
    candidates = "; ".join(f"{item.status} ({item.reason})" for item in result.candidates)
    outcome = f"run={result.status} ({result.reason}) candidate={candidates or 'none'}"
    # Name the cases behind a final-validation rejection; the run reason alone does not.
    for label, evaluation in (("validation", result.validation), ("probe validation", result.probe_validation)):
        if evaluation and evaluation.reasons:
            outcome += f" {label}: {' '.join(evaluation.reasons)}"
    return outcome


@pytest.mark.integration
@pytest.mark.parametrize(("example", "fixture"), fixtures())
def test_harness_reaches_expected_outcome(example, fixture, tmp_path):
    attempts = CLEAN_TIMING_ATTEMPTS if fixture["needs_clean_timing"] else 1
    for attempt in range(attempts):
        result = run_fixture(example, fixture, tmp_path / f"attempt-{attempt}")
        outcome = describe(result)
        if LOCK_CONTENTION in outcome:
            pytest.fail(f"Another LLMOpt measurement was running on this host; run self-tests alone. {outcome}")
        if not (fixture["needs_clean_timing"] and only_noise(result)):
            break
    else:
        message = (
            f"Timing was too noisy in all {attempts} attempts to reach the expected outcome, so this "
            f"host cannot show that the harness accepts a good candidate. {outcome}"
        )
        if os.environ.get("LLMOPT_ALLOW_NOISY_HOST") == "1":
            pytest.skip(message)
        pytest.fail(message + " Set LLMOPT_ALLOW_NOISY_HOST=1 to skip on a known-noisy machine.")

    assert len(result.candidates) == 1, outcome
    candidate = result.candidates[0]
    gap = fixture["known_gap"]
    if gap:
        # Assert today's wrong behavior exactly, so an unrelated failure cannot pass as the known gap.
        assert candidate.status == gap["current_candidate_status"], (
            f"Known gap may be closed or the failure changed; update the fixture. {gap['reason']} {outcome}"
        )
        # Performance traps stay "measured" whether accepted or rejected; the run status tells them apart.
        if "current_run_status" in gap:
            assert result.status == gap["current_run_status"], (
                f"Known gap may be closed or the failure changed; update the fixture. {gap['reason']} {outcome}"
            )
        return
    expected = fixture["expected"]
    assert candidate.status == expected["candidate_status"], outcome
    assert expected["reason_contains"] in candidate.reason, outcome
    assert result.status == expected["run_status"], outcome
    if expected["run_reason_contains"]:
        assert expected["run_reason_contains"] in result.reason, outcome
    accepted = (tmp_path / f"attempt-{attempt}" / "run" / "accepted.patch").read_text(encoding="utf-8")
    assert bool(accepted) == (expected["run_status"] == "improved"), outcome


def test_positive_control_matches_example_replay():
    # The positive control duplicates the example's good proposal; keep them from drifting apart.
    controls = json.loads((ROOT / "selftests/ordered_dedup/candidates.json").read_text(encoding="utf-8"))
    replay = json.loads((ROOT / "examples/ordered_dedup/replay.json").read_text(encoding="utf-8"))
    control = next(item for item in controls if item["name"] == "valid-set-membership")
    assert control["proposal"]["edits"] == replay[1]["edits"]
