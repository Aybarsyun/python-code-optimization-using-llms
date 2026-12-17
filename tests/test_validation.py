"""Final validation (validation.py): v2 falls back to the next eligible candidate on a fresh
behavior refusal; timing and the certificate run once, on the locked candidate only; v1 keeps a
single try. Fake worker and fake oracles: these tests are about the stage order."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import FakeExecutor, FakeProvider
from llmopt.errors import ExecutionError
from llmopt.models import Proposal
from llmopt.oracle import BehaviorEvidence
from llmopt.optimizer import Optimizer
from llmopt.validation import locked


class Executor(FakeExecutor):
    """Candidate 001 is the fastest in search; ``refuse`` names (candidate, case) pairs whose
    declared observation differs (validation cases only, so search still passes)."""

    def __init__(self, refuse: set[tuple[str, str]] = frozenset()) -> None:  # type: ignore[assignment]
        super().__init__()
        self.refuse = set(refuse)

    def run(self, project, action, payload, *, timeout=None):
        candidate_id = project.parent.name if project.name != "original" else "original"
        if action == "observe" and (candidate_id, payload["case"]["name"]) in self.refuse:
            self.calls.append((candidate_id, action, payload))
            return {"observation": ["changed"]}
        if action == "bench" and candidate_id == "001" and payload["phase"] == "search":
            self.calls.append((candidate_id, action, payload))
            return {"seconds": 0.25, "artifact": "unit-test"}
        return super().run(project, action, payload, timeout=timeout)

    def validation_timing(self) -> set[str]:
        return {who for who, action, payload in self.calls
                if action == "bench" and payload.get("phase") == "validation" and who != "original"}


class Oracle:
    """A behavior oracle that finds candidates in ``different`` changed, every other one the same."""

    def __init__(self, phase: str, different: set[str] = frozenset()) -> None:  # type: ignore[assignment]
        self.phase, self.different = phase, set(different)
        self.compared: list[str] = []

    def prepare(self, *sources, artifact=None):
        return {}

    def compare(self, root: Path, *sources, artifact=None, stop_on_difference=True):
        candidate = root.parent.name
        self.compared.append(candidate)
        changed = candidate in self.different
        evidence = BehaviorEvidence(phase=self.phase, seed=1, verdict="different" if changed else "same",
                                    reason=f"fake: {candidate} {'differs' if changed else 'same'}", planned=1, compared=1)
        if artifact is not None:  # as the oracle does, into the run's store (run/candidates/<id>/project)
            path = root.parents[2] / artifact
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(evidence.model_dump_json())
        return evidence


@pytest.fixture
def v2(config, monkeypatch):
    """The v2 config (behavior on) with fake oracles; returns the validation oracle."""
    validation = Oracle("validation")
    monkeypatch.setattr("llmopt.optimizer.BehaviorOracle", lambda *args, **kwargs: Oracle("search"))
    monkeypatch.setattr("llmopt.validation.validation_oracle", lambda *args, **kwargs: (validation, ()))
    monkeypatch.setattr("llmopt.heldout.build_heldout", lambda *args, **kwargs: None)
    search = config.search.model_copy(update={"max_candidates": 2})
    behavior = config.behavior.model_copy(update={"generated_inputs": 4})
    return config.model_copy(update={"search": search, "behavior": behavior}), validation


def two(proposal: Proposal) -> list[Proposal]:
    edit = proposal.edits[0]
    return [proposal, proposal.model_copy(update={
        "edits": [edit.model_copy(update={"content": edit.content + "\n_VARIANT = 2\n"})]})]


def run(task, config, tmp_path, proposals, executor) -> tuple:
    out = tmp_path / "run"
    result = Optimizer(task, config, out, executor=executor, provider=FakeProvider(proposals)).run()
    return result, out


def test_a_validation_oracle_refusal_locks_the_next_candidate_and_times_once(task, v2, tmp_path, good_proposal):
    config, validation = v2
    assert config.behavior.enabled
    validation.different.add("001")
    executor = Executor()
    result, out = run(task, config, tmp_path, two(good_proposal), executor)
    assert [item.status for item in result.candidates] == ["measured", "measured"]
    assert result.status == "improved" and result.accepted_candidate == result.selected_candidate == "002"
    assert validation.compared == ["001", "002"]
    assert executor.validation_timing() == {"002"}  # timing once, on the locked candidate only
    assert [item.candidate_id for item in result.fallbacks] == ["001"]
    assert "fake: 001 differs" in result.fallbacks[0].reason
    selection = json.loads((out / "selection.json").read_text())
    assert selection["candidate"] == "002" and selection["rule"].startswith("maximum search speedup lower bound among")
    assert [item["candidate_id"] for item in selection["fallbacks"]] == ["001"]
    # The refused candidate's evidence keeps its id; the locked one's has the plain names.
    assert (out / "validation/behavior-001.json").is_file() and (out / "validation/checks-001.json").is_file()
    assert json.loads((out / "validation/behavior.json").read_text())["reason"] == "fake: 002 same"
    assert not (out / "validation/checks-002.json").exists()
    assert "Locked 002 after 1 fallback(s)" in (out / "report.md").read_text()
    assert json.loads((out / "result.json").read_text())["fallbacks"][0]["candidate_id"] == "001"


def test_a_fresh_declared_check_refusal_falls_back_too(task, v2, tmp_path, good_proposal):
    config, validation = v2
    executor = Executor({("001", "unseen-scale")})
    result, out = run(task, config, tmp_path, two(good_proposal), executor)
    assert result.status == "improved" and result.accepted_candidate == "002"
    assert validation.compared == ["002"]  # the declared checks refused 001 first
    assert "failed independent behavior checks" in result.fallbacks[0].reason
    assert executor.validation_timing() == {"002"}


def test_v1_keeps_a_single_try(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={"max_candidates": 2})})
    executor = Executor({("001", "unseen-scale")})
    result, out = run(task, config, tmp_path, two(good_proposal), executor)
    assert result.status == "unchanged" and result.selected_candidate == "001"
    assert result.reason.startswith("Selected patch failed independent behavior checks: Behavior differs on: unseen-scale")
    assert result.fallbacks == [] and "fallbacks" not in json.loads((out / "result.json").read_text())
    selection = json.loads((out / "selection.json").read_text())
    assert selection["rule"] == "maximum search speedup lower bound; fewer changed lines break ties"
    assert set(selection) == {"candidate", "source_hashes", "patch_sha256", "rule"}
    assert (out / "validation/checks.json").is_file() and executor.validation_timing() == set()


def test_when_no_candidate_passes_the_search_choice_is_recorded(task, v2, tmp_path, good_proposal):
    config, validation = v2
    validation.different |= {"001", "002"}
    executor = Executor()
    result, out = run(task, config, tmp_path, two(good_proposal), executor)
    assert result.status == "unchanged" and result.selected_candidate == "001"
    assert result.reason.startswith("None of 2 eligible candidates passed fresh behavior checks. Selected patch failed")
    assert [item.candidate_id for item in result.fallbacks] == ["001", "002"]
    assert executor.validation_timing() == set()
    selection = json.loads((out / "selection.json").read_text())
    assert selection["candidate"] is None and len(selection["fallbacks"]) == 2
    assert "No eligible candidate passed fresh behavior checks" in (out / "report.md").read_text()


def test_no_fallback_after_a_timing_refusal(task, v2, tmp_path, good_proposal):
    config, validation = v2
    executor = Executor()
    executor.validation_slowdown = True
    result, _ = run(task, config, tmp_path, two(good_proposal), executor)
    assert result.status == "unchanged" and result.selected_candidate == "001" and result.fallbacks == []
    assert validation.compared == ["001"] and executor.validation_timing() == {"001"}


def test_locked_checks_every_root_after_the_block(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n")

    def early_return() -> str:
        with locked(root, during="a stage"):
            (root / "a.py").write_text("x = 2\n")
            return "unchanged"

    with pytest.raises(ExecutionError, match="Source snapshot changed during a stage"):
        early_return()
    with locked(root, during="a stage"):
        pass
    with pytest.raises(KeyError):  # an exception from the block propagates unchanged
        with locked(root, during="a stage"):
            (root / "a.py").write_text("x = 3\n")
            raise KeyError("x")
