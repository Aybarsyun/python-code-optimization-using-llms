"""Controller checks for optional, search-visible workload probes and examples."""

import json
from dataclasses import replace

import pytest

from conftest import FakeExecutor, FakeProvider
from llmopt.context import SourceContext
from llmopt.errors import BudgetExceeded, ConfigurationError
from llmopt.models import RunConfig, TaskSpec
from llmopt.optimizer import Optimizer
from llmopt.probes import ProbeChoice
from llmopt.providers.base import messages
from llmopt.search import candidate_archive
from llmopt.storage import canonical_json


def with_probes(task, *, two=False):
    data = task.spec.model_dump()
    data["workload"].update({
        "probe_dimensions": ["size"],
        "probes": [{"name": "probe-small", "params": {"size": 40, "distinct": 30, "seed": 401}}],
    })
    if two:
        data["workload"]["probes"].append({
            "name": "probe-large", "params": {"size": 7000, "distinct": 6000, "seed": 409},
        })
    return replace(task, spec=TaskSpec.model_validate(data))


def configure(config, **search):
    data = config.model_dump()
    data["search"].update(search)
    return RunConfig.model_validate(data)


def run_fake(task, config, tmp_path, good_proposal, *, executor=None, provider=None):
    executor = executor or ProbeExecutor()
    provider = provider or FakeProvider([good_proposal])
    runner = Optimizer(task, config, tmp_path / "run", executor=executor, provider=provider)
    return runner.run(), executor, provider


class ProbeExecutor(FakeExecutor):
    """Real evaluator orchestration with deterministic synthetic worker outputs."""

    def __init__(self):
        super().__init__()
        self.probe_seconds = 1.0
        self.final_probe_seconds = None
        self.probe_mismatches = set()

    def run(self, project, action, payload, *, timeout=None):
        response = super().run(project, action, payload, timeout=timeout)
        candidate_id = project.parent.name if project.name != "original" else "original"
        case_name = payload.get("case", {}).get("name", "")
        if action == "observe" and (candidate_id, case_name) in self.probe_mismatches:
            return {"observation": [case_name, True]}
        if action == "bench" and candidate_id != "original" and case_name.startswith("probe-"):
            seconds = self.probe_seconds
            if payload["phase"] == "validation" and self.final_probe_seconds is not None:
                seconds = self.final_probe_seconds
            return {"seconds": seconds, "artifact": "unit-test"}
        return response


def test_declared_probes_are_not_executed_when_disabled(task, config, tmp_path, good_proposal):
    task = with_probes(task)
    result, executor, provider = run_fake(task, config, tmp_path, good_proposal)

    assert result.status == "improved"
    assert result.candidates[0].probes == []
    assert result.probe_validation is None
    assert not any(payload.get("case", {}).get("name", "").startswith("probe-")
                   for _, _, payload in executor.calls)
    assert "optimization_examples" not in provider.calls[0][0]


def test_neutral_probe_passes_guard_without_changing_validation_population(
    task, config, tmp_path, good_proposal,
):
    task = with_probes(task)
    config = configure(config, probe_budget=1)
    result, executor, provider = run_fake(task, config, tmp_path, good_proposal)

    assert result.status == "improved"
    assert len(result.candidates[0].probes) == 1
    assert result.probe_validation.eligible
    assert result.probe_validation.phase == "validation"
    assert result.probe_validation.guardrail_only
    assert not result.validation.guardrail_only
    assert result.probe_validation.speedup.estimate == pytest.approx(1.0)
    assert {case.name for case in result.probe_validation.cases} == {"probe-small"}
    assert {case.name for case in result.validation.cases} == {
        case.name for case in task.spec.workload.search + task.spec.workload.validation
    }
    final_probe_calls = [payload for _, action, payload in executor.calls
                         if action == "bench" and payload["phase"] == "validation"
                         and payload["case"]["name"] == "probe-small"]
    assert len(final_probe_calls) == 2 * config.benchmark.validation_pairs
    assert len(provider.calls) == 1
    assert "unseen-scale" not in json.dumps(provider.calls)
    report = (tmp_path / "run" / "report.md").read_text()
    assert "## Search probes" in report
    assert "## Fresh probe guardrails" in report
    assert "do not change the main speedup average" in report
    assert "probe-small" in report


def test_probe_mismatch_is_repair_feedback_and_never_timed(
    task, config, tmp_path, good_proposal,
):
    task = with_probes(task)
    config = configure(config, probe_budget=1, max_candidates=2)
    executor = ProbeExecutor()
    executor.probe_mismatches.add(("001", "probe-small"))
    result, executor, provider = run_fake(task, config, tmp_path, good_proposal, executor=executor)

    first = result.candidates[0]
    assert first.status == "failed_checks"
    assert first.failure.kind == "behavior"
    assert first.failure.counterexamples[0].case_name == "probe-small"
    context, feedback = provider.calls[1]
    assert context["repair_candidate"]["proposal"] == good_proposal.model_dump()
    assert feedback[0]["failure"]["counterexamples"][0]["case_name"] == "probe-small"
    assert "unseen-scale" not in json.dumps(provider.calls)
    assert "duplicate-heavy" not in json.dumps(provider.calls)
    assert not any(action == "bench" and payload["case"]["name"] == "probe-small"
                   for _, action, payload in executor.calls)
    assert result.accepted_candidate is None


def test_probe_regression_prevents_selection_and_eligible_archive_entry(
    task, config, tmp_path, good_proposal,
):
    task = with_probes(task)
    config = configure(config, probe_budget=1)
    executor = ProbeExecutor()
    executor.probe_seconds = 2.0
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, executor=executor)

    candidate, = result.candidates
    assert candidate.status == "measured"
    assert not candidate.evaluation.eligible
    assert candidate.evaluation.verdict == "fail"
    assert result.status == "unchanged"
    assert result.selected_candidate is None
    archive = candidate_archive(result.candidates, {"001": good_proposal})
    assert not any(item.evaluation.eligible for item in archive)


def test_inconclusive_probe_cannot_be_selected(task, config, tmp_path, good_proposal):
    task = with_probes(task)
    config = configure(config, probe_budget=1)

    class NoisyProbeExecutor(ProbeExecutor):
        def __init__(self):
            super().__init__()
            self.values = iter([0.5, 1.5, 1.0])

        def run(self, project, action, payload, *, timeout=None):
            response = super().run(project, action, payload, timeout=timeout)
            if (action == "bench" and project.name != "original"
                    and payload["case"]["name"] == "probe-small"):
                return {"seconds": next(self.values), "artifact": "unit-test"}
            return response

    result, _, _ = run_fake(
        task, config, tmp_path, good_proposal, executor=NoisyProbeExecutor(),
    )

    assert result.status == "unchanged"
    assert result.selected_candidate is None
    assert result.candidates[0].probes[0].status == "inconclusive"
    assert result.candidates[0].evaluation.verdict == "inconclusive"
    assert not result.candidates[0].evaluation.eligible


def test_probe_discovered_by_later_rejected_candidate_checks_earlier_winner(
    task, config, tmp_path, good_proposal, monkeypatch,
):
    task = with_probes(task, two=True)
    config = configure(config, probe_budget=1, max_candidates=2)
    choices = iter(task.spec.workload.probes)

    def choose(*args, **kwargs):
        return ProbeChoice(next(choices), "Controlled probe order for union coverage")

    monkeypatch.setattr("llmopt.optimizer.choose_probe", choose)
    edited = good_proposal.edits[0].model_copy(update={
        "content": good_proposal.edits[0].content.replace("return result", "return result.copy()"),
    })
    second = good_proposal.model_copy(update={"edits": [edited]})
    provider = FakeProvider([good_proposal, second])
    executor = ProbeExecutor()
    executor.probe_mismatches.update({("001", "probe-large"), ("002", "probe-large")})
    result, executor, provider = run_fake(
        task, config, tmp_path, good_proposal, executor=executor, provider=provider,
    )

    assert result.candidates[0].evaluation.eligible
    assert result.candidates[1].status == "failed_checks"
    assert result.selected_candidate == "001"
    assert result.status == "unchanged"
    assert result.accepted_candidate is None
    assert "probe-large" in result.reason
    assert result.validation is None
    assert len(provider.calls) == 2
    assert "probe-large" not in json.dumps(provider.calls)
    assert any(candidate == "001" and action == "observe"
               and payload["case"]["name"] == "probe-large"
               for candidate, action, payload in executor.calls)
    assert not any(action == "bench" and payload["phase"] == "validation"
                   for _, action, payload in executor.calls)


def test_probes_do_not_run_for_ineligible_base_measurement(task, config, tmp_path, good_proposal):
    task = with_probes(task)
    config = configure(config, probe_budget=1)
    executor = ProbeExecutor()
    executor.memory_ratio = 2.0
    result, executor, _ = run_fake(task, config, tmp_path, good_proposal, executor=executor)

    assert result.status == "unchanged"
    assert result.candidates[0].probes == []
    assert not any(payload.get("case", {}).get("name", "").startswith("probe-")
                   for _, _, payload in executor.calls)


def test_final_probe_regression_rejects_locked_winner_without_another_model_call(
    task, config, tmp_path, good_proposal,
):
    task = with_probes(task)
    config = configure(config, probe_budget=1)
    executor = ProbeExecutor()
    executor.final_probe_seconds = 2.0
    result, _, provider = run_fake(task, config, tmp_path, good_proposal, executor=executor)

    assert result.selected_candidate == "001"
    assert result.validation.eligible
    assert not result.probe_validation.eligible
    assert result.status == "unchanged"
    assert result.accepted_candidate is None
    assert len(provider.calls) == 1
    assert (tmp_path / "run/accepted.patch").read_text() == ""


def test_probe_budget_exhaustion_does_not_keep_partially_checked_candidate(
    task, config, tmp_path, good_proposal,
):
    task = with_probes(task)
    config = configure(config, probe_budget=1)
    executor = ProbeExecutor()

    def exhaust(project, action, payload):
        if action == "observe" and payload["case"]["name"] == "probe-small":
            raise BudgetExceeded("Probe exhausted the shared run deadline")

    executor.on_run = exhaust
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, executor=executor)

    assert result.status == "unchanged"
    assert result.accepted_candidate is None
    assert result.selected_candidate is None
    assert result.candidates[0].status == "failed_execution"


@pytest.mark.parametrize("mutated", ["original", "candidate"])
def test_source_mutation_during_probes_cannot_accept(task, config, tmp_path, good_proposal, mutated):
    task = with_probes(task)
    config = configure(config, probe_budget=1)
    executor = ProbeExecutor()

    def mutate(project, action, payload):
        matches = (project.name == "original") == (mutated == "original")
        if matches and action == "observe" and payload["case"]["name"] == "probe-small":
            target = project / "dedup.py"
            target.chmod(0o644)
            target.write_text("# modified during probe\n")

    executor.on_run = mutate
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    assert result.status == "unchanged"
    assert result.accepted_candidate is None
    assert result.candidates[0].status in {"failed_checks", "failed_execution"}
    assert result.candidates[0].probes
    assert (tmp_path / "run/accepted.patch").read_text() == ""


@pytest.mark.parametrize("builder", ["source", "hotspot", "call_graph"])
def test_opt_in_examples_reach_every_builtin_context_builder(
    task, config, tmp_path, good_proposal, builder,
):
    config = configure(config, example_limit=1, context_builder=builder)
    result, _, provider = run_fake(task, config, tmp_path, good_proposal)

    assert result.status == "improved"
    examples = provider.calls[0][0]["optimization_examples"]
    assert len(examples) == 1
    assert "unseen-scale" not in json.dumps(provider.calls)


def test_examples_count_toward_initial_request_budget(task, config, tmp_path, good_proposal):
    context = SourceContext(100_000).build(task.spec, task.project, {})
    limit = len(canonical_json(messages(context, [])))
    config = configure(config, example_limit=1, profile=False, max_context_chars=limit)
    result, _, provider = run_fake(task, config, tmp_path, good_proposal)

    assert result.status == "error"
    assert "Initial model request exceeds" in result.reason
    assert provider.calls == []


def with_pair_budget(config, budget, **search):
    data = config.model_dump()
    data["search"].update(search)
    data["benchmark"]["search_pair_budget"] = budget
    return RunConfig.model_validate(data)


def search_pairs_by_case(executor):
    counts: dict[str, int] = {}
    for _, action, payload in executor.calls:
        if action == "bench" and payload["phase"] == "search":
            name = payload["case"]["name"]
            counts[name] = counts.get(name, 0) + 1
    return {name: calls // 2 for name, calls in counts.items()}  # one call per side of a pair


def test_pair_budget_is_shared_by_search_cases_and_probe_slots(task, config, tmp_path, good_proposal):
    task = with_probes(task, two=True)
    slots = len(task.spec.workload.search) + 2
    config = with_pair_budget(config, 4 * slots + 1, probe_budget=2)
    result, executor, _ = run_fake(task, config, tmp_path, good_proposal)

    assert result.status == "improved"
    pairs = search_pairs_by_case(executor)
    names = [case.name for case in task.spec.workload.search] + ["probe-small", "probe-large"]
    # Every search input and every probe gets budget // slots pairs; the leftover pair is unspent.
    assert pairs == {name: 4 for name in names}
    assert sum(pairs.values()) <= config.benchmark.search_pair_budget


def test_pair_budget_without_probes_goes_to_the_search_cases(task, config, tmp_path, good_proposal):
    slots = len(task.spec.workload.search)
    config = with_pair_budget(config, 5 * slots)
    _, executor, _ = run_fake(task, config, tmp_path, good_proposal)

    assert search_pairs_by_case(executor) == {case.name: 5 for case in task.spec.workload.search}


def test_pair_budget_must_leave_three_pairs_per_input(task, config, tmp_path):
    task = with_probes(task, two=True)
    slots = len(task.spec.workload.search) + 2
    with pytest.raises(ConfigurationError, match="at least 3 are needed"):
        Optimizer(task, with_pair_budget(config, 3 * slots - 1, probe_budget=2), tmp_path / "run")


def test_pair_budget_excludes_search_remeasurement(config):
    data = config.model_dump()
    data["benchmark"].update({"search_pair_budget": 30, "search_remeasurement_pairs": 12})
    with pytest.raises(ValueError, match="cannot be combined"):
        RunConfig.model_validate(data)
