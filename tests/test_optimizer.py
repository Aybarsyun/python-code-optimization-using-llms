import json

import pytest

from conftest import FakeExecutor, FakeProvider
from llmopt.context import SourceContext
from llmopt.errors import BudgetExceeded, ConfigurationError, ExecutionError
from llmopt.hotspot_context import HotspotContext
from llmopt.models import ModelReply
from llmopt.optimizer import Optimizer
from llmopt.paths import tree_hashes
from llmopt.providers.base import messages
from llmopt.storage import canonical_json


def run_fake(task, config, tmp_path, proposal, *, executor=None, provider=None):
    executor = executor or FakeExecutor()
    provider = provider or FakeProvider([proposal])
    runner = Optimizer(task, config, tmp_path / "run", executor=executor, provider=provider)
    return runner.run(), executor, provider


def test_end_to_end_acceptance(task, config, tmp_path, good_proposal):
    before = tree_hashes(task.project)
    result, executor, provider = run_fake(task, config, tmp_path, good_proposal)
    assert result.status == "improved"
    assert result.accepted_candidate == "001"
    assert result.validation.eligible
    assert (tmp_path / "run/accepted.patch").read_text()
    assert tree_hashes(task.project) == before
    assert provider.closed
    assert result.input_tokens_known == 100
    assert result.output_tokens_known == 40


def test_injected_hotspot_context_reaches_provider(task, config, tmp_path, good_proposal):
    provider = FakeProvider([good_proposal])
    result = Optimizer(
        task, config, tmp_path / "run", executor=FakeExecutor(), provider=provider,
        context_builder=HotspotContext(config.search.max_context_chars),
    ).run()
    assert result.status == "improved"
    context, _ = provider.calls[0]
    hot = context["hotspot_summary"]["user_code"][0]
    assert hot["symbol"] == "unique_in_order"
    assert hot["in_editable_file"] is True
    assert "unseen-scale" not in canonical_json(context)
    assert "duplicate-heavy" not in canonical_json(context)


def test_initial_request_over_budget_is_configuration_error(task, config, tmp_path, good_proposal):
    context = SourceContext(100_000).build(task.spec, task.project, {})
    limit = len(canonical_json(messages(context, []))) - 1
    assert len(canonical_json(context)) < limit
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "max_context_chars": limit, "profile": False,
    })})
    result, _, provider = run_fake(task, config, tmp_path, good_proposal)
    assert result.status == "error"
    assert "Initial model request exceeds max_context_chars" in result.reason
    assert provider.calls == []
    assert (tmp_path / "run/accepted.patch").read_text() == ""


def test_feedback_over_budget_still_validates_previous_best(task, config, tmp_path, good_proposal):
    context = SourceContext(100_000).build(task.spec, task.project, {})
    limit = len(canonical_json(messages(context, [])))
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "max_context_chars": limit, "profile": False, "max_candidates": 2,
    })})
    result, _, provider = run_fake(task, config, tmp_path, good_proposal)
    assert result.status == "improved"
    assert len(provider.calls) == 1
    assert any("feedback exceeded" in warning for warning in result.warnings)
    assert result.validation.eligible


def test_original_failure_prevents_model_calls(task, config, tmp_path, good_proposal):
    executor = FakeExecutor()
    executor.original_fails = True
    result, _, provider = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    assert result.status == "error"
    assert provider.calls == []
    assert (tmp_path / "run/accepted.patch").read_text() == ""


def test_failed_candidate_not_timed(task, config, tmp_path, good_proposal):
    executor = FakeExecutor()
    executor.failed_candidates.add("001")
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    assert result.status == "unchanged"
    assert result.candidates[0].status == "failed_checks"
    assert not any(action == "bench" for _, action, _ in executor.calls)


def test_no_fallback_after_final_validation_failure(task, config, tmp_path, good_proposal):
    executor = FakeExecutor()
    executor.validation_slowdown = True
    result, _, provider = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    assert result.selected_candidate == "001"
    assert result.status == "unchanged"
    assert result.accepted_candidate is None
    assert len(provider.calls) == 1
    assert (tmp_path / "run/accepted.patch").read_text() == ""


def test_final_behavior_failure_prevents_final_timing(task, config, tmp_path, good_proposal):
    executor = FakeExecutor()
    executor.mismatch_names.add("unseen-scale")
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    assert result.status == "unchanged"
    assert result.selected_candidate == "001"
    assert not any(payload.get("phase") == "validation" for _, _, payload in executor.calls)


def test_hidden_cases_never_reach_provider(task, config, tmp_path, good_proposal):
    result, _, provider = run_fake(task, config, tmp_path, good_proposal)
    text = json.dumps(provider.calls)
    assert "unseen-scale" not in text
    assert "duplicate-heavy" not in text
    events = [json.loads(line) for line in (tmp_path / "run/events.jsonl").read_text().splitlines()]
    locked = next(item["sequence"] for item in events if item["event"] == "selection.locked")
    validation = [item["sequence"] for item in events if item.get("phase") == "validation"]
    assert validation and min(validation) > locked


def test_duplicate_patch_not_remeasured(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={"max_candidates": 2})})
    result, _, provider = run_fake(task, config, tmp_path, good_proposal)
    assert len(provider.calls) == 2
    assert result.candidates[1].status == "duplicate"


def test_independent_search_receives_no_feedback(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={"max_candidates": 2, "mode": "independent"})})
    _, _, provider = run_fake(task, config, tmp_path, good_proposal)
    assert all(feedback == [] for _, feedback in provider.calls)
    assert provider.calls[0][0] == provider.calls[1][0]


def test_feedback_search_receives_outcome_and_best_patch(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={"max_candidates": 2})})
    _, _, provider = run_fake(task, config, tmp_path, good_proposal)
    context, feedback = provider.calls[1]
    assert feedback[0]["candidate"] == "001"
    assert context["best_so_far"]["edits"][0]["path"] == "dedup.py"


def test_single_mode_calls_provider_once(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={"max_candidates": 8, "mode": "single"})})
    _, _, provider = run_fake(task, config, tmp_path, good_proposal)
    assert len(provider.calls) == 1


def test_invalid_model_output_is_counted(task, config, tmp_path, good_proposal):
    provider = FakeProvider(["not json"])
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, provider=provider)
    assert result.candidates[0].status == "invalid_response"
    assert result.input_tokens_known == 100
    assert result.token_usage_complete


def test_provider_error_is_recorded(task, config, tmp_path, good_proposal):
    provider = FakeProvider([ModelReply(text="", model="test", error="upstream failure")])
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, provider=provider)
    assert result.candidates[0].status == "provider_error"
    assert not result.token_usage_complete


def test_memory_regression_rejects_candidate(task, config, tmp_path, good_proposal):
    executor = FakeExecutor()
    executor.memory_ratio = 2.0
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    assert result.status == "unchanged"
    assert result.selected_candidate is None


def test_run_directory_cannot_be_in_source(task, config):
    with pytest.raises(ConfigurationError, match="outside"):
        Optimizer(task, config, task.project / "runs")


def test_existing_run_not_overwritten(task, config, tmp_path):
    (tmp_path / "run").mkdir()
    with pytest.raises(ConfigurationError, match="already exists"):
        Optimizer(task, config, tmp_path / "run")


def test_provider_retry_makes_billing_incomplete(task, config, tmp_path, good_proposal):
    reply = ModelReply(text=good_proposal.model_dump_json(), model="test", input_tokens=100, output_tokens=40, transport_attempts=2)
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, provider=FakeProvider([reply]))
    assert not result.token_usage_complete
    assert any("Retried" in warning for warning in result.warnings)


def test_failed_candidate_code_and_test_evidence_reach_repair(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={"max_candidates": 2})})
    executor = FakeExecutor()
    executor.failed_candidates.add("001")
    result, _, provider = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    context, feedback = provider.calls[1]
    assert context["repair_candidate"]["proposal"] == good_proposal.model_dump()
    assert feedback[0]["failure"]["stderr"] == "test failure"
    assert result.candidates[0].failure.kind == "tests"
    assert "unseen-scale" not in json.dumps(provider.calls)


def test_behavior_counterexample_reaches_repair_without_holdouts(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={"max_candidates": 2})})
    executor = FakeExecutor()
    executor.mismatch_names.add("medium")
    _, _, provider = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    _, feedback = provider.calls[1]
    counterexample, = feedback[0]["failure"]["counterexamples"]
    assert counterexample["case_name"] == "medium"
    assert counterexample["expected_json"] == "false"
    assert counterexample["actual_json"] == "true"
    assert "duplicate-heavy" not in json.dumps(provider.calls)


def test_diverse_mode_records_plan_and_uses_exact_failed_parent(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "mode": "diverse", "max_candidates": 3,
    })})
    executor = FakeExecutor()
    executor.failed_candidates.add("001")
    result, _, provider = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    plans = [context["search_plan"] for context, _ in provider.calls]
    assert [(plan["action"], plan["strategy"]) for plan in plans] == [
        ("explore", "algorithm"), ("repair", "algorithm"), ("explore", "data_structure"),
    ]
    assert plans[1]["parent_proposal"] == good_proposal.model_dump()
    assert result.candidates[1].parent_candidate_id == "001"
    assert result.candidates[1].search_action == "repair"
    assert "unseen-scale" not in json.dumps(provider.calls)


def test_diverse_mode_profiles_eligible_candidate_only_on_search_workload(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={"mode": "diverse"})})
    result, executor, _ = run_fake(task, config, tmp_path, good_proposal)
    assert result.status == "improved"
    profiles = [(candidate, payload) for candidate, action, payload in executor.calls if action == "profile"]
    assert [candidate for candidate, _ in profiles] == ["original", "001"]
    assert all(payload["case"]["name"] == task.spec.workload.search[-1].name for _, payload in profiles)
    assert result.candidates[0].profile["hotspots"][0]["function"] == "unique_in_order"
    assert (tmp_path / "run/candidates/001/profile.json").is_file()


def test_optional_candidate_profile_failure_preserves_measured_candidate(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={"mode": "diverse"})})
    executor = FakeExecutor()

    def unavailable(project, action, payload):
        if action == "profile" and project.name != "original":
            raise ExecutionError("Profiler unavailable")

    executor.on_run = unavailable
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    assert result.status == "improved"
    assert result.candidates[0].profile["status"] == "unavailable"
    assert any("re-profile unavailable" in warning for warning in result.warnings)


def test_candidate_profile_cannot_mutate_evaluated_snapshot(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={"mode": "diverse"})})
    executor = FakeExecutor()

    def mutate(project, action, payload):
        if action == "profile" and project.name != "original":
            target = project / "dedup.py"
            target.chmod(0o644)
            target.write_text("def unique_in_order(values): return []\n")

    executor.on_run = mutate
    result, _, _ = run_fake(task, config, tmp_path, good_proposal, executor=executor)
    assert result.status == "unchanged"
    assert result.candidates[0].status == "failed_execution"
    assert "snapshot changed during profiling" in result.candidates[0].reason
    assert result.selected_candidate is None


def test_diverse_no_profile_does_not_start_profiler(task, config, tmp_path, good_proposal):
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "mode": "diverse", "profile": False,
    })})
    result, executor, _ = run_fake(task, config, tmp_path, good_proposal)
    assert result.status == "improved"
    assert result.candidates[0].profile is None
    assert not any(action == "profile" for _, action, _ in executor.calls)


def test_diverse_initial_plan_counts_against_context_budget(task, config, tmp_path, good_proposal):
    context = SourceContext(100_000).build(task.spec, task.project, {})
    limit = len(canonical_json(messages(context, [])))
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "mode": "diverse", "max_context_chars": limit, "profile": False,
    })})
    result, _, provider = run_fake(task, config, tmp_path, good_proposal)
    assert result.status == "error"
    assert "Initial model request exceeds" in result.reason
    assert not provider.calls


def scripted_measurement_verdicts(monkeypatch, sequence):
    """Exercise the real measurement path while controlling only its decision."""
    from llmopt.statistics import summarize

    remaining = list(sequence)

    def controlled_summary(measurements, config, constraints, *, seed, phase):
        expected_phase, verdict = remaining.pop(0)
        assert phase == expected_phase
        evaluation = summarize(measurements, config, constraints, seed=seed, phase=phase)
        return evaluation.model_copy(update={
            "verdict": verdict,
            "eligible": verdict == "pass",
            "reasons": [] if verdict == "pass" else [f"Controlled {verdict} verdict."],
        })

    monkeypatch.setattr("llmopt.evaluator.summarize", controlled_summary)
    return remaining


def test_search_remeasurement_replaces_evidence_and_preserves_both_rounds(
    task, config, tmp_path, good_proposal, monkeypatch,
):
    config = config.model_copy(update={"benchmark": config.benchmark.model_copy(update={
        "search_remeasurement_pairs": 7,
    })})
    remaining = scripted_measurement_verdicts(monkeypatch, [
        ("search", "inconclusive"), ("search", "pass"), ("validation", "pass"),
    ])

    result, executor, provider = run_fake(task, config, tmp_path, good_proposal)

    assert not remaining
    assert result.status == "improved"
    candidate, = result.candidates
    assert candidate.search_remeasurements == 1
    assert candidate.evaluation.verdict == "pass"
    assert all(case.pairs == 7 for case in candidate.evaluation.cases)
    assert len(provider.calls) == 1
    first = json.loads((tmp_path / "run/candidates/001/evaluation.json").read_text())
    followup = json.loads((tmp_path / "run/candidates/001/remeasurement/evaluation.json").read_text())
    assert first["verdict"] == "inconclusive"
    assert {case["pairs"] for case in first["cases"]} == {3}
    assert followup == candidate.evaluation.model_dump()
    selected = json.loads((tmp_path / "run/candidates/001/measurement-selection.json").read_text())
    assert selected["stage"] == "remeasurement"
    assert selected["search_remeasurements"] == 1
    assert "remeasurement/evaluation.json" in json.dumps(selected)
    search_calls = [payload for _, action, payload in executor.calls
                    if action == "bench" and payload["phase"] == "search"]
    validation_calls = [payload for _, action, payload in executor.calls
                        if action == "bench" and payload["phase"] == "validation"]
    assert len(search_calls) == 2 * (3 + 7) * len(task.spec.workload.search)
    assert {payload["case"]["name"] for payload in search_calls} == {
        case.name for case in task.spec.workload.search
    }
    assert len(validation_calls) == 2 * 5 * len(task.spec.workload.search + task.spec.workload.validation)


@pytest.mark.parametrize("followup_verdict", ["inconclusive", "fail"])
def test_search_remeasurement_never_repeats_until_pass(
    task, config, tmp_path, good_proposal, monkeypatch, followup_verdict,
):
    config = config.model_copy(update={"benchmark": config.benchmark.model_copy(update={
        "search_remeasurement_pairs": 7,
    })})
    remaining = scripted_measurement_verdicts(monkeypatch, [
        ("search", "inconclusive"), ("search", followup_verdict),
    ])
    result, executor, _ = run_fake(task, config, tmp_path, good_proposal)
    assert not remaining
    assert result.status == "unchanged"
    assert result.selected_candidate is None
    assert result.candidates[0].search_remeasurements == 1
    assert result.candidates[0].evaluation.verdict == followup_verdict
    assert not any(payload.get("phase") == "validation" for _, _, payload in executor.calls)
    if followup_verdict == "inconclusive":
        assert "inconclusive" in (tmp_path / "run/report.md").read_text()


@pytest.mark.parametrize("reserve,verdict", [(0, "inconclusive"), (7, "fail"), (7, "pass")])
def test_search_remeasurement_requires_enabled_reserve_and_inconclusive_verdict(
    task, config, tmp_path, good_proposal, monkeypatch, reserve, verdict,
):
    config = config.model_copy(update={"benchmark": config.benchmark.model_copy(update={
        "search_remeasurement_pairs": reserve,
    })})
    script = [("search", verdict)]
    if verdict == "pass":
        script.append(("validation", "pass"))
    remaining = scripted_measurement_verdicts(monkeypatch, script)
    result, executor, _ = run_fake(task, config, tmp_path, good_proposal)
    assert not remaining
    assert result.candidates[0].search_remeasurements == 0
    assert not (tmp_path / "run/candidates/001/remeasurement").exists()
    search_calls = [payload for _, action, payload in executor.calls
                    if action == "bench" and payload["phase"] == "search"]
    assert len(search_calls) == 2 * 3 * len(task.spec.workload.search)


def test_inconclusive_final_validation_is_never_remeasured(
    task, config, tmp_path, good_proposal, monkeypatch,
):
    config = config.model_copy(update={"benchmark": config.benchmark.model_copy(update={
        "search_remeasurement_pairs": 7,
    })})
    remaining = scripted_measurement_verdicts(monkeypatch, [
        ("search", "pass"), ("validation", "inconclusive"),
    ])
    result, executor, _ = run_fake(task, config, tmp_path, good_proposal)
    assert not remaining
    assert result.status == "unchanged"
    assert result.validation.verdict == "inconclusive"
    assert result.candidates[0].search_remeasurements == 0
    validation_calls = [payload for _, action, payload in executor.calls
                        if action == "bench" and payload["phase"] == "validation"]
    assert len(validation_calls) == 2 * 5 * len(task.spec.workload.search + task.spec.workload.validation)


@pytest.mark.parametrize("failure", [BudgetExceeded("Run budget exhausted"), ExecutionError("Worker failed")])
def test_failed_search_remeasurement_does_not_fall_back_to_initial_evidence(
    task, config, tmp_path, good_proposal, monkeypatch, failure,
):
    from llmopt.evaluator import Evaluator

    config = config.model_copy(update={"benchmark": config.benchmark.model_copy(update={
        "search_remeasurement_pairs": 7,
    })})
    remaining = scripted_measurement_verdicts(monkeypatch, [("search", "inconclusive")])
    measure = Evaluator.measure
    calls = []

    def fail_followup(self, *args, **kwargs):
        calls.append(kwargs.get("search_remeasurement", False))
        if kwargs.get("search_remeasurement"):
            raise failure
        return measure(self, *args, **kwargs)

    monkeypatch.setattr(Evaluator, "measure", fail_followup)
    result, _, _ = run_fake(task, config, tmp_path, good_proposal)
    assert not remaining
    assert calls == [False, True]
    assert result.status == "unchanged"
    assert result.candidates[0].status == "failed_execution"
    assert result.candidates[0].search_remeasurements == 1
    assert result.candidates[0].evaluation is None
    assert result.selected_candidate is None
    assert (tmp_path / "run/candidates/001/evaluation.json").is_file()


@pytest.mark.parametrize("changed_source", ["original", "candidate"])
def test_source_change_between_search_rounds_prevents_remeasurement(
    task, config, tmp_path, good_proposal, monkeypatch, changed_source,
):
    from llmopt.evaluator import Evaluator

    config = config.model_copy(update={"benchmark": config.benchmark.model_copy(update={
        "search_remeasurement_pairs": 7,
    })})
    remaining = scripted_measurement_verdicts(monkeypatch, [("search", "inconclusive")])
    measure = Evaluator.measure
    calls = []

    def mutate_after_initial(self, original, candidate, *args, **kwargs):
        calls.append(kwargs.get("search_remeasurement", False))
        evaluation = measure(self, original, candidate, *args, **kwargs)
        target = (original if changed_source == "original" else candidate) / "dedup.py"
        target.chmod(0o644)
        target.write_text("def unique_in_order(values): return []\n")
        return evaluation

    monkeypatch.setattr(Evaluator, "measure", mutate_after_initial)
    result, _, _ = run_fake(task, config, tmp_path, good_proposal)
    assert not remaining
    assert calls == [False]
    assert result.status == "unchanged"
    assert result.candidates[0].status == "failed_execution"
    assert result.candidates[0].evaluation is None
    assert result.selected_candidate is None


@pytest.mark.parametrize("mode", ["feedback", "diverse"])
@pytest.mark.parametrize("failure_kind", ["response", "rejected_patch"])
def test_repeated_invalid_attempts_stop_feedback_search_with_original_failure(
    task, config, tmp_path, good_proposal, mode, failure_kind,
):
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "mode": mode, "max_candidates": 6,
    })})
    if failure_kind == "response":
        proposal = "not json"
        expected_status = "invalid_response"
    else:
        proposal = good_proposal.model_copy(update={"edits": [
            good_proposal.edits[0].model_copy(update={"original_sha256": "0" * 64}),
        ]})
        expected_status = "rejected_patch"

    result, executor, provider = run_fake(task, config, tmp_path, proposal)

    assert result.status == "unchanged"
    assert len(provider.calls) == 3
    first, *repeats = result.candidates
    assert first.status == expected_status
    assert first.duplicate_of is None
    for repeated in repeats:
        assert repeated.status == expected_status
        assert repeated.duplicate_of == "001"
        assert repeated.duplicate_kind == failure_kind
        assert repeated.evaluation is None
        assert repeated.failure is None
    if failure_kind == "rejected_patch":
        assert all("Stale original_sha256" in candidate.reason for candidate in result.candidates)
    assert not any(candidate != "original" for candidate, _, _ in executor.calls)
    assert (tmp_path / "run/accepted.patch").read_text() == ""


@pytest.mark.parametrize("failure_kind", ["response", "rejected_patch"])
def test_independent_search_keeps_budget_after_repeated_invalid_attempts(
    task, config, tmp_path, good_proposal, failure_kind,
):
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "mode": "independent", "max_candidates": 5,
    })})
    if failure_kind == "response":
        proposal = "not json"
    else:
        proposal = good_proposal.model_copy(update={"edits": [
            good_proposal.edits[0].model_copy(update={"original_sha256": "0" * 64}),
        ]})

    result, _, provider = run_fake(task, config, tmp_path, proposal)

    assert result.status == "unchanged"
    assert len(provider.calls) == 5
    assert all(feedback == [] for _, feedback in provider.calls)
    assert all(candidate.duplicate_of is None for candidate in result.candidates)
    assert all(candidate.duplicate_kind is None for candidate in result.candidates)


@pytest.mark.parametrize("invalid_kind", ["schema", "stale_hash"])
def test_correcting_response_or_source_hash_reaches_checks_for_same_edit_body(
    task, config, tmp_path, good_proposal, invalid_kind,
):
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "max_candidates": 2,
    })})
    invalid = good_proposal.model_dump()
    if invalid_kind == "schema":
        invalid["unexpected_field"] = "invalid schema, otherwise identical edit"
        expected_status = "invalid_response"
    else:
        invalid["edits"][0]["original_sha256"] = "0" * 64
        expected_status = "rejected_patch"
    provider = FakeProvider([json.dumps(invalid), good_proposal])

    result, executor, _ = run_fake(
        task, config, tmp_path, good_proposal, provider=provider,
    )

    assert result.candidates[0].status == expected_status
    corrected = result.candidates[1]
    assert corrected.status == "measured"
    assert corrected.duplicate_of is None
    assert corrected.evaluation.eligible
    assert any(candidate == "002" and action == "checks"
               for candidate, action, _ in executor.calls)
    assert result.accepted_candidate == "002"


def test_comment_and_format_variants_skip_checks_and_timing_as_same_syntax(
    task, config, tmp_path, good_proposal,
):
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "max_candidates": 2,
    })})
    variant = good_proposal.model_copy(update={"edits": [
        good_proposal.edits[0].model_copy(update={
            "content": "# Different presentation, same Python statements.\n\n"
            + good_proposal.edits[0].content.replace("seen = set()", "seen=set()"),
        }),
    ]})
    provider = FakeProvider([good_proposal, variant])

    result, executor, _ = run_fake(
        task, config, tmp_path, good_proposal, provider=provider,
    )

    original, duplicate = result.candidates
    assert original.status == "measured"
    assert duplicate.status == "duplicate"
    assert duplicate.duplicate_of == "001"
    assert duplicate.duplicate_kind == "syntax"
    assert duplicate.evaluation is None
    assert duplicate.patch.sha256 != original.patch.sha256
    assert not any(candidate == "002" for candidate, _, _ in executor.calls)
    assert result.accepted_candidate == "001"


def test_changed_executable_expression_is_checked_after_syntax_duplicate(
    task, config, tmp_path, good_proposal,
):
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "max_candidates": 3,
    })})
    comment_variant = good_proposal.model_copy(update={"edits": [
        good_proposal.edits[0].model_copy(update={
            "content": "# Same implementation.\n" + good_proposal.edits[0].content,
        }),
    ]})
    changed = good_proposal.model_copy(update={"edits": [
        good_proposal.edits[0].model_copy(update={
            "content": good_proposal.edits[0].content.replace("return result", "return result.copy()"),
        }),
    ]})
    provider = FakeProvider([good_proposal, comment_variant, changed])

    result, executor, _ = run_fake(
        task, config, tmp_path, good_proposal, provider=provider,
    )

    assert result.candidates[1].duplicate_kind == "syntax"
    assert result.candidates[2].status == "measured"
    assert result.candidates[2].duplicate_of is None
    assert any(candidate == "003" and action == "checks"
               for candidate, action, _ in executor.calls)


@pytest.mark.parametrize("validation_slowdown", [False, True])
def test_invalid_repeat_stop_still_freshly_validates_earlier_best(
    task, config, tmp_path, good_proposal, validation_slowdown,
):
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "max_candidates": 6,
    })})
    provider = FakeProvider([good_proposal, "not json", "not json", "not json"])
    executor = FakeExecutor()
    executor.validation_slowdown = validation_slowdown

    result, executor, provider = run_fake(
        task, config, tmp_path, good_proposal, executor=executor, provider=provider,
    )

    assert len(provider.calls) == 4
    assert result.selected_candidate == "001"
    assert result.candidates[-1].duplicate_of == "002"
    assert result.validation is not None
    assert any(candidate == "001" and payload.get("phase") == "validation"
               for candidate, _, payload in executor.calls)
    assert result.status == ("unchanged" if validation_slowdown else "improved")
    assert result.accepted_candidate == (None if validation_slowdown else "001")


def test_new_valid_candidate_resets_invalid_repetition_streak(
    task, config, tmp_path, good_proposal,
):
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "max_candidates": 7,
    })})
    provider = FakeProvider(["not json", "not json", good_proposal, "not json", "not json"])

    result, executor, provider = run_fake(
        task, config, tmp_path, good_proposal, provider=provider,
    )

    assert len(provider.calls) == 5
    assert result.candidates[1].duplicate_of == "001"
    assert result.candidates[2].status == "measured"
    assert result.candidates[2].duplicate_of is None
    assert result.candidates[3].duplicate_of == "001"
    assert result.candidates[4].duplicate_of == "001"
    assert result.accepted_candidate == "003"
    assert any(candidate == "003" and payload.get("phase") == "validation"
               for candidate, _, payload in executor.calls)


def test_malformed_and_syntax_repeats_share_consecutive_repeat_limit(
    task, config, tmp_path, good_proposal,
):
    config = config.model_copy(update={"search": config.search.model_copy(update={
        "max_candidates": 6,
    })})
    comment_variant = good_proposal.model_copy(update={"edits": [
        good_proposal.edits[0].model_copy(update={
            "content": "# Same implementation.\n" + good_proposal.edits[0].content,
        }),
    ]})
    provider = FakeProvider([good_proposal, "not json", "not json", comment_variant])

    result, _, provider = run_fake(task, config, tmp_path, good_proposal, provider=provider)

    assert len(provider.calls) == 4
    assert result.candidates[2].status == "invalid_response"
    assert result.candidates[2].duplicate_kind == "response"
    assert result.candidates[3].status == "duplicate"
    assert result.candidates[3].duplicate_kind == "syntax"
    assert result.accepted_candidate == "001"
