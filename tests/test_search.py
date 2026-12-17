from __future__ import annotations

import copy

import pytest

from llmopt.models import (
    CandidateResult,
    CheckFailure,
    Evaluation,
    Interval,
    ModelReply,
    PatchMetrics,
    ProbeResult,
    Proposal,
    WorkloadCase,
)
from llmopt.search import (
    DiversePolicy,
    FeedbackPolicy,
    IndependentPolicy,
    candidate_archive,
    select_best,
)
from llmopt.storage import canonical_json


def result(
    candidate_id: str,
    *,
    status: str = "measured",
    strategy: str = "algorithm",
    action: str = "explore",
    parent: str | None = None,
    eligible: bool = True,
    lower: float = 1.2,
    changed: int = 2,
    patch_id: str | None = None,
) -> CandidateResult:
    return CandidateResult.model_validate({
        "candidate_id": candidate_id,
        "status": status,
        "reason": "Eligible." if eligible else "Insufficient speedup.",
        "patch": PatchMetrics(
            changed_files=1,
            added_lines=changed,
            removed_lines=0,
            added_imports=[],
            sha256=patch_id or candidate_id.zfill(64),
        ),
        "evaluation": Evaluation(
            speedup=Interval(estimate=lower + 0.1, low=lower, high=lower + 0.2),
            cases=[],
            eligible=eligible,
            reasons=[] if eligible else ["Insufficient speedup."],
            confidence=0.95,
            phase="search",
        ) if status == "measured" else None,
        "strategy": strategy,
        "search_action": action,
        "parent_candidate_id": parent,
    })


def proposal_set(good_proposal: Proposal, history: list[CandidateResult]):
    return {item.candidate_id: good_proposal for item in history}


def test_feedback_includes_exact_failed_candidate_with_original_hash(good_proposal):
    failed = result("001", status="failed_checks")
    context = {"files": [{"path": "dedup.py", "sha256": "a" * 64}]}
    original = copy.deepcopy(context)

    request, feedback = FeedbackPolicy().request(context, [failed], {"001": good_proposal})

    assert request["repair_candidate"]["candidate"] == "001"
    assert request["repair_candidate"]["proposal"] == good_proposal.model_dump()
    assert feedback[0]["candidate"] == "001"
    assert feedback[0]["status"] == "failed_checks"
    assert context == original


def test_feedback_uses_latest_failed_patch_even_without_eligible_candidate(good_proposal):
    history = [result("001", status="failed_checks"), result("002", status="rejected_patch")]
    request, _ = FeedbackPolicy().request({}, history, proposal_set(good_proposal, history))
    assert request["repair_candidate"]["candidate"] == "002"
    assert "best_so_far" not in request


def test_feedback_does_not_invent_code_for_malformed_response():
    history = [CandidateResult(candidate_id="001", status="invalid_response", reason="Bad JSON")]
    request, feedback = FeedbackPolicy().request({}, history, {})
    assert "repair_candidate" not in request
    assert feedback[0]["status"] == "invalid_response"


def test_feedback_skips_missing_proposal_without_losing_outcome():
    history = [result("001")]
    request, feedback = FeedbackPolicy().request({}, history, {})
    assert "best_so_far" not in request
    assert feedback[0]["candidate"] == "001"


def test_feedback_carries_structured_check_failure(good_proposal):
    evidence = CheckFailure(kind="tests", stdout="Expected JSONDecodeError, got KeyError")
    failed = result("001", status="failed_checks").model_copy(update={"failure": evidence})
    _, feedback = FeedbackPolicy().request({}, [failed], {"001": good_proposal})
    assert feedback[0]["failure"] == evidence.model_dump()


def test_feedback_keeps_recent_outcomes_bounded(good_proposal):
    history = [result(f"{index:03d}") for index in range(1, 8)]
    _, feedback = FeedbackPolicy().request({}, history, proposal_set(good_proposal, history))
    assert [item["candidate"] for item in feedback] == ["004", "005", "006", "007"]


def test_diverse_summaries_describe_attempts_with_bounded_rationale(good_proposal):
    proposal = good_proposal.model_copy(update={"rationale": "Use a set for membership. " * 100})
    measured = result("001")
    request, feedback = DiversePolicy().request({}, [measured], {"001": proposal})
    for entry in (feedback[0], request["candidate_archive"][0]):
        assert entry["rationale"] == proposal.rationale[:1000]
        assert entry["rationale_truncated"] is True
        assert entry["edited_paths"] == [edit.path for edit in proposal.edits]
        assert entry["patch_sha256"] == measured.patch.sha256
        assert "edits" not in entry
    assert request["search_plan"]["action"] == "explore"
    assert "parent_proposal" not in request["search_plan"]


def test_independent_policy_preserves_original_context_and_no_feedback(good_proposal):
    context = {"files": [{"path": "dedup.py", "sha256": "a" * 64}]}
    history = [result("001", status="failed_checks")]
    request, feedback = IndependentPolicy().request(context, history, {"001": good_proposal})
    assert request == context
    assert feedback == []
    assert "repair_candidate" not in request
    assert "search_plan" not in request


def test_diverse_policy_rotates_different_strategy_families(good_proposal):
    policy = DiversePolicy()
    history = []
    strategies = []
    for index in range(4):
        request, _ = policy.request({}, history, proposal_set(good_proposal, history))
        plan = request["search_plan"]
        assert plan["action"] == "explore"
        assert plan["parent_candidate_id"] is None
        strategies.append(plan["strategy"])
        history.append(result(f"{index + 1:03d}", strategy=plan["strategy"]))
    assert strategies == ["algorithm", "data_structure", "allocation", "library"]


def test_diverse_policy_repairs_exact_candidate_then_resumes_exploration(good_proposal):
    policy = DiversePolicy()
    failed = result("001", status="failed_checks", strategy="algorithm")
    history = [failed]
    request, _ = policy.request({}, history, {"001": good_proposal})
    plan = request["search_plan"]
    assert plan["action"] == "repair"
    assert plan["strategy"] == "algorithm"
    assert plan["parent_candidate_id"] == "001"
    assert plan["parent_proposal"] == good_proposal.model_dump()

    history.append(result(
        "002", status="failed_checks", strategy="algorithm", action="repair", parent="001",
    ))
    request, _ = policy.request({}, history, proposal_set(good_proposal, history))
    assert request["search_plan"]["action"] == "explore"
    assert request["search_plan"]["strategy"] == "data_structure"


def test_diverse_policy_does_not_repair_provider_error_or_duplicate(good_proposal):
    policy = DiversePolicy()
    for status in ("provider_error", "duplicate", "failed_execution"):
        history = [result("001", status=status)]
        request, _ = policy.request({}, history, {"001": good_proposal})
        assert request["search_plan"]["action"] == "explore"
        assert request["search_plan"]["strategy"] == "data_structure"


@pytest.mark.parametrize("policy_type", [FeedbackPolicy, DiversePolicy])
def test_malformed_response_repeats_repair_the_original_schema_failure(policy_type, good_proposal):
    invalid = CandidateResult(
        candidate_id="002", status="invalid_response", reason="Extra top-level original_sha256",
        reply=ModelReply(text='{"original_sha256":"wrong"}', model="test"),
        search_action="explore", strategy="data_structure",
    )
    repeated = invalid.model_copy(update={"candidate_id": "003", "duplicate_of": "002"})
    history = [result("001"), invalid, repeated]
    request, feedback = policy_type().request({}, history, {"001": good_proposal})

    assert request["search_plan"]["action"] == "repair"
    assert request["search_plan"]["strategy"] is None
    assert request["search_plan"]["parent_candidate_id"] is None
    assert request["feedback_focus"]["candidate"] == "002"
    assert request["feedback_focus"]["status"] == "invalid_response"
    assert "best_so_far" not in request
    assert "repair_candidate" not in request
    assert "parent_proposal" not in request["search_plan"]
    schema_failure = feedback[-1]
    assert schema_failure["candidate"] == "002"
    assert schema_failure["response_excerpt"] == invalid.reply.text
    assert schema_failure["repeat_count"] == 1
    assert len(request["failure_memory"]["entries"]) == 1


@pytest.mark.parametrize("policy_type", [FeedbackPolicy, DiversePolicy])
def test_repeated_rejected_proposal_keeps_failure_and_changes_approach(policy_type, good_proposal):
    rejected = result("001", status="rejected_patch").model_copy(update={
        "reason": "Public signature changed", "patch": None,
    })
    repeated = rejected.model_copy(update={"candidate_id": "002", "duplicate_of": "001"})
    history = [rejected, repeated]
    request, feedback = policy_type().request({}, history, proposal_set(good_proposal, history))

    assert request["search_plan"]["action"] == "explore"
    assert request["feedback_focus"]["candidate"] == "001"
    assert request["feedback_focus"]["status"] == "rejected_patch"
    assert request["repeated_candidate"]["candidate"] == "001"
    assert feedback[0]["reason"] == "Public signature changed"
    assert feedback[0]["repeat_count"] == 1
    assert len(request["failure_memory"]["entries"]) == 1


@pytest.mark.parametrize("policy_type", [FeedbackPolicy, DiversePolicy])
def test_old_behavior_failure_survives_later_parents_and_recent_window(policy_type, good_proposal):
    failed = result("001", status="failed_checks").model_copy(update={
        "reason": "Exception type changed",
        "failure": CheckFailure(kind="tests", stdout="Expected JSONDecodeError, got KeyError"),
    })
    history = [failed, *[result(f"{index:03d}") for index in range(2, 8)]]
    request, feedback = policy_type().request({}, history, proposal_set(good_proposal, history))

    assert "001" not in {entry["candidate"] for entry in feedback}
    memory = request["failure_memory"]
    assert memory["entries"][0]["candidate"] == "001"
    assert memory["entries"][0]["status"] == "failed_checks"
    assert "JSONDecodeError" in memory["entries"][0]["evidence_excerpt"]
    assert memory["omitted_entries"] == 0
    assert request["feedback_focus"]["candidate"] != "001"


def test_failure_memory_bounds_distinct_evidence_and_prioritizes_checks(good_proposal):
    history = [CandidateResult(
        candidate_id=f"{index:03d}", status="invalid_response",
        reason=f"Schema failure {index}: " + "x" * 5000,
    ) for index in range(1, 10)]
    failed = result("010", status="failed_checks").model_copy(update={
        "reason": "Behavior changed", "failure": CheckFailure(kind="behavior", total_mismatches=1),
    })
    duplicate = failed.model_copy(update={"candidate_id": "011", "duplicate_of": "010"})
    history.extend([failed, duplicate])
    request, _ = FeedbackPolicy().request({}, history, proposal_set(good_proposal, history))

    memory = request["failure_memory"]
    assert len(canonical_json(memory)) <= 6000
    assert 0 < len(memory["entries"]) <= 6
    assert memory["entries"][0]["candidate"] == "010"
    assert memory["omitted_entries"] == 10 - len(memory["entries"])
    assert all(entry["candidate"] != "011" for entry in memory["entries"])
    assert any(entry["reason_truncated"] and entry["evidence_truncated"]
               for entry in memory["entries"])


def test_failure_memory_retains_probe_uncertainty_without_calling_it_a_regression(good_proposal):
    probe = ProbeResult(
        case=WorkloadCase(name="small", params={"size": 8}), status="inconclusive",
        reason="Confidence interval overlaps the case limit",
        evaluation=result("001", eligible=False).evaluation.model_copy(update={
            "verdict": "inconclusive", "guardrail_only": True,
        }),
    )
    history = [result("001").model_copy(update={"probes": [probe]})]
    request, _ = FeedbackPolicy().request({}, history, {"001": good_proposal})
    entry = request["failure_memory"]["entries"][0]

    assert entry["source"] == "probe"
    assert entry["status"] == "inconclusive"
    assert entry["verdict"] == "inconclusive"
    assert '"size":8' in entry["evidence_excerpt"]
    assert "Inconclusive timing remains uncertain" in request["failure_memory"]["instruction"]


def test_diverse_policy_is_deterministic_and_does_not_mutate_inputs(good_proposal):
    history = [result("001", status="failed_checks")]
    proposals = {"001": good_proposal}
    context = {"files": [{"path": "dedup.py", "content": "original source"}]}
    before = copy.deepcopy((context, history, proposals))
    first = DiversePolicy().request(context, history, proposals)
    second = DiversePolicy().request(context, history, proposals)
    assert first == second
    assert (context, history, proposals) == before
    assert first[0]["files"] == context["files"]


def test_archive_keeps_distinct_strategies_before_second_same_strategy(good_proposal):
    history = [
        result("001", strategy="algorithm", lower=2.0),
        result("002", strategy="algorithm", lower=1.8),
        result("003", strategy="data_structure", lower=1.5),
        result("004", strategy="allocation", lower=1.4),
    ]
    archive = candidate_archive(history, proposal_set(good_proposal, history), limit=3)
    assert [item.candidate_id for item in archive] == ["001", "003", "004"]


def test_archive_ignores_failed_missing_duplicate_and_validation_candidates(good_proposal):
    measured = result("001")
    validation = result("005").model_copy(update={
        "evaluation": result("005").evaluation.model_copy(update={"phase": "validation"}),
    })
    history = [
        measured,
        result("002", status="failed_checks"),
        result("003", patch_id=measured.patch.sha256),
        result("004"),
        validation,
    ]
    proposals = proposal_set(good_proposal, history)
    del proposals["004"]
    archive = candidate_archive(history, proposals, limit=3)
    assert [item.candidate_id for item in archive] == ["001"]


def test_archive_prioritizes_eligible_candidates_but_can_retain_measured_near_miss(good_proposal):
    history = [
        result("001", eligible=False, lower=3.0),
        result("002", strategy="allocation", eligible=True, lower=1.1),
    ]
    archive = candidate_archive(history, proposal_set(good_proposal, history), limit=2)
    assert [item.candidate_id for item in archive] == ["002", "001"]
    assert not archive[1].evaluation.eligible


def test_refinement_uses_exact_archive_parent_and_spreads_children(good_proposal):
    parent_profile = {"hotspots": [{"file": "dedup.py", "function": "unique_in_order"}]}
    history = [
        result("001", strategy="algorithm", lower=2.0).model_copy(update={"profile": parent_profile}),
        result("002", strategy="data_structure", lower=1.8),
        result("003", strategy="allocation", lower=1.6),
        result("004", strategy="library", lower=1.4),
    ]
    request, _ = DiversePolicy().request({}, history, proposal_set(good_proposal, history))
    plan = request["search_plan"]
    assert plan["action"] == "refine"
    assert plan["parent_candidate_id"] == "001"
    assert plan["parent_proposal"] == good_proposal.model_dump()
    assert plan["parent_profile"] == parent_profile
    assert "best_so_far" not in request
    assert "repair_candidate" not in request

    history.append(result(
        "005", status="duplicate", strategy="algorithm", action="refine", parent="001",
    ))
    request, _ = DiversePolicy().request({}, history, proposal_set(good_proposal, history))
    assert request["search_plan"]["action"] == "refine"
    assert request["search_plan"]["parent_candidate_id"] == "002"


def test_selection_still_requires_eligibility_and_uses_lower_bound_then_patch_size():
    history = [
        result("001", eligible=False, lower=10.0),
        result("002", lower=1.4, changed=6),
        result("003", lower=1.4, changed=2),
        result("004", lower=1.3, changed=1),
    ]
    assert select_best(history).candidate_id == "003"


def test_probe_guard_evaluation_cannot_select_or_archive_a_candidate(good_proposal):
    candidate = result("001")
    candidate = candidate.model_copy(update={
        "evaluation": candidate.evaluation.model_copy(update={"guardrail_only": True}),
    })
    assert select_best([candidate]) is None
    assert candidate_archive([candidate], {"001": good_proposal}) == []


def test_feedback_repair_keeps_only_one_full_candidate(good_proposal):
    history = [result("001"), result("002", status="failed_checks")]
    request, _ = FeedbackPolicy().request({}, history, proposal_set(good_proposal, history))
    assert request["repair_candidate"]["candidate"] == "002"
    assert request["repair_candidate"]["proposal"] == good_proposal.model_dump()
    assert "best_so_far" not in request
    assert request["best_so_far_summary"]["candidate"] == "001"
    assert "edits" not in request["best_so_far_summary"]


def test_a_guided_refine_sees_the_parent_profile_instead_of_the_original_diagnosis(good_proposal):
    parent = {"about": "Non-LLM measurement of best_so_far", "growth": "one call of best_so_far: ... ~n^1.0"}
    history = [result("001", status="failed_checks"), result("002").model_copy(update={"profile": parent})]
    context = {"files": [], "profile": {"hotspots": ["original"]}, "behavior_contract": {"facts": ["F1"]},
               "performance_advice": {"findings": ["min/max/remove"]}, "line_profile": {"lines": ["original"]}}
    request, _ = FeedbackPolicy(guided=True).request(context, history, proposal_set(good_proposal, history))
    assert request["search_plan"]["action"] == "refine" and request["search_plan"]["parent_candidate_id"] == "002"
    assert request["parent_profile"] == parent
    assert not {"profile", "performance_advice", "line_profile"} & set(request)
    assert request["behavior_contract"] == {"facts": ["F1"]}
    assert "where parent_profile says its time goes now" in request["search_plan"]["instruction"]
    # One instruction: the focus on the passing parent carries none of its own.
    assert "instruction" not in request["feedback_focus"]
    assert "materially different" not in canonical_json(request)
    from llmopt.providers.base import ADVICE_PROMPT, PARENT_PROMPT, PLAN_PROMPT, messages

    system = messages(request, [])[0]["content"]
    assert system.endswith(PARENT_PROMPT + "\n" + PLAN_PROMPT) and ADVICE_PROMPT not in system
    # v1 (and a guided parent without a profile) keep the original's sections and v1 wording.
    v1, _ = FeedbackPolicy().request(context, history, proposal_set(good_proposal, history))
    assert v1["line_profile"] == {"lines": ["original"]} and "parent_profile" not in v1
    assert v1["feedback_focus"]["instruction"].startswith("Use the measured evidence to choose a materially different")
    unprofiled = [history[0], result("002")]
    guided, _ = FeedbackPolicy(guided=True).request(context, unprofiled, proposal_set(good_proposal, unprofiled))
    assert "parent_profile" not in guided and guided["line_profile"] == {"lines": ["original"]}


def test_ranked_orders_eligible_candidates_like_select_best():
    from llmopt.search import ranked

    history = [result("001", lower=1.4), result("002", eligible=False, lower=9.0), result("003", lower=2.0),
               result("004", lower=1.4)]
    assert [item.candidate_id for item in ranked(history)] == ["003", "001", "004"]
    assert select_best(history) is ranked(history)[0]
