from __future__ import annotations

import copy
import json
from pathlib import Path

import httpx
import pytest

from conftest import FakeExecutor
from llmopt.baselines import (
    K, MAX_MODEL_CALLS, METHODS, MODEL_CALLS, BaselineResult, BaselineRunner, CoffePrompt, extract_generated_code, zero_shot_messages,
)
from llmopt.cli import main as cli_main
from llmopt.errors import ConfigurationError
from llmopt.models import ModelReply, Proposal, ProviderConfig
from llmopt.providers.base import messages
from llmopt.providers.chat import ChatCompletionsProvider

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "benchmarks" / "coffe" / "coffe-prompts.json"


class FakeMessageProvider:
    """Records every request; replies cycle through the given texts or proposals."""

    def __init__(self, replies):
        self.replies = replies
        self.calls: list[dict] = []
        self.closed = False

    def complete(self, request_messages, *, timeout, structured=True):
        self.calls.append({"messages": copy.deepcopy(request_messages), "timeout": timeout, "structured": structured})
        value = self.replies[(len(self.calls) - 1) % len(self.replies)]
        if isinstance(value, ModelReply):
            return value
        if isinstance(value, Proposal):
            value = value.model_dump_json()
        return ModelReply(text=value, model="unit-test", input_tokens=100, output_tokens=40)

    def close(self):
        self.closed = True


class SpeedExecutor(FakeExecutor):
    """Candidate NNN runs in seconds[NNN] (original 1.0 s)."""

    def __init__(self, seconds: dict[str, float]):
        super().__init__()
        self.seconds = seconds

    def run(self, project, action, payload, *, timeout=None):
        response = super().run(project, action, payload, timeout=timeout)
        if action == "bench" and project.name != "original":
            response["seconds"] = self.seconds.get(project.parent.name, 0.5)
        return response


def variant(proposal: Proposal, marker: str) -> Proposal:
    """The same proposal with a distinct trailing comment, so every patch is unique."""
    edit = proposal.edits[0]
    return proposal.model_copy(update={"edits": [edit.model_copy(update={"content": edit.content + f"# {marker}\n"})]})


def run_method(task, config, tmp_path, method, replies, *, executor=None, **kwargs):
    provider = FakeMessageProvider(replies)
    executor = executor or FakeExecutor()
    runner = BaselineRunner(task, config, tmp_path / method, method, provider=provider, executor=executor, **kwargs)
    return runner.run(), provider, executor


def bench_candidates(executor) -> set[str]:
    return {candidate for candidate, action, _ in executor.calls if action == "bench" and candidate != "original"}


def test_budget_is_at_most_the_pipelines_four_calls():
    assert set(MODEL_CALLS) == set(METHODS)
    assert MAX_MODEL_CALLS == 4 == K
    assert MODEL_CALLS == {"coffe-generate": 1, "zero-shot": 1, "best-of-k": 4, "self-refine": 4}


@pytest.mark.parametrize("method", ["zero-shot", "best-of-k", "self-refine"])
def test_every_call_uses_the_configured_timeout_and_proposal_format(task, config, tmp_path, good_proposal, method):
    result, provider, _ = run_method(task, config, tmp_path, method, [variant(good_proposal, str(i)) for i in range(4)])
    assert len(provider.calls) == result.model_calls == MODEL_CALLS[method]
    assert all(call["structured"] and call["timeout"] <= config.provider.timeout_seconds for call in provider.calls)
    # Same task context for every method: the description and the editable files.
    first = provider.calls[0]["messages"]
    payload = json.loads(first[1]["content"].split("\n", 1)[1])
    assert payload["task"] == task.spec.description
    assert [item["path"] for item in payload["files"]] == task.spec.project.editable
    assert payload["files"][0]["source"] == (task.project / task.spec.project.editable[0]).read_text()
    assert "workloads" not in payload and "constraints" not in payload
    assert result.input_tokens_known == 100 * len(provider.calls)
    assert result.token_usage_complete and provider.closed


def test_zero_shot_delivers_a_test_passing_patch_without_timing(task, config, tmp_path, good_proposal):
    result, provider, executor = run_method(task, config, tmp_path, "zero-shot", [good_proposal])
    assert result.status == "improved" and result.accepted_candidate == "001"
    assert result.candidates[0].status == "passed_tests"
    assert not bench_candidates(executor)
    # Tests only: never an observation of a workload.
    assert not [call for call in executor.calls if call[1] == "observe"]
    run = tmp_path / "zero-shot"
    assert (run / "accepted.patch").read_text() == (run / "candidates/001/patch.diff").read_text() != ""
    saved = BaselineResult.model_validate_json((run / "result.json").read_text())
    assert saved.status == "improved" and saved.method == "zero-shot"
    for name in ("task.json", "config.json", "baseline.json", "host.json", "source-manifest.json",
                 "worker-environment.json", "candidates/001/messages.json", "candidates/001/model-reply.json",
                 "candidates/001/proposal.json", "candidates/001/project", "report.md"):
        assert (run / name).exists(), name


def test_zero_shot_that_fails_the_tests_keeps_the_original(task, config, tmp_path, good_proposal):
    executor = FakeExecutor()
    executor.failed_candidates = {"001"}
    result, _, _ = run_method(task, config, tmp_path, "zero-shot", [good_proposal], executor=executor)
    assert result.status == "unchanged" and result.accepted_candidate is None
    assert result.candidates[0].status == "failed_checks"
    assert result.candidates[0].failure.kind == "tests"
    assert (tmp_path / "zero-shot" / "accepted.patch").read_text() == ""


def test_best_of_k_makes_k_independent_calls_and_keeps_the_fastest_test_passing(task, config, tmp_path, good_proposal):
    # 001 fast but fails tests, 002 1.5x, 003 2.5x, 004 1.25x.
    executor = SpeedExecutor({"001": 0.1, "002": 0.66, "003": 0.4, "004": 0.8})
    executor.failed_candidates = {"001"}
    proposals = [variant(good_proposal, str(i)) for i in range(4)]
    result, provider, _ = run_method(task, config, tmp_path, "best-of-k", proposals, executor=executor)
    assert len(provider.calls) == K
    # Independent: every request is the same zero-shot request, no feedback.
    assert all(call["messages"] == provider.calls[0]["messages"] for call in provider.calls)
    assert provider.calls[0]["messages"] == zero_shot_messages(task, tmp_path / "best-of-k" / "original")
    assert bench_candidates(executor) == {"002", "003", "004"}
    assert result.status == "improved" and result.accepted_candidate == "003"
    selection = json.loads((tmp_path / "best-of-k" / "selection.json").read_text())
    assert selection["candidate"] == "003"


def test_best_of_k_ignores_the_pipelines_guardrails_and_confidence_bounds(task, config, tmp_path, good_proposal):
    # 1.02x is below min_speedup 1.05: the pipeline would reject it; a raw best-of-k keeps it.
    executor = SpeedExecutor({"001": 1 / 1.02, "002": 1.2, "003": 1.1, "004": 1.3})
    proposals = [variant(good_proposal, str(i)) for i in range(4)]
    result, _, _ = run_method(task, config, tmp_path, "best-of-k", proposals, executor=executor)
    assert result.status == "improved" and result.accepted_candidate == "001"
    assert not result.candidates[0].evaluation.eligible


def test_best_of_k_keeps_the_original_when_nothing_is_faster(task, config, tmp_path, good_proposal):
    executor = SpeedExecutor({"001": 1.2, "002": 1.0, "003": 1.5, "004": 2.0})
    proposals = [variant(good_proposal, str(i)) for i in range(4)]
    result, _, _ = run_method(task, config, tmp_path, "best-of-k", proposals, executor=executor)
    assert result.status == "unchanged" and result.accepted_candidate is None
    assert "not faster" in result.reason


def test_best_of_k_times_a_repeated_patch_once(task, config, tmp_path, good_proposal):
    executor = SpeedExecutor({})
    result, provider, _ = run_method(task, config, tmp_path, "best-of-k", [good_proposal], executor=executor)
    assert len(provider.calls) == K
    assert [item.status for item in result.candidates] == ["measured", "duplicate", "duplicate", "duplicate"]
    assert bench_candidates(executor) == {"001"}
    assert result.accepted_candidate == "001"


def test_self_refine_feeds_back_test_failures_and_timing_and_keeps_the_fastest(task, config, tmp_path, good_proposal):
    executor = SpeedExecutor({"002": 0.5, "003": 0.8, "004": 0.25})
    executor.failed_candidates = {"001"}
    proposals = [variant(good_proposal, str(i)) for i in range(4)]
    result, provider, _ = run_method(task, config, tmp_path, "self-refine", proposals, executor=executor)
    assert len(provider.calls) == K
    lengths = [len(call["messages"]) for call in provider.calls]
    assert lengths == [2, 4, 6, 8]
    second, third = provider.calls[1]["messages"], provider.calls[2]["messages"]
    assert second[2] == {"role": "assistant", "content": proposals[0].model_dump_json()}
    assert "failed the project's tests" in second[3]["content"] and "test failure" in second[3]["content"]
    assert "passed the project's tests" in third[5]["content"] and "speedup 2.000x" in third[5]["content"]
    # The conversation starts with exactly the zero-shot request.
    assert second[:2] == provider.calls[0]["messages"]
    assert result.status == "improved" and result.accepted_candidate == "004"


def test_self_refine_retries_after_a_provider_error_without_a_fake_turn(task, config, tmp_path, good_proposal):
    error = ModelReply(text="", model="unit-test", error="Provider transport failed.")
    result, provider, _ = run_method(task, config, tmp_path, "self-refine", [error, good_proposal])
    assert len(provider.calls) == K
    assert provider.calls[1]["messages"] == provider.calls[0]["messages"]
    assert result.candidates[0].status == "provider_error"
    assert result.status == "improved"


def test_versions_tested_before_the_budget_ran_out_remain_selectable(task, config, tmp_path, good_proposal):
    class ExpiringProvider(FakeMessageProvider):
        runner = None

        def complete(self, request_messages, *, timeout, structured=True):
            reply = super().complete(request_messages, timeout=timeout, structured=structured)
            self.runner.deadline.ends = self.runner.deadline.clock() - 1
            return reply

    provider = ExpiringProvider([good_proposal])
    runner = BaselineRunner(task, config, tmp_path / "run", "best-of-k", provider=provider, executor=SpeedExecutor({}))
    provider.runner = runner
    result = runner.run()
    assert len(provider.calls) == 1 and result.model_calls == 1
    assert result.status == "improved" and result.accepted_candidate == "001"
    assert any("budget ran out" in warning for warning in result.warnings)


def test_invalid_response_and_rejected_patch_are_recorded(task, config, tmp_path, good_proposal):
    stale = good_proposal.model_copy(update={"edits": [good_proposal.edits[0].model_copy(update={"original_sha256": "0" * 64})]})
    result, _, _ = run_method(task, config, tmp_path, "best-of-k", ["not json", stale, good_proposal, good_proposal])
    assert [item.status for item in result.candidates] == ["invalid_response", "rejected_patch", "measured", "duplicate"]


def test_signature_guard_is_not_applied_but_legality_guards_are(task, config, tmp_path, good_proposal):
    edit = good_proposal.edits[0]
    renamed = edit.content.replace("def unique_in_order(values", "def unique_in_order(items", 1)
    assert renamed != edit.content
    changed = good_proposal.model_copy(update={"edits": [edit.model_copy(update={"content": renamed.replace("values", "items")})]})
    result, _, _ = run_method(task, config, tmp_path, "zero-shot", [changed])
    assert result.candidates[0].status == "passed_tests"
    third_party = good_proposal.model_copy(update={"edits": [edit.model_copy(update={"content": "import numpy\n" + edit.content})]})
    result, _, _ = run_method(task, config, tmp_path / "again", "zero-shot", [third_party])
    assert result.candidates[0].status == "rejected_patch" and "third-party" in result.candidates[0].reason


# ---- B0: COFFE's own prompt ----


HE_PROMPT = CoffePrompt(dataset="openai_humaneval", task_id="HumanEval/0", entry_point="has_close_elements",
                        record_sha256="x", source_commit="c",
                        prompt="from typing import List\n\n\ndef has_close_elements(numbers: List[float], "
                               "threshold: float) -> bool:\n    \"\"\" Doc. \"\"\"")
MBPP_PROMPT = CoffePrompt(dataset="mbpp", task_id=414, entry_point="overlapping", record_sha256="x",
                          source_commit="c", prompt="... overlapping(list1,list2) for the task.\n```python")


@pytest.mark.parametrize(("reply", "expected"), [
    ("Here it is:\n```python\ndef overlapping(a, b):\n    return bool(set(a) & set(b))\n```\nDone.",
     "def overlapping(a, b):\n    return bool(set(a) & set(b))\n"),
    # A reply that continues COFFE's opened ```python fence.
    ("def overlapping(a, b):\n    return any(x in b for x in a)\n```",
     "def overlapping(a, b):\n    return any(x in b for x in a)\n"),
    # Prefers the block that defines the entry point.
    ("```python\nimport os\n```\n```python\ndef overlapping(a, b):\n    return False\n```",
     "def overlapping(a, b):\n    return False\n"),
])
def test_generated_code_is_extracted_like_a_chat_completion(reply, expected):
    assert extract_generated_code(reply, MBPP_PROMPT) == expected


def test_humaneval_body_only_reply_completes_the_prompt_and_keeps_its_imports():
    body = "    return any(abs(a - b) < threshold for i, a in enumerate(numbers) for b in numbers[i + 1:])\n"
    code = extract_generated_code(body, HE_PROMPT)
    assert code is not None and code.startswith(HE_PROMPT.prompt)
    full = "```python\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    return False\n```"
    code = extract_generated_code(full, HE_PROMPT)
    assert code == "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    return False\n"


def test_no_code_is_an_invalid_response():
    assert extract_generated_code("I cannot help with that.", MBPP_PROMPT) is None


def test_unknown_method_is_a_configuration_error(task, config, tmp_path):
    with pytest.raises(ConfigurationError, match="Unknown baseline method"):
        BaselineRunner(task, config, tmp_path / "run", "best-of-99")


# ---- providers: one request format for every method ----

def chat_provider(monkeypatch, captured, **overrides):
    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={
            "model": "m", "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })

    monkeypatch.setenv("TEST_API_KEY", "k")
    config = ProviderConfig(kind="chat-completions", model="m", api_key_env="TEST_API_KEY", **overrides)
    return ChatCompletionsProvider(config, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_pipeline_request_is_unchanged_and_baselines_share_its_limits(monkeypatch):
    captured: list[dict] = []
    model = chat_provider(monkeypatch, captured, response_format="json_object", token_parameter="max_tokens",
                          max_output_tokens=6000)
    model.generate({"files": []}, [], timeout=10)
    model.complete([{"role": "user", "content": "x"}], timeout=10)
    model.complete([{"role": "user", "content": "y"}], timeout=10, structured=False)
    pipeline, structured, free = captured
    assert list(pipeline) == ["model", "messages", "max_tokens", "response_format"]
    assert pipeline["messages"] == messages({"files": []}, [])
    assert pipeline["response_format"] == structured["response_format"] == {"type": "json_object"}
    assert "response_format" not in free
    assert pipeline["max_tokens"] == structured["max_tokens"] == free["max_tokens"] == 6000


def test_cli_runs_a_replayed_baseline(tmp_path, monkeypatch, good_proposal):
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps([good_proposal.model_dump()]))
    calls = []

    def fake_run(self):
        calls.append((self.method, self.config.provider.kind, self.config.search.seed))
        return BaselineResult(method=self.method, task="t", status="unchanged", reason="r", selection_rule="s",
                              model_calls=0, elapsed_seconds=0)

    monkeypatch.setattr(BaselineRunner, "run", fake_run)
    code = cli_main(["baseline", str(ROOT / "examples/ordered_dedup/task.toml"), "--method", "zero-shot",
                     "--replay", str(replay), "--seed", "43", "--backend", "local", "--output", str(tmp_path / "out")])
    assert code == 0 and calls == [("zero-shot", "replay", 43)]


# ---- ablation: B3 + the pipeline's contract briefing (--guidance contract) ----

BRIEFING = {"behavior_contract": {"about": "Facts measured by running the ORIGINAL f.", "facts": ["F1: fact."],
                                  "examples": []}}


class StubContract:
    def to_json(self):
        return {"facts": [{"id": "F1"}]}


def test_contract_ablation_briefs_every_request_with_the_same_budget(task, config, tmp_path, good_proposal,
                                                                     monkeypatch):
    from llmopt import contract as contract_module
    from llmopt.providers.base import CONTRACT_PROMPT

    seen = []

    def briefing(executor, original, spec, *, seed, budget_seconds):
        seen.append((seed, budget_seconds))
        return BRIEFING, StubContract()

    monkeypatch.setattr(contract_module, "contract_briefing", briefing)
    executor = SpeedExecutor({"002": 0.5, "003": 0.8, "004": 0.25})
    proposals = [variant(good_proposal, str(i)) for i in range(4)]
    result, provider, _ = run_method(task, config, tmp_path, "self-refine", proposals, executor=executor,
                                     guidance="contract")
    assert seen == [(config.search.seed, config.search.guidance_seconds * 2 / 3)]
    assert len(provider.calls) == result.model_calls == MODEL_CALLS["self-refine"]
    for call in provider.calls:
        system, user = call["messages"][:2]
        assert system["content"].endswith("\n" + CONTRACT_PROMPT)
        assert json.loads(user["content"].split("\n", 1)[1])["behavior_contract"] == BRIEFING["behavior_contract"]
    recorded = json.loads((tmp_path / "self-refine" / "baseline.json").read_text())
    assert recorded["guidance"] == "contract" and recorded["model_calls"] == MODEL_CALLS["self-refine"]
    assert (tmp_path / "self-refine" / "guidance" / "contract.json").is_file()
    # Without the ablation the request and baseline.json are exactly as before.
    plain, provider, _ = run_method(task, config, tmp_path / "plain", "self-refine", proposals, executor=SpeedExecutor({}))
    assert "guidance" not in json.loads((tmp_path / "plain" / "self-refine" / "baseline.json").read_text())
    original = tmp_path / "plain" / "self-refine" / "original"
    assert provider.calls[0]["messages"] == zero_shot_messages(task, original) == zero_shot_messages(task, original, {})


def test_contract_ablation_options_are_validated(task, config, tmp_path):
    with pytest.raises(ConfigurationError, match="Unknown baseline guidance"):
        BaselineRunner(task, config, tmp_path / "run", "self-refine", guidance="full")
    with pytest.raises(ConfigurationError, match="no contract briefing"):
        BaselineRunner(task, config, tmp_path / "run", "coffe-generate", guidance="contract",
                       coffe_prompts=PROMPTS)


def test_cli_passes_the_guidance_option(tmp_path, monkeypatch, good_proposal):
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps([good_proposal.model_dump()]))
    calls = []

    def fake_run(self):
        calls.append((self.method, self.guidance))
        return BaselineResult(method=self.method, task="t", status="unchanged", reason="r", selection_rule="s",
                              model_calls=0, elapsed_seconds=0)

    monkeypatch.setattr(BaselineRunner, "run", fake_run)
    for extra, expected in (([], "off"), (["--guidance", "contract"], "contract")):
        assert cli_main(["baseline", str(ROOT / "examples/ordered_dedup/task.toml"), "--method", "self-refine",
                         "--replay", str(replay), "--backend", "local", "--output", str(tmp_path / expected),
                         *extra]) == 0
        assert calls[-1] == ("self-refine", expected)


# ---- one request budget for every method (max_context_chars; configs/local-v2.toml) ----

def test_fit_conversation_cuts_earlier_replies_then_drops_the_oldest_rounds():
    from llmopt.baselines import EARLIER_REPLY_CHARS, fit_conversation
    from llmopt.storage import canonical_json

    head = [{"role": "system", "content": "s"}, {"role": "user", "content": "u" * 1000}]
    rounds = [[{"role": "assistant", "content": f"{i}" * 9000}, {"role": "user", "content": f"feedback {i}"}]
              for i in range(3)]
    conversation = head + [message for item in rounds for message in item]
    same, notes = fit_conversation(conversation, 10**6)
    assert same == conversation and notes == []
    cut, notes = fit_conversation(conversation, 20_000)
    assert notes == ["earlier replies cut"] and len(cut) == len(conversation)
    assert len(cut[2]["content"]) < EARLIER_REPLY_CHARS + 200 and cut[6] == conversation[6]
    assert len(canonical_json(cut)) <= 20_000
    dropped, notes = fit_conversation(conversation, 13_000)
    assert "oldest round dropped" in notes and dropped[:2] == head and dropped[-2:] == conversation[-2:]
    assert len(canonical_json(dropped)) <= 13_000


@pytest.mark.parametrize("method", ["zero-shot", "best-of-k", "self-refine"])
def test_no_baseline_request_exceeds_the_shared_limit(task, config, tmp_path, good_proposal, method):
    """Replies of about 9,000 characters (2-3k tokens each): before, B3's fourth request carried all
    three in full; now every request of every method fits max_context_chars, and B3 makes all calls."""
    from llmopt.storage import canonical_json

    limit = len(canonical_json(messages_for_zero_shot(task, tmp_path))) + 14_000
    config = config.model_copy(update={"search": config.search.model_copy(update={"max_context_chars": limit})})
    padded = [variant(good_proposal, "x" * 9000 + str(i)) for i in range(4)]
    result, provider, _ = run_method(task, config, tmp_path, method, padded)
    assert len(provider.calls) == MODEL_CALLS[method]
    assert all(len(canonical_json(call["messages"])) <= limit for call in provider.calls)
    if method == "self-refine":
        assert any("trimmed to fit max_context_chars" in warning for warning in result.warnings)


def messages_for_zero_shot(task, tmp_path):
    from llmopt.baselines import zero_shot_messages
    from llmopt.paths import snapshot_project

    original = tmp_path / "zero-shot-original"
    snapshot_project(task.project, original, task.spec.project)
    return zero_shot_messages(task, original)


def test_no_pipeline_request_exceeds_the_shared_limit(task, config, tmp_path, good_proposal):
    from conftest import FakeProvider
    from llmopt.optimizer import Optimizer
    from llmopt.storage import canonical_json

    limit = 14_000
    config = config.model_copy(update={"search": config.search.model_copy(
        update={"max_context_chars": limit, "max_candidates": 4})})
    executor = FakeExecutor()
    executor.failed_candidates = {"001", "002", "003"}
    replies = [variant(good_proposal, "x" * 9000 + str(i)) for i in range(4)]
    Optimizer(task, config, tmp_path / "run", executor=executor, provider=FakeProvider(replies)).run()
    sizes = [len(canonical_json(json.loads(path.read_text()))) for path in (tmp_path / "run").glob("candidates/*/messages.json")]
    assert sizes and max(sizes) <= limit
