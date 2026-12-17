"""Search feedback, counterexample deduplication and observation across hash seeds."""
from __future__ import annotations

import hashlib
import json
import shutil
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import FakeProvider
from llmopt.budget import Deadline
from llmopt.config import LoadedTask, load_task
from llmopt.evaluator import Evaluator
from llmopt.execution import WorkerExecutor
from llmopt.models import (
    BenchmarkConfig, Counterexample, ExecutionConfig, Proposal, RunConfig, WorkloadCase,
)
from llmopt.optimizer import MODEL_COUNTEREXAMPLES, Optimizer
from llmopt.behavior_io import observe_batch
from llmopt.oracle import BehaviorEvidence, BehaviorOracle, Cases, OracleCounterexample
from llmopt.runtime.observations import capture_call
from llmopt.storage import RunStore
from llmopt.validation import V2Run

ROOT = Path(__file__).resolve().parents[1]
FAST_TIMING = {"validation_pairs": 5, "search_pairs": 3, "values_per_process": 1, "min_time_seconds": 0.001,
               "memory_repeats": 1, "bootstrap_samples": 100}

# ----------------------------------------------------------------------------- a toy that empties its argument

ORIGINAL = textwrap.dedent('''\
    def total(values):
        """Sum of the values; empties the list while summing (callers rely on it)."""
        result = 0
        while values:
            result += values.pop()
        return result
''')
# Fails the declared checks: never empties the list.
KEEPS = textwrap.dedent('''\
    def total(values):
        return sum(values)
''')
# Passes the declared checks (both declared inputs are short), fails on longer generated inputs.
GATED = textwrap.dedent('''\
    def total(values):
        result = sum(values)
        if len(values) < 5:
            values.clear()
        return result
''')
CORRECT = textwrap.dedent('''\
    def total(values):
        result = sum(values)
        values.clear()
        return result
''')

ADAPTER = textwrap.dedent('''\
    import random
    from pathlib import Path
    from typing import Any

    from llmopt.runtime.observations import capture_call


    def generate(size, kind, rng):
        return [[rng.randrange(-9, 10) for _ in range(size)]]


    def _arguments(params: dict[str, Any]) -> list[Any]:
        if "kind" in params:
            return generate(params["n"], params["kind"], random.Random(params["seed"]))
        return [list(params["values"])]


    def prepare(project: Path, params: dict[str, Any]):
        from solution import total

        arguments = _arguments(params)
        return lambda: total(list(arguments[0]))


    def observe(project: Path, params: dict[str, Any]) -> dict[str, Any]:
        from solution import total

        return capture_call(total, tuple(_arguments(params)))
''')

TESTS = textwrap.dedent('''\
    import unittest

    from solution import total


    class Test(unittest.TestCase):
        def test_sum(self):
            self.assertEqual(total([1, 2, 3]), 6)
            self.assertEqual(total([]), 0)


    if __name__ == "__main__":
        unittest.main()
''')

TASK = textwrap.dedent('''\
    schema_version = 1
    name = "toy-total"
    description = "Sum values, emptying the list."

    [project]
    root = "project"
    include = ["solution.py", "tests"]
    editable = ["solution.py"]
    protected = ["tests"]

    [checks]
    command = ["{python}", "-m", "unittest", "discover", "-s", "tests"]
    timeout_seconds = 30

    [workload]
    adapter = "workload.py"

    [workload.domain]
    size = "n"
    min_size = 0
    max_size = 300
    kinds = ["random"]

    [[workload.search]]
    name = "short"
    params = {values = [1, 2, 3]}

    [[workload.search]]
    name = "one"
    params = {values = [4]}

    [[workload.validation]]
    name = "held-out-validation"
    params = {values = [7, 7, 7, 7, 7, 7, 7, 7]}
''')


def make_task(tmp_path: Path) -> LoadedTask:
    root = tmp_path / "task"
    (root / "project" / "tests").mkdir(parents=True)
    (root / "project" / "solution.py").write_text(ORIGINAL, encoding="utf-8")
    (root / "project" / "tests" / "test_solution.py").write_text(TESTS, encoding="utf-8")
    (root / "workload.py").write_text(ADAPTER, encoding="utf-8")
    (root / "task.toml").write_text(TASK, encoding="utf-8")
    return load_task(root / "task.toml")


def proposal_for(task: LoadedTask, source: str) -> Proposal:
    digest = hashlib.sha256((task.project / "solution.py").read_bytes()).hexdigest()
    return Proposal.model_validate({"rationale": "Faster.", "edits": [
        {"path": "solution.py", "original_sha256": digest, "content": source},
    ]})


def shown_counterexamples(payload: dict[str, Any]) -> list[str]:
    """Every counterexample one request shows, from every place one can appear (with repeats)."""
    context = payload["context"]
    found = [entry["counterexample"] for entry in context.get("counterexamples", [])]
    focus = context.get("feedback_focus") or {}
    if "counterexample" in focus:
        found.append(json.dumps(focus["counterexample"]))
    for attempt in payload["previous_attempts"]:
        failures = [attempt.get("failure")] + [probe.get("failure") for probe in attempt.get("probes", [])]
        for failure in failures:
            found.extend(item["readable"] or item["case_name"] for item in (failure or {}).get("counterexamples", []))
    return found


@pytest.mark.integration
def test_repairs_see_at_most_two_confirmed_search_counterexamples_naming_the_broken_fact(tmp_path):
    task = make_task(tmp_path)
    config = RunConfig.model_validate({
        "execution": {"backend": "local"},
        "search": {"mode": "feedback", "max_candidates": 3, "max_run_seconds": 600, "profile": False,
                   "guidance": "contract", "guidance_seconds": 30},
        "behavior": {"generated_inputs": 24, "max_size": 40, "validation_inputs": 24, "validation_max_size": 40},
        "benchmark": FAST_TIMING,
    })
    provider = FakeProvider([proposal_for(task, source) for source in (KEEPS, GATED, CORRECT)])
    out = tmp_path / "out"
    result = Optimizer(task, config, out, allow_unsafe_local=True, provider=provider).run()
    first, second = result.candidates[0], result.candidates[1]

    # The contract states the fact the candidates break; no prover run without element paths.
    contract = json.loads((out / "guidance" / "contract.json").read_text())
    emptied = next(fact for fact in contract["facts"] if fact["kind"] == "mutation")
    assert "EMPTIES" in emptied["text"]
    assert any("no element paths" in note for note in contract["notes"])
    assert not any(path.name.endswith("-small_scope") for path in (out / "jobs").iterdir())

    # Candidate 1 fails the declared checks: the search oracle re-observes the contract's smallest
    # inputs and the failing cases (each side alone); its confirmed counterexamples replace the raw
    # excerpts and name the broken fact.
    assert first.status == "failed_checks" and first.failure is not None
    assert 1 <= len(first.failure.counterexamples) <= MODEL_COUNTEREXAMPLES
    for item in first.failure.counterexamples:
        assert item.readable.startswith("called with total(")
        assert f"This breaks the behavior contract: {emptied['id']}:" in item.readable
    failing = json.loads((out / "candidates" / "001" / "behavior-failing-cases.json").read_text())
    assert failing["verdict"] == "different" and set(failing["by_source"]) == {"contract-small", "failing-search-cases"}
    assert not (out / "candidates" / "001" / "counterexamples.json").exists()
    checks = json.loads((out / "candidates" / "001" / "checks.json").read_text())
    assert checks["failure"]["counterexamples"], "the raw excerpts stay in the artifact"
    repair, repair_feedback = provider.calls[1]
    assert [entry["candidates"] for entry in repair["counterexamples"]] == [["001"]] * len(first.failure.counterexamples)
    assert "failure_memory" not in repair and "counterexample" not in repair["feedback_focus"]
    assert "failure" not in repair_feedback[0]  # shown once, in counterexamples

    # Candidate 2 passes the declared checks; the search oracle confirms a difference on longer
    # generated inputs and the readable text names the contract fact.
    assert second.status == "failed_checks" and second.failure is not None
    shown = second.failure.counterexamples
    assert 1 <= len(shown) <= MODEL_COUNTEREXAMPLES
    behavior = json.loads((out / "candidates" / "002" / "behavior.json").read_text())
    confirmed = {item["case"]["name"] for item in behavior["counterexamples"]}
    assert {item.case_name for item in shown} <= confirmed
    assert len(behavior["counterexamples"]) <= MODEL_COUNTEREXAMPLES  # confirmation stops at the cap
    for item in shown:
        assert f"This breaks the behavior contract: {emptied['id']}:" in item.readable
        assert item.readable.startswith("called with total(")
    third_request = provider.calls[2]
    assert f"This breaks the behavior contract: {emptied['id']}:" in json.dumps(third_request)

    # Every request: at most two distinct counterexamples per candidate, nothing from validation.
    forbidden = {"held-out-validation", "behavior-validation"}
    validation_behavior = out / "validation" / "behavior.json"
    if validation_behavior.is_file():
        evidence = json.loads(validation_behavior.read_text())
        forbidden |= set(evidence["mismatches"]) | set(evidence["unusable"])
        forbidden |= {item["case"]["name"] for item in evidence["counterexamples"]}
    search_inputs = json.loads((out / "behavior-inputs.json").read_text())
    for path in sorted(out.glob("candidates/*/messages.json")):
        text = path.read_text()
        assert not any(name in text for name in forbidden), (path, forbidden)
        assert "validation/" not in text
        payload = json.loads(json.loads(text)[1]["content"])
        shown = shown_counterexamples(payload)
        assert len(shown) == len(set(shown)) <= 3, (path, shown)  # each once, the latest three
    assert search_inputs  # the search oracle prepared its own inputs before call 1


@pytest.mark.integration
@pytest.mark.parametrize("behavior", [False, True], ids=["v1", "oracle-only"])
def test_declared_failures_without_a_contract(tmp_path, behavior):
    """v1 keeps its raw excerpts; with only the oracle on, the oracle confirms the failing cases."""
    task = make_task(tmp_path)
    config = RunConfig.model_validate({
        "execution": {"backend": "local"},
        "search": {"mode": "feedback", "max_candidates": 1, "max_run_seconds": 300, "profile": False},
        **({"behavior": {"generated_inputs": 8, "max_size": 20}} if behavior else {}),
    })
    out = tmp_path / "out"
    result = Optimizer(task, config, out, allow_unsafe_local=True, provider=FakeProvider([proposal_for(task, KEEPS)])).run()
    failure = result.candidates[0].failure
    assert failure is not None and failure.kind == "behavior"
    if not behavior:
        assert [item.case_name for item in failure.counterexamples] == ["short", "one"]
        assert all(item.readable == "" for item in failure.counterexamples)
        assert not (out / "candidates" / "001" / "behavior-failing-cases.json").exists()
    else:
        assert 1 <= len(failure.counterexamples) <= MODEL_COUNTEREXAMPLES
        assert failure.counterexamples[0].readable.startswith("called with total([")
        assert "the original mutates argument 1 to []" in failure.counterexamples[0].readable
        assert (out / "candidates" / "001" / "behavior-failing-cases.json").is_file()


# Correct, except that it exhausts the recursion limit on [4] (the declared case "one", which the
# project's tests do not cover).
EXHAUSTS = textwrap.dedent('''\
    def total(values):
        if values == [4]:
            def deep(n):
                return 1 + deep(n + 1)
            deep(0)
        result = sum(values)
        values.clear()
        return result
''')


@pytest.mark.integration
@pytest.mark.parametrize("settings", ["v1", "oracle-only", "contract"])
def test_a_resource_limit_on_a_declared_case_is_a_failed_execution_in_v2(tmp_path, settings):
    """The behavior kernel decides a failed declared check in v2: a candidate that hits a resource
    limit (and shows no confirmed difference) failed to execute; v1 keeps "Behavior differs"."""
    task = make_task(tmp_path)
    search: dict[str, Any] = {"mode": "feedback", "max_candidates": 1, "max_run_seconds": 300, "profile": False}
    if settings == "contract":
        search.update(guidance="contract", guidance_seconds=30)
    config = RunConfig.model_validate({
        "execution": {"backend": "local"}, "search": search,
        **({"behavior": {"generated_inputs": 8, "max_size": 20}} if settings != "v1" else {}),
    })
    out = tmp_path / "out"
    result = Optimizer(task, config, out, allow_unsafe_local=True,
                       provider=FakeProvider([proposal_for(task, EXHAUSTS)])).run()
    candidate = result.candidates[0]
    if settings == "v1":
        assert candidate.status == "failed_checks" and candidate.reason == "Behavior differs on: one."
        return
    assert candidate.status == "failed_execution", candidate.reason
    assert "e.g. one: the candidate hits Python's recursion limit" in candidate.reason
    evidence = json.loads((out / "candidates" / "001" / "behavior-failing-cases.json").read_text())
    assert evidence["incomplete_kind"] == "failed_execution" and evidence["failure_kinds"] == {"one": "limit"}
    assert evidence["counterexamples"] == []


def oracle_counterexample(name: str, readable: str) -> OracleCounterexample:
    detail = Counterexample(case_name=name, params_json="{}", observation_path="/result",
                            expected_json="1", actual_json="2", readable=readable)
    observation = capture_call(lambda: 1)
    return OracleCounterexample(case=WorkloadCase(name=name), source="generated", readable=readable,
                                detail=detail, expected=observation, actual=observation)


@pytest.mark.parametrize("phase", ["search", "validation", "referee"])
def test_only_search_phase_counterexamples_are_shown_and_at_most_two(phase):
    evidence = BehaviorEvidence(
        phase=phase, seed=1, verdict="different", reason="", planned=3, compared=3,
        counterexamples=[oracle_counterexample(f"c{index}", f"called with f({index})") for index in range(3)],
    )
    shown = Optimizer._shown_counterexamples(SimpleNamespace(v2=V2Run()), evidence)  # type: ignore[arg-type]
    if phase == "search":
        assert [item.case_name for item in shown] == ["c0", "c1"]
        assert shown[0].readable == "called with f(0)"
    else:
        assert shown == []


def test_a_second_counterexample_is_shown_only_when_it_breaks_other_facts(monkeypatch):
    broken = {"c0": ["F1: keeps the list"], "c1": ["F1: keeps the list"], "c2": ["F2: returns a new list"]}
    monkeypatch.setattr("llmopt.contract.breaks_contract", lambda contract, expected, actual: broken[expected["case"]])
    examples = [oracle_counterexample(f"c{index}", f"called with f({index})").model_copy(
        update={"expected": {"case": f"c{index}"}}) for index in range(3)]
    evidence = BehaviorEvidence(phase="search", seed=1, verdict="different", reason="", planned=3, compared=3,
                                counterexamples=examples)
    shown = Optimizer._shown_counterexamples(SimpleNamespace(v2=V2Run()), evidence)  # type: ignore[arg-type]
    assert [item.case_name for item in shown] == ["c0", "c2"]
    assert shown[1].readable.endswith("This breaks the behavior contract: F2: returns a new list")


# ----------------------------------------------------------------------------- hash seeds: one code path


class RecordingExecutor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def run(self, project, action, payload, **options):
        self.calls.append((action, payload, options))
        return {"results": [{"name": case["name"], "digest": "d"} for case in payload["cases"]]}


def test_oracle_batches_carry_the_hash_seed_only_when_set(tmp_path):
    task = make_task(tmp_path)
    executor = RecordingExecutor()
    evaluator = SimpleNamespace(executor=executor, task=task.spec, store=RunStore(tmp_path / "run"))
    for seed in (None, 7):
        executor.calls.clear()
        oracle = BehaviorOracle(evaluator, tmp_path, task.spec.workload.domain, phase="search", seed=1,  # type: ignore[arg-type]
                                hash_seed=seed)
        evidence = oracle.compare(tmp_path, Cases("c", [WorkloadCase(name="a"), WorkloadCase(name="b")]))
        assert evidence.verdict == "same"
        assert executor.calls and all(action == "observe_batch" for action, _, _ in executor.calls)
        expected = {} if seed is None else {"hash_seed": 7}
        assert all(options == expected for _, _, options in executor.calls)
    # The default request is the same as before the option existed.
    assert observe_batch(executor, tmp_path, [WorkloadCase(name="a")], budget_seconds=2.0)[0]["digest"] == "d"
    assert executor.calls[-1] == ("observe_batch", {
        "cases": [{"name": "a", "params": {}, "weight": 1.0}], "budget_seconds": 2.0, "full": False, "inputs": False,
    }, {})


@pytest.mark.integration
def test_oracle_under_a_hash_seed_sees_hash_order_dependence(tmp_path):
    fixture = ROOT / "tests" / "fixtures" / "integrity" / "hashseed"
    original, candidate = tmp_path / "original", tmp_path / "candidate"
    for target in (original, candidate):
        shutil.copytree(fixture / "project", target)
    source = (fixture / "project" / "words.py").read_text()
    (candidate / "words.py").write_text(source.replace("return sorted(set(words))", "return list(set(words))"))
    spec = load_task(ROOT / "tests" / "fixtures" / "integrity" / "micro" / "task.toml").spec
    store = RunStore(tmp_path / "run")
    executor = WorkerExecutor(ExecutionConfig(backend="local", timeout_seconds=60), BenchmarkConfig(), store,
                              fixture / "workload.py", ["."], Deadline(600), allow_unsafe_local=True)
    evaluator = Evaluator(executor, spec, BenchmarkConfig(), store, seed=1)
    words = ["ant", "bee", "cat", "dog", "elk", "fox", "gnu", "hen"]
    cases = [WorkloadCase(name=f"w{size}", params={"function": "unique_sorted", "words": words[:size]})
             for size in range(3, 9)]
    verdicts = {}
    for seed in range(4):
        oracle = BehaviorOracle(evaluator, original, None, phase="search", seed=1, hash_seed=seed)
        verdicts[seed] = oracle.compare(candidate, Cases("words", cases)).verdict
    assert set(verdicts.values()) <= {"same", "different"}
    # set() order of strings follows PYTHONHASHSEED: some seed exposes the unsorted result.
    assert "different" in verdicts.values(), verdicts


def test_confirmed_counterexamples_are_the_failure_memory_each_shown_once():
    from llmopt.models import CandidateResult, CheckFailure
    from llmopt.search import FeedbackPolicy, counterexamples

    def failed(name: str, *texts: str) -> CandidateResult:
        examples = [Counterexample(case_name=f"domain-{text}", params_json="{}", observation_path="/result",
                                   expected_json="1", actual_json="2", readable=f"called with f({text})")
                    for text in texts]
        return CandidateResult(candidate_id=name, status="failed_checks", reason="Behavior differs.",
                               failure=CheckFailure(kind="behavior", counterexamples=examples))

    history = [failed("001", "a", "b"), failed("002", "b", "c"), failed("003", "d")]
    # The latest three distinct ones, oldest first; a repeat names every candidate that showed it.
    assert counterexamples(history) == [
        {"candidates": ["001", "002"], "counterexample": "called with f(b)"},
        {"candidates": ["002"], "counterexample": "called with f(c)"},
        {"candidates": ["003"], "counterexample": "called with f(d)"}]
    context, feedback = FeedbackPolicy(guided=True).request({"files": []}, history, {})
    assert context["counterexamples"] == counterexamples(history)
    assert "failure_memory" not in context and "counterexample" not in context["feedback_focus"]
    assert all("failure" not in attempt for attempt in feedback)
    assert "domain-" not in json.dumps(context["counterexamples"])
    # v1 keeps its failure records and failure memory.
    context, feedback = FeedbackPolicy().request({"files": []}, history, {})
    assert "counterexamples" not in context and context["failure_memory"]
    assert all(attempt["failure"]["counterexamples"] for attempt in feedback)
