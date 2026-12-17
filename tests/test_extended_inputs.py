"""Extended inputs (oracle.Extended): sizes beyond the domain's max_size, checked against the
original's memoized reference ([workload.domain] reference = "memoize"), refute-only.

A toy fib task stands in for he55/he63/mbpp84/mbpp103: the plain original is exponential, so the
regular domain stops at 20; the reference reaches 300, where Binet (wrong from 71) and a 64-entry
table are wrong while iterative and lru_cache rewrites agree.
"""
from __future__ import annotations

import shutil
import textwrap
from pathlib import Path
from typing import Any

import pytest

from llmopt import oracle as oracle_module
from llmopt.behavior_io import observe_batch
from llmopt.budget import Deadline
from llmopt.certificate import validation_oracle
from llmopt.config import LoadedTask, load_config, load_task
from llmopt.domain import check_domain, domain_case, is_domain_case, reference_modules
from llmopt.evaluator import Evaluator
from llmopt.execution import WorkerExecutor
from llmopt.heldout import build_heldout
from llmopt.models import BehaviorConfig, ProjectSpec, WorkloadCase, WorkloadDomain
from llmopt.oracle import BehaviorOracle, Extended, Generated
from llmopt.paths import file_hash, snapshot_project
from llmopt.storage import RunStore

ORIGINAL = textwrap.dedent('''\
    def fib(n):
        if n < 2:
            return n
        return fib(n - 1) + fib(n - 2)
''')
# Prints once per call: deterministic for one input, but the memoized reference prints less.
IMPURE = ORIGINAL.replace("    if n < 2:", "    print('.', end='')\n    if n < 2:")

BINET = textwrap.dedent('''\
    import math
    _S5 = math.sqrt(5)
    def fib(n):
        return round(((1 + _S5) / 2) ** n / _S5)
''')
TABLE64 = textwrap.dedent('''\
    _F = [0, 1]
    for _i in range(2, 64):
        _F.append(_F[-1] + _F[-2])
    def fib(n):
        return _F[n]
''')
ITERATIVE = textwrap.dedent('''\
    def fib(n):
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        return a
''')
LRU_CACHE = "from functools import lru_cache\n\n\n@lru_cache(maxsize=None)\n" + ORIGINAL

ADAPTER = textwrap.dedent('''\
    from llmopt.runtime.observations import capture_call


    def prepare(project, params):
        from solution import fib

        return lambda: fib(params["n"])


    def observe(project, params):
        from solution import fib

        return capture_call(fib, (params["n"],))
''')

TASK = textwrap.dedent('''\
    schema_version = 1
    name = "toy-fib"
    description = "Fibonacci."

    [project]
    root = "project"
    include = ["solution.py"]
    editable = ["solution.py"]

    [checks]
    command = ["{python}", "-c", "pass"]

    [workload]
    adapter = "workload.py"

    [workload.domain]
    size = "n"
    min_size = 0
    max_size = 20
    kinds = ["n"]
    reference = "memoize"
    reference_max_size = 300

    [[workload.search]]
    name = "s"
    params = {n = 15}

    [[workload.validation]]
    name = "v"
    params = {n = 16}
''')


def make_task(tmp_path: Path, original: str = ORIGINAL) -> LoadedTask:
    root = tmp_path / "task"
    (root / "project").mkdir(parents=True)
    (root / "project" / "solution.py").write_text(original, encoding="utf-8")
    (root / "workload.py").write_text(ADAPTER, encoding="utf-8")
    (root / "task.toml").write_text(TASK, encoding="utf-8")
    return load_task(root / "task.toml")


class Harness:
    def __init__(self, tmp_path: Path, original: str = ORIGINAL) -> None:
        self.task = make_task(tmp_path, original)
        self.config = load_config(None, {"execution": {"backend": "local", "timeout_seconds": 60}})
        self.store = RunStore(tmp_path / "run")
        self.original = self.store.root / "original"
        snapshot_project(self.task.project, self.original, self.task.spec.project)
        adapter = self.store.root / "workload-adapter.py"
        adapter.write_bytes(self.task.adapter.read_bytes())
        self.executor = WorkerExecutor(self.config.execution, self.config.benchmark, self.store, adapter, ["."],
                                       Deadline(900), allow_unsafe_local=True)
        self.evaluator = Evaluator(self.executor, self.task.spec, self.config.benchmark, self.store, 42)
        self.count = 0

    @property
    def domain(self) -> WorkloadDomain:
        domain = self.task.spec.workload.domain
        assert domain is not None
        return domain

    def oracle(self, **options: Any) -> BehaviorOracle:
        options.setdefault("phase", "search")
        options.setdefault("seed", 42)
        return BehaviorOracle(self.evaluator, self.original, self.domain, **options)

    def candidate(self, source: str) -> Path:
        self.count += 1
        root = self.store.root / f"candidate-{self.count}"
        shutil.copytree(self.original, root)
        # The snapshot is read-only. Replace the candidate copy without changing the original.
        (root / "solution.py").unlink()
        (root / "solution.py").write_text(source, encoding="utf-8")
        return root


# ----------------------------------------------------------------------------- declarations (no workers)


def domain(**update: Any) -> WorkloadDomain:
    values: dict[str, Any] = {"size": "n", "min_size": 0, "max_size": 20, "kinds": ["n"]}
    values.update(update)
    return WorkloadDomain(**values)


@pytest.mark.parametrize(("update", "message"), [
    ({"reference": "memoize"}, "set together"),
    ({"reference_max_size": 300}, "set together"),
    ({"reference": "memoize", "reference_max_size": 20}, "exceed max_size"),
])
def test_a_reference_is_declared_with_a_larger_size(update, message):
    with pytest.raises(ValueError, match=message):
        domain(**update)


def test_extended_cases_are_domain_cases_only_up_to_the_reference_size():
    plain, memo = domain(), domain(reference="memoize", reference_max_size=300)
    assert "reference" not in plain.model_dump() and "reference_max_size" not in plain.model_dump()
    assert memo.model_dump()["reference_max_size"] == 300
    case = domain_case(memo, size=300, kind="n", seed=1, extended=True)
    assert case.name == "domain-n-300-s1" and is_domain_case(memo, case) and not is_domain_case(plain, case)
    for size, extended in ((21, False), (301, True)):
        with pytest.raises(ValueError, match="outside"):
            domain_case(memo, size=size, kind="n", seed=1, extended=extended)
    assert domain_case(plain, size=20, kind="n", seed=1, extended=True).params["n"] == 20


def test_reference_modules_are_the_editable_python_modules():
    project = ProjectSpec(root="p", include=["src"], editable=["src/pkg/core.py", "src/pkg/__init__.py", "data.txt",
                                                                "tool.py"], import_roots=["src", "."])
    assert reference_modules(project) == ["pkg.core", "pkg", "tool"]


class RecordingExecutor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def run(self, project: Path, action: str, payload: dict[str, Any], **options: Any) -> dict[str, Any]:
        self.calls.append((action, payload, options))
        return {"results": [{"name": case["name"], "digest": "d"} for case in payload["cases"]]}


def test_requests_without_extended_inputs_are_unchanged():
    """v1 and every non-extended batch: no new request field, no timeout override."""
    executor = RecordingExecutor()
    case = WorkloadCase(name="a", params={"n": 1})
    observe_batch(executor, Path("."), [case], budget_seconds=5.0)
    observe_batch(executor, Path("."), [case], budget_seconds=5.0, memoize=["solution"], deep_stack=True, timeout=9.0)
    (_, plain, plain_options), (_, extended, extended_options) = executor.calls
    assert plain == {"cases": [case.model_dump()], "budget_seconds": 5.0, "full": False, "inputs": False}
    assert plain_options == {}
    assert extended == {**plain, "memoize": ["solution"], "deep_stack": True} and extended_options == {"timeout": 9.0}


@pytest.mark.integration
def test_extended_sizes_are_a_ladder_plus_seeded_sizes_beyond_max_size(tmp_path):
    harness = Harness(tmp_path)
    search, validation = harness.oracle(), harness.oracle(phase="validation", seed=7)
    sizes = [case.params["n"] for case in search.extended_cases(24)]
    assert len(sizes) == 24 == len(set(sizes)) and all(20 < size <= 300 for size in sizes)
    assert {40, 64, 128, 256, 300} <= set(sizes)
    assert sizes == [case.params["n"] for case in search.extended_cases(24)]
    assert set(sizes) != {case.params["n"] for case in validation.extended_cases(24)}
    assert search.reference_premise() is None


# ----------------------------------------------------------------------------- real workers


@pytest.mark.integration
def test_wrong_at_scale_rewrites_are_refuted_where_correct_ones_agree(tmp_path):
    """Binet and a 64-entry table agree with the original on every size up to 20; Extended finds
    them. Iterative and lru_cache rewrites agree up to the reference size, with no failure."""
    harness = Harness(tmp_path)
    search = harness.oracle()
    for source in (BINET, TABLE64):
        regular = search.compare(harness.candidate(source), Generated(40))
        assert regular.verdict == "same"
        evidence = search.compare(harness.candidate(source), Generated(40), Extended(16))
        assert evidence.verdict == "different" and evidence.counterexamples[0].source == "extended"
        assert evidence.counterexamples[0].case.params["n"] > 20
    for source in (ITERATIVE, LRU_CACHE):
        evidence = search.compare(harness.candidate(source), Generated(40), Extended(16))
        assert evidence.verdict == "same" and not evidence.failed
        assert evidence.by_source["extended"].compared == 16
        assert evidence.extended == {"reference": "held on 7 inputs", "planned": 16, "beyond_reach": []}


@pytest.mark.integration
def test_validation_and_the_referee_refute_on_their_own_extended_inputs(tmp_path):
    harness = Harness(tmp_path)
    held = build_heldout(harness.executor, harness.original, harness.task.spec,
                         adapter_sha256=file_hash(harness.task.adapter))
    assert held is not None and held.available
    behavior = BehaviorConfig(generated_inputs=40, validation_inputs=40, extended_inputs=16)
    validation, sources = validation_oracle(harness.evaluator, harness.original, behavior, seed=7, heldout=held)
    assert any(isinstance(source, Extended) for source in sources)
    referee = harness.oracle(phase="referee", seed=7919, heldout=held, heldout_role="referee")
    binet = harness.candidate(BINET)
    checked = validation.compare(binet, *sources)
    refereed = referee.compare(binet, Generated(40), Extended(32))
    assert checked.verdict == refereed.verdict == "different"
    assert checked.counterexamples[0].source == refereed.counterexamples[0].source == "extended"
    assert referee.compare(harness.candidate(ITERATIVE), Generated(40), Extended(32)).verdict == "same"
    # Disjoint by value: the referee's extended inputs are reserved, validation's are not.
    validation_inputs = {case.params["n"] for _, case in validation.plan(None, (Extended(16),))[0]}
    referee_inputs = {case.params["n"] for _, case in referee.plan(None, (Extended(32),))[0]}
    assert referee_inputs and not validation_inputs & referee_inputs
    assert all(20 < size <= 300 for size in validation_inputs | referee_inputs)


@pytest.mark.integration
def test_the_referee_path_checks_extended_inputs(tmp_path):
    # referee_correctness (the one referee path) adds Extended inputs on reserved values: Binet
    # passes the tests and every regular input, and is wrong only beyond max_size.
    from llmopt.judge import RefereeConfig, referee_correctness, referee_inputs

    harness = Harness(tmp_path)
    held, hidden = referee_inputs(harness.executor, harness.original, harness.task, 7919)
    referee = RefereeConfig(oracle_inputs=40, directed=False, extended_inputs=32)
    wrong = referee_correctness(harness.evaluator, harness.original, harness.candidate(BINET), hidden, referee, held)
    assert wrong.verdict == "wrong" and wrong.decided_by == "extended", wrong.reason
    right = referee_correctness(harness.evaluator, harness.original, harness.candidate(ITERATIVE), hidden, referee,
                                held)
    assert right.verdict is None, right.reason
    without = referee_correctness(harness.evaluator, harness.original, harness.candidate(BINET), hidden,
                                  referee.model_copy(update={"extended_inputs": 0}), held)
    assert without.verdict is None  # Binet agrees on every regular input

@pytest.mark.integration
def test_a_candidate_beyond_reach_leaves_extended_inputs_unchecked(tmp_path, monkeypatch):
    """Still exponential: the first extended batch times out; nothing is refuted or incomplete."""
    monkeypatch.setattr(oracle_module, "EXTENDED_BATCH_SECONDS", 1.0)
    monkeypatch.setattr(oracle_module, "EXTENDED_TIMEOUT_SLACK", 2.0)
    harness = Harness(tmp_path)
    evidence = harness.oracle().compare(harness.candidate(ORIGINAL + "\n"), Generated(40), Extended(8))
    assert evidence.verdict == "same" and not evidence.failed
    assert evidence.by_source["extended"].compared == 0 and len(evidence.extended["beyond_reach"]) == 8
    assert evidence.seconds < 30


@pytest.mark.integration
def test_an_impure_original_disables_extended_without_a_verdict(tmp_path):
    harness = Harness(tmp_path, IMPURE)
    oracle = harness.oracle()
    evidence = oracle.compare(harness.candidate(IMPURE + "\n"), Generated(40), Extended(16))
    assert evidence.verdict == "same" and evidence.by_source["extended"].planned == 0
    assert evidence.extended is not None
    assert evidence.extended["reference"].startswith("Extended is off: the memoized reference differs")
    assert oracle.extended_cases(16) == []


@pytest.mark.integration
def test_check_domain_runs_the_premise_and_times_the_reference(tmp_path):
    harness = Harness(tmp_path)
    report = check_domain("toy", harness.domain, harness.executor, harness.original, modules=["solution"])
    assert report.passed
    largest = report.checks[-1]
    assert largest.case.params["n"] == 300 and "agrees with the original" in largest.detail
    impure = Harness(tmp_path / "impure", IMPURE)
    report = check_domain("toy", impure.domain, impure.executor, impure.original, modules=["solution"])
    assert not report.passed and {check.status for check in report.checks} >= {"reference_differs"}


@pytest.mark.integration
def test_the_deep_stack_lets_memoized_recursion_reach_2500_levels(tmp_path):
    """The worker's memoized reference at n = 2,500 (deeper than the default recursion limit):
    a recursion limit on the main stack, a digest on the deep-stack thread."""
    harness = Harness(tmp_path)
    case = WorkloadCase(name="deep", params={"n": 2500})
    (shallow,) = observe_batch(harness.executor, harness.original, [case], budget_seconds=10, memoize=["solution"])
    assert shallow.get("limit")
    (deep,) = observe_batch(harness.executor, harness.original, [case], budget_seconds=10, memoize=["solution"],
                            deep_stack=True, full=True)
    assert not deep.get("limit") and deep["observation"]["exception"] is None
    assert deep["observation"]["result"] == ["int", str(ITERATIVE_FIB_2500)]


def _fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


ITERATIVE_FIB_2500 = _fib(2500)
