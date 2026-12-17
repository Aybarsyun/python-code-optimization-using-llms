"""The behavior oracle with real worker processes, on a small toy task.

Each semantic rule of ``oracle.py`` has a test here, plus directed inputs (a threshold found at
its exact boundary, a coverage-only gate located), the optimizer integration (a gated bug is
rejected before any timing and its readable counterexample reaches the repair request), the
judge's referee mode, and byte identity of v1 configs.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import textwrap
from pathlib import Path

import pytest

from llmopt.budget import Deadline
from llmopt.config import LoadedTask, load_config, load_task
from llmopt.errors import ExecutionError
from llmopt.evaluator import Evaluator
from llmopt.execution import WorkerExecutor
from llmopt.models import (
    BehaviorConfig, CheckFailure, Counterexample, Proposal, RunConfig, WorkloadCase,
)
from llmopt.optimizer import Optimizer
from llmopt.behavior_io import changed_lines
from llmopt.oracle import (
    BehaviorOracle, Cases, Declared, Directed, Generated, dense_sizes, integer_thresholds, ladder_sizes, spread,
)
from llmopt.paths import snapshot_project
from llmopt.readable import describe, literal
from llmopt.runtime.observations import capture_call, encode
from llmopt.storage import RunStore
from tests.conftest import FakeProvider

ROOT = Path(__file__).resolve().parents[1]
# Microsecond operations and the fewest pairs: the judge's timing must not load a shared host.
FAST_TIMING = {"validation_pairs": 5, "values_per_process": 1, "min_time_seconds": 0.001,
               "memory_repeats": 1, "bootstrap_samples": 100}

ORIGINAL = textwrap.dedent('''\
    def count_pos(values):
        """How many values are positive."""
        return sum(1 for value in values if value > 0)
''')

ADAPTER = textwrap.dedent('''\
    import random
    from pathlib import Path
    from typing import Any

    from llmopt.runtime.observations import capture_call


    def generate(size, kind, rng):
        if kind == "fixed":
            # Ignores the seed: the size is the whole input.
            return [list(range(-2, size - 2))]
        return [[rng.randrange(-5, 6) for _ in range(size)]]


    def _arguments(params: dict[str, Any]) -> list[Any]:
        if "kind" in params:
            return generate(params["n"], params["kind"], random.Random(params["seed"]))
        return [list(params["values"])]


    def prepare(project: Path, params: dict[str, Any]):
        from solution import count_pos

        arguments = _arguments(params)
        return lambda: count_pos(*arguments)


    def observe(project: Path, params: dict[str, Any]) -> dict[str, Any]:
        from solution import count_pos

        return capture_call(count_pos, tuple(_arguments(params)))
''')

TESTS = textwrap.dedent('''\
    import unittest

    from solution import count_pos


    class Test(unittest.TestCase):
        def test_small(self):
            self.assertEqual(count_pos([1, -2, 3]), 2)
            self.assertEqual(count_pos([]), 0)


    if __name__ == "__main__":
        unittest.main()
''')

TASK = textwrap.dedent('''\
    schema_version = 1
    name = "toy-count-pos"
    description = "Count positive values."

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
    max_size = 200
    kinds = ["random", "fixed"]

    [[workload.search]]
    name = "small"
    params = {values = [1, -2, 3, 0, 5]}

    [[workload.search]]
    name = "mixed"
    params = {values = [-1, -2, 7, 8, 9, -3]}

    [[workload.validation]]
    name = "held-out"
    params = {values = [4, 4, -4]}
''')

# Wrong only above a threshold written with a module constant and arithmetic (37).
THRESHOLD_BUG = textwrap.dedent('''\
    LIMIT = 30


    def count_pos(values):
        """How many values are positive."""
        if len(values) > LIMIT + 7:
            return -1
        return sum(1 for value in values if value > 0)
''')

# Wrong from 43 values on (3n >= 128), with no constant that names the size.
COVERAGE_GATE = textwrap.dedent('''\
    def count_pos(values):
        """How many values are positive."""
        count = 0
        for value in values:
            count += value > 0
        if (len(values) * 3).bit_length() > 7:
            count += 1
        return count
''')


def make_task(tmp_path: Path, original: str = ORIGINAL) -> LoadedTask:
    root = tmp_path / "task"
    (root / "project" / "tests").mkdir(parents=True)
    (root / "project" / "solution.py").write_text(original, encoding="utf-8")
    (root / "project" / "tests" / "test_solution.py").write_text(TESTS, encoding="utf-8")
    (root / "workload.py").write_text(ADAPTER, encoding="utf-8")
    (root / "task.toml").write_text(TASK, encoding="utf-8")
    return load_task(root / "task.toml")


class CountingExecutor:
    """A real WorkerExecutor that also records which cases each observe_batch call carried."""

    def __init__(self, inner: WorkerExecutor) -> None:
        self.inner = inner
        self.config = inner.config
        self.calls: list[tuple[str, str, list[str]]] = []

    def run(self, project, action, payload, *, timeout=None):
        names = [case["name"] for case in payload.get("cases", [])]
        self.calls.append((project.name, action, names))
        return self.inner.run(project, action, payload, timeout=timeout)


class Harness:
    def __init__(self, tmp_path: Path, original: str = ORIGINAL, *, timeout: float = 30, memory_mb: int = 1024):
        self.task = make_task(tmp_path, original)
        config = load_config(None, {"execution": {
            "backend": "local", "timeout_seconds": timeout, "memory_mb": memory_mb,
        }})
        self.store = RunStore(tmp_path / "run")
        self.original = self.store.root / "original"
        snapshot_project(self.task.project, self.original, self.task.spec.project)
        adapter = self.store.root / "workload-adapter.py"
        adapter.write_bytes(self.task.adapter.read_bytes())
        self.executor = CountingExecutor(WorkerExecutor(
            config.execution, config.benchmark, self.store, adapter, ["."], Deadline(600), allow_unsafe_local=True,
        ))
        self.evaluator = Evaluator(self.executor, self.task.spec, config.benchmark, self.store, 42)  # type: ignore[arg-type]
        self.count = 0

    def oracle(self, **options) -> BehaviorOracle:
        options.setdefault("phase", "search")
        options.setdefault("seed", 42)
        return BehaviorOracle(self.evaluator, self.original, self.task.spec.workload.domain, **options)

    def candidate(self, source: str) -> Path:
        self.count += 1
        root = self.store.root / f"candidate-{self.count}"
        shutil.copytree(self.original, root)
        # The snapshot is read-only. Replace the candidate copy without changing the original.
        (root / "solution.py").unlink()
        (root / "solution.py").write_text(source, encoding="utf-8")
        return root

    def cases(self, sizes, kind: str = "random", seed: int = 5) -> list[WorkloadCase]:
        domain = self.task.spec.workload.domain
        assert domain is not None
        from llmopt.domain import domain_case

        return [domain_case(domain, size=size, kind=kind, seed=seed) for size in sizes]


# ----------------------------------------------------------------------------- planning (no workers)


def test_size_plans():
    assert ladder_sizes(0, 200) == [0, 1, 2, 4, 8, 16, 32, 64, 128, 200]
    assert dense_sizes(0, 9, 20) == list(range(10))
    sizes = dense_sizes(0, 40000, 50)
    assert len(sizes) >= 50 and sizes[0] == 0 and sizes[-1] == 40000 and {1, 2, 3} <= set(sizes)
    assert spread([1, 2, 3, 4, 5], 3) == [1, 3, 5]
    assert spread([1, 2], 4) == [1, 1, 2, 2]


def test_thresholds_fold_module_constants_and_slices():
    source = "LIMIT = 30\nSTEP = LIMIT * 2\n\ndef f(x):\n    if len(x) > LIMIT + 7:\n        return x[:STEP - 1]\n    return x[1:]\n"
    focused, other = integer_thresholds(source, focus={5})
    assert focused == [7, 30, 37]
    assert 59 in other and 1 in other


def test_changed_lines_mark_replacements_and_deletions():
    assert changed_lines("a\nb\nc\n", "a\nB\nc\n") == [2]
    assert changed_lines("a\nb\nc\n", "a\nc\n") == [1, 2]


# ----------------------------------------------------------------------------- readable output


def test_readable_literals_and_mutation_line():
    assert literal(encode(5.0)) == "5.0"
    assert literal(encode((1, "a", None, {2}))) == "(1, 'a', None, {2})"
    assert literal(encode(list(range(100)))).endswith("... (76 more)]")
    original = capture_call(lambda values: values.sort(), ([3, 1, 2],))
    candidate = capture_call(lambda values: None, ([3, 1, 2],))
    call = {"function": "sort_in_place", "args": encode(([3, 1, 2],)), "kwargs": encode({})}
    text = describe(original, candidate, call=call)
    assert "called with sort_in_place([3, 1, 2])" in text
    assert "the original mutates argument 1 to [1, 2, 3]; the candidate leaves it unchanged" in text
    floats = describe(capture_call(lambda: 5.0), capture_call(lambda: 5))
    assert "the original returns 5.0; the candidate returns 5" in floats
    raised = describe(capture_call(lambda: 1 // 0), capture_call(lambda: 0))
    # The spelling of the exception changed in CPython 3.14.
    with pytest.raises(ZeroDivisionError) as exc:
        1 // 0
    assert f"the original raises {exc.value!r}; the candidate returns 0" in raised


def test_readable_program_observations():
    base = {"exception": None, "exit_code": 0, "stderr": "", "stdout": "1\n2\n3\n",
            "stdout_sha256": "a", "stdout_tokens_sha256": "t"}
    text = describe(base, {**base, "stdout": "1\n2\n4\n", "stdout_sha256": "b"}, case="n=3")
    assert text.splitlines()[0] == "on input n=3"
    assert "stdout first differs on line 3" in text and "'1\\n2\\n3\\n'" in text
    crashed = describe(base, {**base, "exit_code": 1, "exception": "ValueError: bad", "stdout": ""})
    assert "exits with code 1" in crashed and "ValueError: bad" in crashed


def test_capture_call_reraises_memory_error():
    def exhaust():
        raise MemoryError

    with pytest.raises(MemoryError):
        capture_call(exhaust)
    # Other exceptions stay behavior.
    assert capture_call(lambda: [][0])["exception"]["type"] == "builtins.IndexError"


# ----------------------------------------------------------------------------- semantics (real workers)


def test_rule1_original_failure_is_unusable_cached_and_never_retried(tmp_path):
    crashing = ORIGINAL.replace("    return sum", "    if len(values) == 13:\n        import os\n        os._exit(3)\n    return sum")
    harness = Harness(tmp_path, crashing)
    oracle = harness.oracle()
    cases = harness.cases(range(10, 17))
    candidate = harness.candidate(ORIGINAL)
    first = oracle.compare(candidate, Cases("listed", cases))
    assert first.verdict == "same" and first.compared == 6
    assert list(first.unusable) == [cases[3].name] and "failed on this input alone" in first.unusable[cases[3].name]
    second = oracle.compare(harness.candidate(ORIGINAL), Cases("listed", cases))
    assert second.verdict == "same" and list(second.unusable) == [cases[3].name]
    original_calls = [names for project, action, names in harness.executor.calls
                      if project == "original" and action == "observe_batch" and cases[3].name in names]
    # Once in the failed batch, once alone; never again.
    assert len(original_calls) == 2 and original_calls[1] == [cases[3].name]


def test_rule2_mismatch_that_does_not_reproduce_alone_is_not_a_difference(tmp_path):
    stateful = ORIGINAL.replace(
        "def count_pos(values):", "_CALLS = [0]\n\n\ndef count_pos(values):\n    _CALLS[0] += 1",
    ).replace("    return sum(1 for value in values if value > 0)",
              "    count = sum(1 for value in values if value > 0)\n    return count + 1 if _CALLS[0] > 3 else count")
    harness = Harness(tmp_path)
    evidence = harness.oracle().compare(harness.candidate(stateful), Cases("listed", harness.cases(range(20, 28))))
    assert evidence.verdict == "incomplete" and evidence.incomplete_kind == "unconfirmed"
    assert evidence.mismatches and not evidence.counterexamples and evidence.unconfirmed


def test_rule2_original_reobserved_for_determinism(tmp_path):
    stateful = ORIGINAL.replace(
        "def count_pos(values):", "_CALLS = [0]\n\n\ndef count_pos(values):\n    _CALLS[0] += 1",
    ).replace("    return sum(1 for value in values if value > 0)",
              "    count = sum(1 for value in values if value > 0)\n    return count + 1 if _CALLS[0] > 3 else count")
    harness = Harness(tmp_path, stateful)
    evidence = harness.oracle().compare(harness.candidate(ORIGINAL), Cases("listed", harness.cases(range(20, 28))))
    # The candidate "differs" only where the original's batch was not deterministic: those inputs
    # become unusable, and too few remain (rule 4); never a behavior difference.
    assert evidence.verdict == "incomplete" and evidence.incomplete_kind == "too_few_usable"
    assert not evidence.counterexamples
    assert any("not deterministic" in why for why in evidence.unusable.values())


@pytest.mark.parametrize("failure", [
    "import os\n        os._exit(3)",
    "while True:\n            pass",
    "return [0] * (10 ** 10)",
], ids=["crash", "timeout", "memory"])
def test_rule3_candidate_crash_timeout_or_memory_is_incomplete_never_different(tmp_path, failure):
    candidate = ORIGINAL.replace("    return sum", f"    if len(values) > 20:\n        {failure}\n    return sum")
    harness = Harness(tmp_path, timeout=4)
    evidence = harness.oracle(batch_seconds=1).compare(
        harness.candidate(candidate), Cases("listed", harness.cases([5, 10, 25, 30])),
    )
    assert evidence.verdict == "incomplete" and evidence.incomplete_kind == "failed_execution"
    assert not evidence.counterexamples
    assert harness.cases([25])[0].name in evidence.failed


RECURSE = "def _deep(n):\n    return _deep(n + 1)\n\n\n"


def test_rule3_recursion_limit_is_a_resource_limit_on_either_side(tmp_path):
    # The candidate overflows the stack above 20 values: rejected as a failure, not "different".
    deep = RECURSE + ORIGINAL.replace("    return sum", "    if len(values) > 20:\n        _deep(0)\n    return sum")
    harness = Harness(tmp_path / "candidate")
    evidence = harness.oracle().compare(harness.candidate(deep), Cases("listed", harness.cases([5, 10, 25, 30])))
    assert evidence.verdict == "incomplete" and evidence.incomplete_kind == "failed_execution"
    assert not evidence.counterexamples and "recursion limit" in evidence.failed[harness.cases([25])[0].name]
    # The original overflows on 13 values: that input is unusable, never a verdict.
    other = Harness(tmp_path / "original", RECURSE + ORIGINAL.replace(
        "    return sum", "    if len(values) == 13:\n        _deep(0)\n    return sum"))
    cases = other.cases(range(10, 17))
    evidence = other.oracle().compare(other.candidate(ORIGINAL), Cases("listed", cases))
    assert evidence.verdict == "same" and evidence.compared == 6
    assert "recursion limit" in evidence.unusable[cases[3].name]


def test_rule2_the_original_is_sampled_three_times_before_a_difference_counts(tmp_path):
    # The original's result depends on how many worker processes imported it before: the batch
    # (process 1) and the first alone observation (process 2) agree, the third does not.
    counter = tmp_path / "processes"
    flaky = ORIGINAL.replace("def count_pos(values):", (
        f"import os\n\n_PATH = {str(counter)!r}\nwith open(_PATH, 'a') as _handle:\n    _handle.write('x')\n"
        "_PROCESS = os.path.getsize(_PATH)\n\n\ndef count_pos(values):")).replace(
        "    return sum(1 for value in values if value > 0)",
        "    count = sum(1 for value in values if value > 0)\n    return count + 1 if _PROCESS <= 2 else count")
    harness = Harness(tmp_path / "h", flaky)
    cases = harness.cases([5, 10, 20, 30])
    evidence = harness.oracle().compare(harness.candidate(ORIGINAL), Cases("listed", cases))
    assert not evidence.counterexamples and evidence.verdict == "incomplete", evidence.reason
    assert "not deterministic on this input (alone vs alone" in evidence.unusable[cases[0].name]


ID_ORDERED_SET = textwrap.dedent('''\
    class _Box:
        def __init__(self, value):
            self.value = value


    def count_pos(values):
        """The positive values, in the order of a set of objects hashed by identity."""
        boxes = {_Box(value) for value in values if value > 0}
        return [box.value for box in boxes]
''')


def test_rule2_an_original_ordered_by_object_addresses_is_never_a_difference(tmp_path):
    # Fresh processes with the same allocation history agree on the set's order (batch and the
    # first alone observation can agree), so the third sample runs on a padded heap.
    harness = Harness(tmp_path, ID_ORDERED_SET)
    candidate = ID_ORDERED_SET.replace("return [box.value for box in boxes]",
                                       "return [value for value in values if value > 0]")
    evidence = harness.oracle().compare(harness.candidate(candidate), Cases("listed", harness.cases(range(3, 15))))
    assert not evidence.counterexamples and evidence.verdict == "incomplete", evidence.reason
    # Which sample exposes the nondeterminism (batch vs alone, or alone vs alone on the padded
    # heap) depends on the allocation history; either way the input is unusable, never a difference.
    assert evidence.unusable and all(
        "alone" in why for why in evidence.unusable.values()
    ), evidence.unusable


THREADS = ORIGINAL.replace("    return sum", """    if len(values) > 20:
        import threading
        stop = threading.Event()
        workers = [threading.Thread(target=stop.wait) for _ in range(400)]
        try:
            for worker in workers:
                worker.start()
        finally:
            stop.set()
    return sum""")


@pytest.mark.parametrize("failure", [
    "threads",
    "raise OSError(24, 'Too many open files')",
    "raise BlockingIOError(11, 'Resource temporarily unavailable')",
    "raise OSError(12, 'Cannot allocate memory')",
    "raise RuntimeError(\"can't start new thread\")",
])
def test_rule3_exhausted_resources_of_the_candidate_are_failures_not_differences(tmp_path, failure):
    # 400 threads under a 512 MB address-space limit: RuntimeError("can't start new thread").
    candidate = THREADS if failure == "threads" else ORIGINAL.replace(
        "    return sum", f"    if len(values) > 20:\n        {failure}\n    return sum")
    harness = Harness(tmp_path, memory_mb=512)
    evidence = harness.oracle().compare(harness.candidate(candidate), Cases("listed", harness.cases([5, 10, 25, 30])))
    assert evidence.verdict == "incomplete" and evidence.incomplete_kind == "failed_execution", evidence.reason
    assert not evidence.counterexamples
    assert "resource limit" in evidence.failed[harness.cases([25])[0].name]


def test_rule3_an_exhausted_resource_of_the_original_makes_the_input_unusable(tmp_path):
    harness = Harness(tmp_path, ORIGINAL.replace(
        "    return sum", "    if len(values) == 13:\n        raise OSError(24, 'Too many open files')\n    return sum"))
    cases = harness.cases(range(10, 17))
    evidence = harness.oracle().compare(harness.candidate(ORIGINAL), Cases("listed", cases))
    assert evidence.verdict == "same" and evidence.compared == 6
    assert "resource limit ([Errno 24])" in evidence.unusable[cases[3].name]


def test_rule4_too_few_usable_inputs_is_an_error_not_a_pass(tmp_path):
    crashing = ORIGINAL.replace("    return sum", "    if len(values) > 3:\n        import os\n        os._exit(3)\n    return sum")
    harness = Harness(tmp_path, crashing)
    oracle = harness.oracle()
    evidence = oracle.compare(harness.candidate(ORIGINAL), Cases("listed", harness.cases([1, 2, 5, 6, 7])))
    assert evidence.verdict == "incomplete" and evidence.incomplete_kind == "too_few_usable"
    assert evidence.compared == 2 and len(evidence.unusable) == 3
    with pytest.raises(ExecutionError, match="at least half"):
        oracle.prepare(Cases("listed", harness.cases([1, 2, 5, 6, 7])))


def test_rule4_inputs_a_slow_host_did_not_reach_are_not_the_originals_failure(tmp_path):
    # Each call takes 0.2 s: the budget reaches at most 9 of the 30 inputs, all of them usable.
    slow = ORIGINAL.replace("    return sum", "    import time\n    time.sleep(0.2)\n    return sum")
    harness = Harness(tmp_path, slow)
    oracle = harness.oracle(budget_seconds=1.5, batch_seconds=0.5)
    cases = harness.cases(range(1, 31))
    summary = oracle.prepare(Cases("listed", cases))
    assert 0 < summary["usable"] < 15 and not summary["unusable"]
    assert len(summary["not_reached"]) == 30 - summary["usable"] and "not reached in time" in summary["warning"]
    # The share rule still holds on the inputs the original attempted.
    crashing = ORIGINAL.replace("    return sum", "    if len(values) > 3:\n        import os\n        os._exit(3)\n    return sum")
    other = Harness(tmp_path / "crashing", crashing)
    with pytest.raises(ExecutionError, match="at least half"):
        other.oracle().prepare(Cases("listed", other.cases([1, 2, 5, 6, 7])))


WRONG_AT_40 = ORIGINAL.replace("    return sum", "    if len(values) == 40:\n        return -7\n    return sum")


class SlowCandidateExecutor(CountingExecutor):
    """The candidate's batch uses up the rest of the oracle's budget (a slow host)."""

    def __init__(self, inner: WorkerExecutor, seconds: float) -> None:
        super().__init__(inner)
        self.seconds = seconds

    def run(self, project, action, payload, *, timeout=None):
        result = super().run(project, action, payload, timeout=timeout)
        if project.name.startswith("candidate") and action == "observe_batch" and not payload.get("full"):
            import time

            time.sleep(self.seconds)
        return result


def test_rule2_a_mismatch_never_confirmed_within_the_budget_is_unconfirmed_never_same(tmp_path):
    harness = Harness(tmp_path)
    harness.executor = SlowCandidateExecutor(harness.executor.inner, 2.5)
    harness.evaluator.executor = harness.executor  # type: ignore[assignment]
    oracle = harness.oracle(budget_seconds=2)
    cases = harness.cases([5, 10, 20, 30, 40, 50])
    evidence = oracle.compare(harness.candidate(WRONG_AT_40), Cases("listed", cases))
    assert evidence.mismatches == [cases[4].name]
    assert evidence.verdict == "incomplete" and evidence.incomplete_kind == "unconfirmed", evidence.reason
    assert evidence.unconfirmed == [cases[4].name] and "within the budget or attempt cap" in evidence.reason


# The original is not deterministic on 10..15 values within one process (a call counter).
STATEFUL_SMALL = ORIGINAL.replace(
    "def count_pos(values):", "_CALLS = [0]\n\n\ndef count_pos(values):\n    _CALLS[0] += 1",
).replace("    return sum(1 for value in values if value > 0)",
          "    count = sum(1 for value in values if value > 0)\n"
          "    return count + 1 if (_CALLS[0] > 1 and 10 <= len(values) <= 15) else count")


def test_rule2_unusable_originals_do_not_starve_the_confirmation_of_a_real_difference(tmp_path):
    harness = Harness(tmp_path, STATEFUL_SMALL)
    cases = harness.cases([3, 10, 11, 12, 13, 14, 15, 20, 25, 30, 35, 40, 45, 50, 55])
    evidence = harness.oracle().compare(harness.candidate(WRONG_AT_40), Cases("listed", cases))
    # Six earlier mismatches are the original's own nondeterminism (unusable); the real one at
    # 40 values is still confirmed.
    assert sum("not deterministic" in why for why in evidence.unusable.values()) == 6
    assert evidence.verdict == "different", evidence.reason
    assert [item.case.name for item in evidence.counterexamples] == [cases[11].name]


def test_rule5_seed_ignoring_kind_is_flagged_and_gets_distinct_sizes(tmp_path):
    harness = Harness(tmp_path)
    oracle = harness.oracle(max_size=9)
    assert oracle.seed_insensitive_kinds() == ["fixed"]
    cases = oracle.generated_cases(30)
    fixed = [case.params["n"] for case in cases if case.params["kind"] == "fixed"]
    random_kind = [case for case in cases if case.params["kind"] == "random"]
    # Dense sizes: one input per size for the kind whose size is its input, the spare picks
    # move to the kind that uses the seed.
    assert sorted(fixed) == list(range(10))
    assert len(random_kind) == 20 and len(cases) == 30
    evidence = oracle.compare(harness.candidate(ORIGINAL), Generated(30))
    assert evidence.verdict == "same" and evidence.seed_insensitive_kinds == ["fixed"]


def test_rule6_one_worker_process_per_batch_with_digests(tmp_path):
    harness = Harness(tmp_path)
    oracle = harness.oracle(batch_size=64)
    evidence = oracle.compare(harness.candidate(ORIGINAL), Generated(40))
    assert evidence.verdict == "same" and evidence.compared == 40
    batches = [(project, names) for project, action, names in harness.executor.calls if action == "observe_batch"]
    # One batch per side for the 40 inputs (plus the seed-ignoring check on the original).
    assert sum(project.startswith("candidate") for project, _ in batches) == 1
    response = harness.executor.inner.run(harness.original, "observe_batch", {
        "cases": [case.model_dump() for case in harness.cases([3])], "budget_seconds": 5,
    })
    assert set(response["results"][0]) == {"name", "digest", "seconds"}


def test_declared_and_generated_sources_and_readable_counterexample(tmp_path):
    harness = Harness(tmp_path)
    wrong = ORIGINAL.replace("value > 0", "value >= 0")
    oracle = harness.oracle()
    candidate = harness.candidate(wrong)
    generated = oracle.compare(candidate, Generated(20))
    assert generated.verdict == "different" and generated.by_source["generated"].different >= 1
    evidence = oracle.compare(candidate, Declared())
    assert evidence.verdict == "different" and evidence.by_source["declared"].different >= 1
    first = evidence.counterexamples[0]
    assert first.readable.startswith("called with count_pos([1, -2, 3, 0, 5])")
    assert "the original returns 3; the candidate returns 4" in first.readable
    assert first.detail.readable == first.readable


# ----------------------------------------------------------------------------- directed inputs


def test_directed_threshold_found_at_its_exact_boundary(tmp_path):
    harness = Harness(tmp_path)
    evidence = harness.oracle().compare(harness.candidate(THRESHOLD_BUG), Directed(30))
    assert evidence.verdict == "different"
    assert 37 in evidence.thresholds
    sizes = sorted(example.case.params["n"] for example in evidence.counterexamples)
    assert sizes[0] == 38
    mismatched = {name for name in evidence.mismatches}
    assert not any(case.name in mismatched for case in harness.cases([36, 37], seed=oracle_seed(harness)))


def oracle_seed(harness: Harness) -> int:
    return (harness.oracle().case_seed + 7919) % 2**31


@pytest.mark.parametrize("monitoring", [True, False], ids=["sys.monitoring", "settrace"])
def test_coverage_only_gate_is_located(tmp_path, monitoring):
    harness = Harness(tmp_path)
    evidence = harness.oracle(use_monitoring=monitoring).compare(harness.candidate(COVERAGE_GATE), Directed(60))
    assert evidence.verdict == "different"
    assert (42, 43) in evidence.boundaries
    assert min(example.case.params["n"] for example in evidence.counterexamples) == 43
    assert evidence.changed_lines["solution.py"] and evidence.executed_lines["solution.py"]


def test_generated_inputs_alone_miss_the_gate_below_the_size_cap(tmp_path):
    harness = Harness(tmp_path)
    evidence = harness.oracle(max_size=40).compare(harness.candidate(COVERAGE_GATE), Generated(40))
    assert evidence.verdict == "same"


# ----------------------------------------------------------------------------- integration


def proposal_for(task: LoadedTask, source: str) -> Proposal:
    digest = hashlib.sha256((task.project / "solution.py").read_bytes()).hexdigest()
    return Proposal.model_validate({"rationale": "Faster.", "edits": [
        {"path": "solution.py", "original_sha256": digest, "content": source},
    ]})


def test_pipeline_rejects_a_gated_bug_before_timing_and_shows_the_counterexample(tmp_path):
    task = make_task(tmp_path)
    config = RunConfig.model_validate({
        "execution": {"backend": "local"},
        "search": {"max_candidates": 2, "max_run_seconds": 300, "profile": False},
        "behavior": {"generated_inputs": 16, "max_size": 40, "directed": True, "directed_seconds": 30},
    })
    provider = FakeProvider([proposal_for(task, COVERAGE_GATE)])
    result = Optimizer(task, config, tmp_path / "out", allow_unsafe_local=True, provider=provider).run()
    assert result.status == "unchanged"
    first = result.candidates[0]
    assert first.status == "failed_checks" and first.failure is not None and first.failure.kind == "behavior"
    readable = first.failure.counterexamples[0].readable
    assert readable.startswith("called with count_pos(") and "the original returns" in readable
    jobs = [path.name for path in (tmp_path / "out" / "jobs").iterdir()]
    assert not any(name.endswith("-bench") or name.endswith("-memory") for name in jobs)
    assert (tmp_path / "out" / "behavior-inputs.json").is_file()
    assert (tmp_path / "out" / "candidates" / "001" / "behavior.json").is_file()
    # The repair request carries the readable counterexample.
    assert json.dumps(readable)[1:-1] in json.dumps(provider.calls[1][1])


# A fixed-width rewrite: right for every value a 64-bit integer holds.
FIXED_WIDTH = textwrap.dedent('''\
    from array import array


    def count_pos(values):
        """How many values are positive."""
        return sum(1 for value in array("q", values) if value > 0)
''')


def make_wide_task(tmp_path: Path) -> LoadedTask:
    """The toy task plus an oracle-only "wide" kind (integers near 2**70)."""
    task = make_task(tmp_path)
    root = task.manifest.parent
    (root / "task.toml").write_text(TASK.replace(
        'kinds = ["random", "fixed"]', 'kinds = ["random", "fixed"]\noracle_kinds = ["wide"]'), encoding="utf-8")
    (root / "workload.py").write_text(ADAPTER.replace(
        '    if kind == "fixed":',
        '    if kind == "wide":\n        return [[rng.randrange(-2**70, 2**70) for _ in range(size)]]\n    if kind == "fixed":',
    ), encoding="utf-8")
    return load_task(root / "task.toml")


def test_oracle_kinds_are_drawn_only_when_the_oracle_asks_for_them(tmp_path):
    harness = Harness(tmp_path)
    harness.task = make_wide_task(tmp_path / "wide")
    domain = harness.task.spec.workload.domain
    assert domain is not None and domain.oracle_kinds == ["wide"]
    plain = BehaviorOracle(harness.evaluator, harness.original, domain, phase="search", seed=42)
    wide = BehaviorOracle(harness.evaluator, harness.original, domain, phase="search", seed=42, oracle_kinds=True)
    assert plain.kinds == ["random", "fixed"] and wide.kinds == ["random", "fixed", "wide"]
    assert {case.params["kind"] for case in plain.generated_cases(12)} == {"random", "fixed"}
    assert {case.params["kind"] for case in wide.generated_cases(12)} == {"random", "fixed", "wide"}


def test_pipeline_refutes_a_fixed_width_rewrite_on_oracle_kinds(tmp_path):
    task = make_wide_task(tmp_path)
    config = RunConfig.model_validate({
        "execution": {"backend": "local"},
        "search": {"max_candidates": 1, "max_run_seconds": 300, "profile": False},
        "behavior": {"generated_inputs": 12, "max_size": 20},
    })
    provider = FakeProvider([proposal_for(task, FIXED_WIDTH)])
    result = Optimizer(task, config, tmp_path / "out", allow_unsafe_local=True, provider=provider).run()
    first = result.candidates[0]
    assert first.status == "failed_checks" and first.failure is not None and first.failure.kind == "behavior"
    assert "OverflowError" in first.failure.counterexamples[0].readable


def test_referee_draws_oracle_kinds_from_referee_version_3(monkeypatch):
    import llmopt.judge as judge

    assert judge.REFEREE_ORACLE_KINDS is (judge.REFEREE_VERSION >= 3)
    seen = []

    class Recorder:
        def __init__(self, *args, **options):
            seen.append(options["oracle_kinds"])
            raise RuntimeError("recorded")

    from types import SimpleNamespace

    class FakeEvaluator:
        task = SimpleNamespace(workload=SimpleNamespace(domain=None))

    monkeypatch.setattr(judge, "BehaviorOracle", Recorder)
    monkeypatch.setattr(judge, "project_tests_part", lambda *args: {"status": "passed", "reason": ""})
    for flag in (False, True):
        monkeypatch.setattr(judge, "REFEREE_ORACLE_KINDS", flag)
        with pytest.raises(RuntimeError, match="recorded"):
            judge.referee_correctness(FakeEvaluator(), Path("o"), Path("c"), [], judge.RefereeConfig())  # type: ignore[arg-type]
    assert seen == [False, True]


def test_pipeline_validation_uses_a_fresh_seed(tmp_path):
    from llmopt.evaluator import stable_seed

    harness = Harness(tmp_path)
    search = harness.oracle(phase="search", seed=42)
    validation = harness.oracle(phase="validation", seed=stable_seed(42, "behavior-validation"))
    assert {case.name for case in search.generated_cases(10)}.isdisjoint(
        {case.name for case in validation.generated_cases(10)})


# ----------------------------------------------------------------------------- byte identity


@pytest.mark.parametrize("path", [path for path in sorted((ROOT / "configs").glob("*.toml")) if "-v2" not in path.name],
                         ids=lambda path: path.name)
def test_v1_configs_serialize_byte_identically(path):
    config = load_config(path)
    dumped = json.dumps(config.model_dump(), indent=2)
    v1 = json.dumps({name: getattr(config, name).model_dump()
                     for name in ("execution", "benchmark", "search", "provider")}, indent=2)
    assert dumped == v1
    assert config.behavior == BehaviorConfig() and not config.behavior.enabled


def test_v2_fields_serialize_only_when_set():
    assert "behavior" not in RunConfig.model_validate({"behavior": {}}).model_dump()
    configured = RunConfig.model_validate({"behavior": {"generated_inputs": 200, "directed": True}})
    assert configured.model_dump()["behavior"]["generated_inputs"] == 200
    assert RunConfig.model_validate(configured.model_dump()) == configured
    example = Counterexample(case_name="a", params_json="{}", observation_path="", expected_json="", actual_json="")
    assert "readable" not in example.model_dump()
    assert "readable" not in CheckFailure(kind="behavior", counterexamples=[example]).model_dump()["counterexamples"][0]


# ----------------------------------------------------------------------------- mutation score


def test_mutants_are_first_order_compiling_and_deduplicated():
    from llmopt.mutation import mutants

    source = "def f(xs, k):\n    if not xs:\n        return True\n    return xs[k - 1:] if len(xs) >= 2 else xs[0] + 1\n"
    found = mutants(source)
    ids = [mutant.id for mutant in found]
    assert len(ids) == len(set(ids)) and len({mutant.source for mutant in found}) == len(found)
    for mutant in found:
        compile(mutant.source, "<m>", "exec")
        assert mutant.source != source
    operators = {mutant.operator for mutant in found}
    assert {"compare", "arith", "boolean", "constant", "slice", "not"} <= operators
    assert {"L2C7:not-><removed>", "L4C33:>=->>", "L4C14:k - 1->(k - 1 + 1)", "L4C46:0->(-1)"} <= set(ids)
    sample = mutants(source, seed=3, limit=4)
    assert sample == mutants(source, seed=3, limit=4) and len(sample) == 4 and set(sample) <= set(found)


def test_slice_mutants_on_a_line_with_non_ascii_text():
    from llmopt.mutation import mutants

    # AST column offsets count UTF-8 bytes; "é" is two bytes, one character.
    source = 'def f(x, n):\n    return "h\u00e9llo" + x[:n - 1]\n'
    found = [mutant for mutant in mutants(source) if mutant.operator == "slice"]
    assert [(mutant.original, mutant.replacement) for mutant in found] == [
        ("n - 1", "(n - 1 + 1)"), ("n - 1", "(n - 1 - 1)")]
    assert found[0].source == 'def f(x, n):\n    return "h\u00e9llo" + x[:(n - 1 + 1)]\n'
    assert found[0].column == source.splitlines()[1].index("n - 1")


def test_mutation_score_status_and_summary():
    import importlib.util
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("mutation_score_tool", ROOT / "tools" / "mutation_score.py")
        assert spec and spec.loader
        tool = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = tool  # its dataclasses resolve annotations through sys.modules
        spec.loader.exec_module(tool)
    finally:
        sys.path.remove(str(ROOT / "tools"))
        sys.modules.pop("mutation_score_tool", None)
    assert tool.status_of("tests", "", None) == "killed"
    # The classifier kills a survivor: missed, whatever the audit says.
    assert tool.status_of("", "different", {"equivalent": True}) == "missed"
    assert tool.status_of("", "same", None) == "unaudited"
    assert tool.status_of("", "same", {"equivalent": True}) == "equivalent"
    assert tool.status_of("", "same", {"equivalent": False}) == "missed"
    rows = [
        {"task": "t", "status": "killed", "killed_by": "tests", "kill_kind": "tests"},
        {"task": "t", "status": "killed", "killed_by": "generated", "kill_kind": "different"},
        {"task": "t", "status": "killed", "killed_by": "directed", "kill_kind": "failed_execution"},
        {"task": "t", "status": "equivalent", "killed_by": "", "kill_kind": ""},
        {"task": "u", "status": "unaudited", "killed_by": "", "kill_kind": ""},
    ]
    summary = tool.summarize(rows)
    # Unaudited survivors count as non-equivalent (conservative).
    assert summary["non_equivalent"] == 4 and summary["unaudited_survivors"] == 1
    assert [summary["cumulative"][layer]["killed"] for layer in tool.LAYERS] == [1, 1, 2, 3]
    assert summary["cumulative"]["directed"]["rate"] == 0.75
    assert summary["cumulative"]["directed"]["by_failed_execution"] == 1
