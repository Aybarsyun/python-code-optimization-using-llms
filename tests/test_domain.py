import json
import shutil
from pathlib import Path

import pytest

from llmopt.cli import main
from llmopt.config import load_task
from llmopt.domain import check_domain, domain_case
from llmopt.errors import ExecutionError
from llmopt.models import WorkloadDomain, WorkloadSpec

ROOT = Path(__file__).resolve().parents[1]


def domain(**update):
    values = {"size": "n", "min_size": 0, "max_size": 100, "kinds": ["random", "sorted"]}
    values.update(update)
    return WorkloadDomain(**values)


@pytest.mark.parametrize(("update", "message"), [
    ({"min_size": 100, "max_size": 50}, "exceed min_size"),
    ({"kinds": ["random", "random"]}, "unique"),
    ({"oracle_kinds": ["random"]}, "unique"),
    ({"oracle_kinds": ["Wide"]}, "lowercase"),
    ({"kinds": ["Random"]}, "lowercase"),
    ({"fixed": {"seed": 3}}, "cannot set"),
    ({"fixed": {"n": 3}}, "cannot set"),
])
def test_domain_rejects_incoherent_declarations(update, message):
    with pytest.raises(ValueError, match=message):
        domain(**update)


def test_scale_dimension_must_match_the_domain_size():
    cases = [{"name": "a", "params": {"n": 1}}, {"name": "b", "params": {"n": 2}}]
    with pytest.raises(ValueError, match="same parameter"):
        WorkloadSpec(
            adapter="w.py", search=cases[:1], validation=cases[1:], scale_dimension="size",
            domain=domain(),
        )


def test_domain_case_builds_a_named_workload_case():
    case = domain_case(domain(fixed={"ratio": 0.5}), size=40, kind="sorted", seed=7)
    assert case.name == "domain-sorted-40-s7"
    assert case.params == {"ratio": 0.5, "n": 40, "kind": "sorted", "seed": 7}
    with pytest.raises(ValueError, match="outside"):
        domain_case(domain(), size=101, kind="random", seed=0)
    with pytest.raises(ValueError, match="Unknown domain kind"):
        domain_case(domain(), size=1, kind="empty", seed=0)


def test_oracle_kinds_build_cases_and_serialize_only_when_set():
    wide = domain(oracle_kinds=["wide"])
    assert domain_case(wide, size=3, kind="wide", seed=1).name == "domain-wide-3-s1"
    assert wide.model_dump()["oracle_kinds"] == ["wide"]
    assert "oracle_kinds" not in domain().model_dump()


class DomainExecutor:
    """Answers observe/bench from callables, so each failure mode can be staged."""

    def __init__(self, observe=None, seconds=0.1):
        self.observe = observe or (lambda case, call: {"result": case["name"], "exception": None})
        self.seconds = seconds
        self.calls = 0

    def run(self, project, action, payload, *, timeout=None):
        self.calls += 1
        if action == "observe":
            return {"observation": self.observe(payload["case"], self.calls)}
        if action == "bench":
            if isinstance(self.seconds, Exception):
                raise self.seconds
            return {"seconds": self.seconds}
        raise AssertionError(action)


def test_check_covers_every_kind_at_both_ends_and_times_the_largest(tmp_path):
    report = check_domain("t", domain(), DomainExecutor(), tmp_path)
    assert report.passed
    names = {item.case.name for item in report.checks}
    for kind in ("random", "sorted"):
        for size in (0, 100):
            assert f"domain-{kind}-{size}-s0" in names and f"domain-{kind}-{size}-s1" in names
    assert report.typical_seconds_at_max == 0.1


def test_check_builds_and_times_oracle_kinds_too(tmp_path):
    report = check_domain("t", domain(oracle_kinds=["wide"]), DomainExecutor(), tmp_path)
    names = [item.case.name for item in report.checks]
    assert {"domain-wide-0-s0", "domain-wide-100-s1"} <= set(names)
    timed = [item.case.name for item in report.checks if item.original_seconds is not None]
    assert timed == ["domain-random-100-s0", "domain-wide-100-s0"]
    assert report.passed and report.typical_seconds_at_max == 0.1


def test_check_flags_nondeterministic_inputs(tmp_path):
    executor = DomainExecutor(observe=lambda case, call: {"result": call, "exception": None})
    report = check_domain("t", domain(), executor, tmp_path)
    assert not report.passed
    assert {item.status for item in report.checks if item.status != "ok"} == {"nondeterministic"}


def test_check_flags_a_slow_original_and_timing_errors(tmp_path):
    slow = check_domain("t", domain(max_original_seconds=1.0), DomainExecutor(seconds=2.5), tmp_path)
    assert not slow.passed and slow.checks[-1].status == "too_slow"
    broken = check_domain("t", domain(), DomainExecutor(seconds=ExecutionError("boom")), tmp_path)
    assert not broken.passed and broken.checks[-1].status == "error"


def test_check_reports_but_does_not_fail_on_exceptions(tmp_path):
    def observe(case, call):
        error = {"type": "builtins.ValueError", "message": "empty"} if case["params"]["n"] == 0 else None
        return {"result": None, "exception": error}

    report = check_domain("t", domain(), DomainExecutor(observe=observe), tmp_path)
    assert report.passed
    assert {item.raises for item in report.checks if item.case.params.get("n") == 0} == {"builtins.ValueError"}


def test_example_domain_is_declared():
    spec = load_task(ROOT / "examples/ordered_dedup/task.toml").spec
    assert spec.workload.domain is not None
    assert spec.workload.domain.size == spec.workload.scale_dimension == "size"


def test_check_domain_cli_runs_real_workers_on_a_small_domain(tmp_path, capsys):
    task_dir = tmp_path / "ordered_dedup"
    shutil.copytree(ROOT / "examples/ordered_dedup", task_dir)
    manifest = task_dir / "task.toml"
    manifest.write_text(manifest.read_text().replace("max_size = 20000", "max_size = 300"))
    code = main([
        "check-domain", str(manifest), "--backend", "local", "--allow-unsafe-local",
        "--output", str(tmp_path / "out"),
    ])
    assert code == 0, capsys.readouterr().out
    report = json.loads((tmp_path / "out/domain-check.json").read_text())
    kinds = load_task(manifest).spec.workload.domain.kinds
    # Every kind at both ends of the size range with two seeds, plus one timing check.
    assert report["passed"] and len(report["checks"]) == len(kinds) * 2 * 2 + 1


def test_check_domain_cli_requires_a_domain(tmp_path, capsys):
    task_dir = tmp_path / "log_pipeline"
    shutil.copytree(ROOT / "examples/log_pipeline", task_dir)
    manifest = task_dir / "task.toml"
    text = manifest.read_text()
    start = text.index("[workload.domain]")
    manifest.write_text(text[:start] + text[text.index("[[workload.search]]"):])
    code = main(["check-domain", str(manifest), "--backend", "local", "--allow-unsafe-local"])
    assert code == 2
    assert "declares no [workload.domain]" in capsys.readouterr().err


def test_compact_observations_keep_equality_exact():
    from llmopt.runtime.observations import capture_call

    big = list(range(5000))
    same = capture_call(lambda values: values[:], (big,), compact_over=1000)
    again = capture_call(lambda values: values[:], (list(range(5000)),), compact_over=1000)
    changed = capture_call(lambda values: values[:-1] + [0], (big,), compact_over=1000)
    assert same["result"][0] == "digest" and same["args_after"][0] == "digest"
    assert same == again
    assert same["result"] != changed["result"]
    small = capture_call(lambda values: values, ([1, 2],), compact_over=1000)
    assert small["result"] == ["list", [["int", "1"], ["int", "2"]]]
    assert capture_call(lambda values: values, (big,))["result"][0] == "list"


def test_both_examples_declare_domains():
    for example in ("ordered_dedup", "log_pipeline"):
        assert load_task(ROOT / f"examples/{example}/task.toml").spec.workload.domain is not None


def test_integers_beyond_the_decimal_limit_are_observed_exactly():
    from llmopt.runtime.observations import capture_call

    huge = 7 ** 20000  # about 16,900 decimal digits
    first = capture_call(lambda: huge)["result"]
    assert first[0] == "int-hex" and int(first[1], 16) == huge
    assert capture_call(lambda: huge + 1)["result"] != first
    assert capture_call(lambda: 12)["result"] == ["int", "12"]
