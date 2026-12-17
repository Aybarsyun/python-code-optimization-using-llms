"""Acceptance certificate verdicts, worker failures, and isolation of validation evidence."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import FakeExecutor, FakeProvider
from llmopt.certificate import (
    Certificate, build_certificate, decide, failure_signature, project_tests_part, summary_line,
)
from llmopt.models import (
    CertificateConfig, Counterexample, Proposal, RunConfig, RunResult, WorkloadCase,
)
from llmopt.oracle import BehaviorEvidence, OracleCounterexample
from llmopt.optimizer import Optimizer

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- verdict rules


GOOD = {"tests": "passed", "oracle": "passed", "integrity": "passed"}


@pytest.mark.parametrize(("parts", "expected"), [
    (GOOD, ("passed", [])),
    ({**GOOD, "tests": "off", "oracle": "off"}, ("passed", [])),
    # incomplete beats passed; refuted beats everything.
    ({**GOOD, "integrity": "incomplete"}, ("incomplete", [])),
    ({**GOOD, "oracle": "refuted", "integrity": "incomplete"}, ("refuted", ["oracle"])),
    ({**GOOD, "oracle": "refuted", "integrity": "refuted"}, ("refuted", ["oracle", "integrity"])),
    ({**GOOD, "tests": "refuted"}, ("refuted", ["tests"])),
])
def test_verdict_rules(parts, expected):
    assert decide(parts) == expected


def test_summary_line_reads_like_the_design():
    line = summary_line(
        GOOD, {"compared": 2100}, {"binding": "on", "timed_calls": 24, "detection": {"0.25": 0.99899},
                                   "divergences": []}, [0, 1, 2],
    )
    assert line == "oracle same on 2100 inputs; timed=checked on 24 calls (detect p=.25 at 99.9%); hash seeds 0,1,2"
    unbound = summary_line({**GOOD, "oracle": "off"}, None, {"binding": "n/a"}, [])
    assert unbound == "oracle off; timed code not bound; no extra hash seeds"
    refuted = summary_line({**GOOD, "oracle": "refuted"}, {"counterexamples": [{"case": "g-37"}]}, {}, [])
    assert refuted.startswith("oracle refuted on g-37;")


def evidence(verdict: str, **fields) -> BehaviorEvidence:
    return BehaviorEvidence(phase="validation", seed=5, verdict=verdict, reason=fields.pop("reason", "r"),
                            planned=10, compared=fields.pop("compared", 10), **fields)


class _Store:
    def __init__(self):
        self.written = {}

    def write(self, name, value):
        self.written[name] = value


class _Task:
    class project:  # noqa: N801 - mimics TaskSpec.project
        editable = ["solution.py"]


class _Bare:
    """What build_certificate needs from an Evaluator when no part runs a worker."""

    def __init__(self):
        self.store, self.task, self.executor = _Store(), _Task(), None


@pytest.mark.parametrize(("found", "status"), [
    (evidence("same"), "passed"),
    (evidence("incomplete", incomplete_kind="failed_execution", reason="the candidate crashed"), "incomplete"),
    (None, "off"),
])
def test_the_oracle_part_records_the_validation_evidence_without_running_anything(tmp_path, found, status):
    certificate = build_certificate(
        _Bare(), tmp_path, tmp_path, CertificateConfig(mode="report", integrity=False),  # type: ignore[arg-type]
        oracle_evidence=found, integrity_cases=[], tests_passed=True, artifact="c.json",
    )
    assert certificate.parts == {"tests": "passed", "oracle": status, "integrity": "off"}
    assert certificate.verdict == ("incomplete" if status == "incomplete" else "passed")
    assert certificate.seeds["oracle"] == (5 if found else None)
    if found is not None:
        assert certificate.oracle["compared"] == 10 and certificate.oracle["verdict"] == found.verdict


def test_a_confirmed_oracle_difference_refutes_with_its_readable_counterexample(tmp_path):
    case = WorkloadCase(name="g-37", params={"n": 37})
    different = evidence("different", counterexamples=[OracleCounterexample(
        case=case, source="generated", readable="called with f(37): the original gives 3; the candidate gives 0",
        detail=Counterexample(case_name="g-37", params_json="{}", observation_path="result", expected_json="3",
                              actual_json="0"))])
    certificate = build_certificate(
        _Bare(), tmp_path, tmp_path, CertificateConfig(mode="gate", integrity=False),  # type: ignore[arg-type]
        oracle_evidence=different, integrity_cases=[], tests_passed=True,
    )
    assert certificate.verdict == "refuted" and certificate.refuted_by == ["oracle"]
    assert certificate.reasons == ["oracle: called with f(37): the original gives 3; the candidate gives 0"]
    assert certificate.summary.startswith("oracle refuted on g-37;")


# ----------------------------------------------------------------------------- tests part


class ScriptedChecks:
    """Answers "checks" with scripted responses per project (candidate / original)."""

    def __init__(self, candidate: list[dict], original: dict | None = None):
        self.candidate, self.original = list(candidate), original or {"passed": True, "returncode": 0}

    def run(self, project, action, payload, *, timeout=None):
        assert action == "checks"
        return dict(self.original) if project.name == "original" else self.candidate.pop(0)


class _Evaluator:
    def __init__(self, executor, task):
        self.executor, self.task = executor, task


FAIL = {"passed": False, "returncode": 1, "stdout": "", "stderr": "FAIL: test_small (test_solution.Test)\n"}


@pytest.mark.parametrize(("candidate", "original", "status", "why"), [
    ([{"passed": True, "returncode": 0}], None, "passed", "pass"),
    ([FAIL, FAIL], None, "refuted", "fails the same way"),
    ([FAIL, {"passed": True, "returncode": 0}], None, "incomplete", "passed on a rerun"),
    ([FAIL, {**FAIL, "stderr": "FAIL: test_other (test_solution.Test)\n"}], None, "incomplete", "differently"),
    ([{**FAIL, "returncode": -9}, {**FAIL, "returncode": -9}], None, "incomplete", "signal 9"),
    ([{**FAIL, "stderr": "MemoryError\n"}, {**FAIL, "stderr": "MemoryError\n"}], None, "incomplete", "MemoryError"),
    ([FAIL, FAIL], {"passed": False, "returncode": 1}, "incomplete", "original fails"),
])
def test_failing_tests_refute_only_when_a_rerun_fails_the_same_way(task, candidate, original, status, why):
    executor = ScriptedChecks(candidate, original)
    result = project_tests_part(_Evaluator(executor, task.spec), Path("/x/original"), Path("/x/candidate"))  # type: ignore[arg-type]
    assert result["status"] == status, result
    assert why in result["reason"] or why == "pass"


def test_failure_signature_reads_unittest_and_pytest_lines():
    code, names = failure_signature({"returncode": 1, "stdout": "FAILED tests/test_a.py::test_x - assert 1\n",
                                     "stderr": "ERROR: test_y (m.T)\nFAIL: test_z (m.T)\n"})
    assert code == 1 and names == ("test_y (m.T)", "test_z (m.T)", "tests/test_a.py::test_x")


@pytest.mark.parametrize(("failure", "status", "why"), [
    # A wrong result: unittest prints "FAIL: test_small (...)" on stderr, twice the same way.
    ("    return 1 + sum", "refuted", "fails the same way"),
    # A real memory limit: the test process raises MemoryError under the worker's limit.
    ("    [0] * (10 ** 10)\n    return sum", "incomplete", "MemoryError"),
    # No thread can start under a 512 MB address-space limit: RuntimeError, a resource limit.
    ("    import threading\n    stop = threading.Event()\n"
     "    workers = [threading.Thread(target=stop.wait) for _ in range(400)]\n"
     "    try:\n        for worker in workers:\n            worker.start()\n"
     "    finally:\n        stop.set()\n    return sum", "incomplete", "can't start new thread"),
    # The test process killed by a signal.
    ("    import os, signal\n    os.kill(os.getpid(), signal.SIGKILL)\n    return sum", "incomplete", "signal 9"),
], ids=["wrong", "memory", "threads", "signal"])
def test_tests_part_reads_real_worker_responses(tmp_path, failure, status, why):
    from tests.test_oracle import ORIGINAL, Harness

    harness = Harness(tmp_path, memory_mb=512)
    candidate = harness.candidate(ORIGINAL.replace("    return sum", failure, 1))
    response = harness.executor.run(candidate, "checks", {"command": harness.task.spec.checks.command}, timeout=30)
    # What the real worker and executor return for "checks": the verdict, the exit code and the
    # tails of the worker's stdout and stderr (which the test process inherits).
    assert {"passed", "returncode", "stdout", "stderr"} <= set(response) and response["passed"] is False
    result = project_tests_part(harness.evaluator, harness.original, candidate)
    assert result["status"] == status, result
    assert why in result["reason"]
    if status == "refuted":
        assert result["failing"] == ["test_small (test_solution.Test.test_small)"]


def test_certificate_fields_serialize_only_when_set():
    configured = RunConfig.model_validate({"certificate": {"mode": "gate", "hash_seeds": [0, 1, 2]}})
    dumped = configured.model_dump()
    assert dumped["certificate"]["mode"] == "gate" and dumped["certificate"]["hash_seeds"] == [0, 1, 2]
    assert RunConfig.model_validate(dumped) == configured
    result = RunResult(task="t", status="unchanged", reason="r", elapsed_seconds=1.0)
    assert "certificate" not in result.model_dump()
    assert RunResult(task="t", status="unchanged", reason="r", elapsed_seconds=1.0,
                     certificate={"verdict": "passed"}).model_dump()["certificate"] == {"verdict": "passed"}


@pytest.mark.parametrize("removed", [
    {"certificate": {"prover": True}}, {"certificate": {"mutation": True}}, {"certificate": {"max_mutants": 4}},
    {"certificate": {"direct_oracle": True}}, {"certificate": {"heavy_inputs": 9}}, {"certificate": {"seed": 1}},
    {"benchmark": {"behavior_hash_seeds": [1]}}, {"benchmark": {"introspection": "gate"}},
])
def test_removed_certificate_settings_are_refused_not_ignored(removed):
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        RunConfig.model_validate(removed)


# ----------------------------------------------------------------------------- part isolation


def _gate(**certificate) -> RunConfig:
    return RunConfig.model_validate({
        "execution": {"backend": "local"},
        "search": {"max_candidates": 1, "max_run_seconds": 120, "profile": True},
        "benchmark": {"search_pairs": 3, "validation_pairs": 5, "values_per_process": 1,
                      "min_time_seconds": 0.001, "memory_repeats": 1, "bootstrap_samples": 100},
        "certificate": {"mode": "gate", **certificate},
    })


def test_a_harness_error_in_one_part_is_incomplete_and_never_changes_the_outcome(tmp_path, task, good_proposal,
                                                                                 monkeypatch):
    def crash(*args, **kwargs):
        raise RuntimeError("integrity worker exploded")

    monkeypatch.setattr("llmopt.certificate.assess_integrity", crash)
    run = tmp_path / "run"
    result = Optimizer(task, _gate(), run, executor=FakeExecutor(), provider=FakeProvider([good_proposal])).run()
    assert result.status == "improved", result.reason
    assert result.certificate is not None and result.certificate["verdict"] == "incomplete"
    saved = Certificate.model_validate_json((run / "validation" / "certificate.json").read_text())
    # No [behavior]: final validation ran no oracle, so the oracle part is off.
    assert saved.parts == {"tests": "passed", "oracle": "off", "integrity": "incomplete"}
    assert any("integrity worker exploded" in reason for reason in saved.reasons)
    assert "## Certificate" in (run / "report.md").read_text() and (run / "accepted.patch").read_text()
    assert not (run / "validation" / "accepted-inputs.json").exists()


@pytest.mark.parametrize("mode", ["report", "gate"])
def test_a_certificate_that_cannot_be_built_at_all_never_changes_the_outcome(tmp_path, task, good_proposal,
                                                                            monkeypatch, mode):
    def explode(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("llmopt.validation.build_certificate", explode)
    run = tmp_path / "run"
    config = _gate().model_copy(update={"certificate": CertificateConfig(mode=mode)})
    result = Optimizer(task, config, run, executor=FakeExecutor(), provider=FakeProvider([good_proposal])).run()
    assert result.status == "improved" and result.certificate["verdict"] == "incomplete"
    assert "disk full" in result.certificate["reasons"][0] and (run / "certificate-error.log").is_file()


class NoBatchExecutor(FakeExecutor):
    """Workers that cannot run observe_batch (the hash-seed pass's action)."""

    def run(self, project, action, payload, **options):
        if action == "observe_batch":
            raise AssertionError(action)
        return super().run(project, action, payload, **options)


def test_workers_that_cannot_run_a_part_make_it_incomplete_not_refuted(tmp_path, task, good_proposal):
    # The hash-seed pass fails as a harness error.
    run = tmp_path / "run"
    result = Optimizer(task, _gate(hash_seeds=[1]), run, executor=NoBatchExecutor(),
                       provider=FakeProvider([good_proposal])).run()
    assert result.status == "improved"
    saved = json.loads((run / "validation" / "certificate.json").read_text())
    assert saved["verdict"] == "incomplete" and saved["refuted_by"] == []
    assert saved["parts"] == {"tests": "passed", "oracle": "off", "integrity": "incomplete"}
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    assert any(event.get("event") == "certificate.issued" for event in events)


def test_nothing_from_the_certificate_reaches_the_model(tmp_path, task, good_proposal):
    provider = FakeProvider([good_proposal])
    Optimizer(task, _gate(), tmp_path / "run", executor=FakeExecutor(), provider=provider).run()
    assert len(provider.calls) == 1  # the certificate runs after the last model call
    assert "certificate" not in json.dumps(provider.calls)


def introspecting(good: Proposal) -> Proposal:
    """The good ordered_dedup rewrite plus a frame read on a changed line."""
    edit = good.edits[0]
    content = "import sys\n\n\n" + edit.content.replace(
        "    return result\n", "    sys._getframe(0)\n    return result\n")
    return good.model_copy(update={"edits": [edit.model_copy(update={"content": content})]})


@pytest.mark.parametrize("mode", ["gate", "report"])
def test_an_integrity_refutation_keeps_the_original_in_gate_and_is_only_reported_in_report_mode(
        tmp_path, task, good_proposal, mode):
    run = tmp_path / "run"
    config = _gate(introspection="gate").model_copy(
        update={"certificate": CertificateConfig(mode=mode, introspection="gate")})
    result = Optimizer(task, config, run, executor=FakeExecutor(),
                       provider=FakeProvider([introspecting(good_proposal)])).run()
    certificate = Certificate.model_validate_json((run / "validation" / "certificate.json").read_text())
    assert certificate.verdict == "refuted" and certificate.refuted_by == ["integrity"]
    assert certificate.integrity["introspection_hits"][0]["what"].endswith("_getframe")
    if mode == "gate":
        assert result.status == "unchanged" and "certificate refuted" in result.reason
        assert "integrity" in result.reason and (run / "accepted.patch").read_text() == ""
    else:
        assert result.status == "improved" and result.certificate["verdict"] == "refuted"
        assert (run / "accepted.patch").read_text()
