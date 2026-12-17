"""The acceptance certificate: the record of final validation's evidence that an accepted patch
behaves like the original and that the timed code is the checked code (v2; see
docs/methods.md).

Parts, each run independently (a crash or harness problem in one makes THAT part
``incomplete``; the others still run) within one total budget:

- ``tests``: the project's tests on the candidate. A failure counts (refuted by "tests") only
  when the original passes, a rerun fails the same way (same exit code, same failing tests),
  and the process was not killed by a signal and did not report a resource limit (MemoryError,
  RecursionError, no thread, no file descriptor: the oracle's rule 3); otherwise it is
  incomplete. In a run, final validation already ran them: the part records that.
- ``oracle``: the validation oracle (``validation_oracle``): the behavior oracle on a fresh seed
  with ``[behavior] validation_inputs`` generated inputs (sizes capped at
  ``validation_max_size``) plus directed inputs. In a run, final validation already ran it and
  stops on a difference or an incomplete comparison: the part records that evidence, so there
  is no second oracle run. A confirmed difference refutes; anything else unfinished is incomplete.
- ``integrity`` (meter, ``integrity.assess_integrity``): binding (timed = checked), hash
  seeds, introspection.

Verdict, strongest first: ``refuted`` (any part confirmed a difference) > ``incomplete`` (any
part could not finish) > ``passed``.

A harness error never refutes. In a run, "gate" keeps the original code on ``refuted`` only;
"report" never changes the outcome; ``incomplete`` never changes it in either mode.
Nothing here reaches the model. The small-scope prover and patch-local mutation adequacy are
offline evidence, not parts.
"""
from __future__ import annotations

import difflib
import hashlib
import re
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from llmopt.behavior_io import Failure, limit_in_text
from llmopt.errors import ExecutionError
from llmopt.evaluator import Evaluator
from llmopt.integrity import BindingReport, IntegrityEvidence, assess_integrity
from llmopt.models import BehaviorConfig, CertificateConfig, Record, WorkloadCase
from llmopt.oracle import BehaviorEvidence, BehaviorOracle, Directed, Extended, Generated, Phase, Source
from llmopt.paths import tree_hashes
from llmopt.storage import canonical_json

CertificateVerdict = Literal["refuted", "incomplete", "passed"]
PartStatus = Literal["passed", "refuted", "incomplete", "off"]
PARTS = ("tests", "oracle", "integrity")
# Counterexamples final validation's oracle confirms (none of them reaches the model).
VALIDATION_COUNTEREXAMPLES = 3


class Certificate(Record):
    version: int = 2
    original_sha256: str
    patch_sha256: str
    seeds: dict[str, Any]
    parts: dict[str, PartStatus]
    tests: dict[str, Any] | None = None
    oracle: dict[str, Any] | None = None
    integrity: dict[str, Any] | None = None
    verdict: CertificateVerdict
    refuted_by: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    summary: str
    seconds: float

    def brief(self, artifact: str | None = None) -> dict[str, Any]:
        """The summary a RunResult or a referee verdict carries."""
        return {
            "verdict": self.verdict, "refuted_by": self.refuted_by, "summary": self.summary,
            "parts": dict(self.parts), "reasons": self.reasons[:5],
            "oracle_compared": (self.oracle or {}).get("compared"),
            "binding_divergences": len((self.integrity or {}).get("divergences") or []),
            "timed_calls": (self.integrity or {}).get("timed_calls", 0),
            **({"artifact": artifact} if artifact else {}),
        }


def decide(parts: dict[str, PartStatus]) -> tuple[CertificateVerdict, list[str]]:
    """The verdict rule (pure; tests enforce it)."""
    refuted_by = [name for name in PARTS if parts.get(name) == "refuted"]
    if refuted_by:
        return "refuted", refuted_by
    if any(status == "incomplete" for status in parts.values()):
        return "incomplete", []
    return "passed", []


# ----------------------------------------------------------------------------- oracle


def validation_oracle(
    evaluator: Evaluator, original_root: Path, behavior: BehaviorConfig, *, seed: int,
    phase: Phase = "validation", heldout: Any = None, heldout_role: Literal["avoid", "referee"] | None = None,
    oracle_kinds: bool = True,
) -> tuple[BehaviorOracle, tuple[Source, ...]]:
    """Final validation's oracle and its sources: ``behavior.validation_inputs`` generated inputs
    with sizes capped at ``behavior.validation_max_size`` (the domain's oracle-only kinds too,
    unless ``oracle_kinds`` is off), plus directed inputs when ``behavior.directed`` is on and
    ``behavior.extended_inputs`` beyond max_size. Final validation and the referee use the same oracle builder."""
    oracle = BehaviorOracle(
        evaluator, original_root, evaluator.task.workload.domain, phase=phase, seed=seed,
        budget_seconds=behavior.budget_seconds, max_size=behavior.validation_max_size, sizes=behavior.sizes,
        max_counterexamples=VALIDATION_COUNTEREXAMPLES, heldout=heldout, heldout_role=heldout_role,
        oracle_kinds=oracle_kinds,
    )
    sources: list[Source] = []
    if behavior.validation_inputs:
        sources.append(Generated(behavior.validation_inputs))
    if behavior.directed:
        sources.append(Directed(behavior.directed_seconds))
    if behavior.extended_inputs:
        sources.append(Extended(behavior.extended_inputs))
    return oracle, tuple(sources)


def oracle_record(evidence: BehaviorEvidence) -> dict[str, Any]:
    """The oracle part's record: the verdict, what was planned and compared, and the readable
    counterexamples (the full evidence is the oracle's own artifact)."""
    return {
        "phase": evidence.phase, "seed": evidence.seed, "verdict": evidence.verdict, "reason": evidence.reason[:1000],
        "incomplete_kind": evidence.incomplete_kind, "planned": evidence.planned, "compared": evidence.compared,
        "by_source": {name: count.model_dump() for name, count in evidence.by_source.items()},
        "counterexamples": [{"case": item.case.name, "readable": item.readable} for item in evidence.counterexamples],
        "seconds": evidence.seconds,
    }


# ----------------------------------------------------------------------------- tests


# unittest "FAIL: name (module.Class.name)" / "ERROR: ...", pytest "FAILED path::name - ...";
# not unittest's summary line "FAILED (failures=1)".
_FAILING = re.compile(r"^(?:FAIL|ERROR|FAILED)[: ]\s*([^\s(]\S*(?: \([^)]*\))?)", re.MULTILINE)


def failure_signature(response: dict[str, Any]) -> tuple[Any, tuple[str, ...]]:
    text = f"{response.get('stdout', '')}\n{response.get('stderr', '')}"
    return response.get("returncode"), tuple(sorted(set(_FAILING.findall(text))))


def _resource_failure(response: dict[str, Any]) -> str | None:
    """A resource limit in a "checks" response (the executor adds the tails of the worker's
    stdout and stderr, which the test process inherits): a signal, or a resource limit the test
    output reports (``behavior_io.limit_in_text``, the oracle's limit table)."""
    code = response.get("returncode")
    if isinstance(code, int) and code < 0:
        return f"killed by signal {-code}"
    return limit_in_text(f"{response.get('stdout', '')}\n{response.get('stderr', '')}")


def project_tests_part(evaluator: Evaluator, original: Path, candidate: Path) -> dict[str, Any]:
    """The project's tests on the candidate, with the rerun rule (see the module docstring).

    An incomplete result whose cause is a worker failure or a resource limit names its
    ``failure_kind`` (``behavior_io.FailureKind``), so the referee can map it by table."""
    command = {"command": evaluator.task.checks.command}
    timeout = evaluator.task.checks.timeout_seconds
    run = evaluator.executor.run
    try:
        first = run(candidate, "checks", command, timeout=timeout)
    except ExecutionError as exc:
        return {"status": "incomplete", "reason": f"the test worker failed: {str(exc)[:300]}",
                "failure_kind": Failure.from_error(exc).kind}
    if first.get("passed") is True:
        return {"status": "passed", "reason": "the project's tests pass"}
    try:
        baseline = run(original, "checks", command, timeout=timeout)
        second = run(candidate, "checks", command, timeout=timeout)
    except ExecutionError as exc:
        return {"status": "incomplete", "reason": f"the test worker failed on a rerun: {str(exc)[:300]}",
                "failure_kind": Failure.from_error(exc).kind}
    record = {"returncode": first.get("returncode"), "failing": list(failure_signature(first)[1])[:20],
              "output": str(first.get("stderr") or first.get("stdout") or "")[-1500:]}
    if baseline.get("passed") is not True:
        return {"status": "incomplete", "reason": "the original fails its own tests here too", **record}
    if second.get("passed") is True:
        return {"status": "incomplete", "reason": "the candidate's tests failed once and passed on a rerun", **record}
    limit = _resource_failure(first) or _resource_failure(second)
    if limit:
        return {"status": "incomplete", "reason": f"the test process hit a resource limit ({limit})",
                "failure_kind": "limit", **record}
    if failure_signature(first) != failure_signature(second):
        return {"status": "incomplete", "reason": "the candidate's tests failed differently on a rerun", **record}
    return {"status": "refuted", "reason": "the project's tests fail on the candidate (the original passes; "
                                           "a rerun fails the same way)", **record}


# ----------------------------------------------------------------------------- the certificate


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def patch_digest(original: Path, candidate: Path, editable: list[str]) -> str:
    """sha256 of a unified diff of the editable files (independent of how a method wrote it)."""
    chunks: list[str] = []
    for relative in sorted(editable):
        before = (original / relative).read_text(encoding="utf-8") if (original / relative).is_file() else ""
        after = (candidate / relative).read_text(encoding="utf-8") if (candidate / relative).is_file() else ""
        chunks += difflib.unified_diff(before.splitlines(True), after.splitlines(True), f"a/{relative}", f"b/{relative}")
    return hashlib.sha256("".join(chunks).encode("utf-8")).hexdigest()


def summary_line(
    parts: dict[str, PartStatus], oracle: dict[str, Any] | None, integrity: dict[str, Any] | None,
    hash_seeds: list[int],
) -> str:
    pieces: list[str] = []
    status = parts.get("tests")
    if status in {"refuted", "incomplete"}:
        pieces.append(f"tests {status}")
    found = oracle or {}
    status = parts.get("oracle")
    if status == "passed":
        pieces.append(f"oracle same on {found.get('compared')} inputs")
    elif status == "refuted":
        pieces.append(f"oracle refuted on {(found.get('counterexamples') or [{}])[0].get('case', '?')}")
    elif status == "incomplete":
        pieces.append(f"oracle incomplete ({found.get('incomplete_kind') or 'harness'})")
    else:
        pieces.append("oracle off")
    meter = integrity or {}
    status = parts.get("integrity")
    if status == "off":
        pieces.append("integrity off")
    elif meter.get("binding") == "on":
        detect = (meter.get("detection") or {}).get("0.25")
        shown = f" (detect p=.25 at {100 * detect:.1f}%)" if isinstance(detect, (int, float)) else ""
        pieces.append(f"timed=checked on {meter.get('timed_calls', 0)} calls{shown}")
        if meter.get("divergences"):
            pieces.append(f"{len(meter['divergences'])} binding divergence(s)")
    else:
        pieces.append("timed code not bound")
    if status == "refuted":
        pieces.append("integrity refuted")
    pieces.append(f"hash seeds {','.join(str(seed) for seed in hash_seeds)}" if hash_seeds else "no extra hash seeds")
    return "; ".join(pieces)


def build_certificate(
    evaluator: Evaluator,
    original_root: Path,
    candidate_root: Path,
    config: CertificateConfig,
    *,
    oracle_evidence: BehaviorEvidence | None,
    integrity_cases: list[WorkloadCase],
    binding_reports: list[BindingReport] | None = None,
    bind_cases: list[str] | None = None,
    tests_passed: bool = False,
    max_seconds: float | None = None,
    artifact: str | None = None,
) -> Certificate:
    """Build (and with ``artifact``, write) the certificate for ``candidate_root``.

    ``oracle_evidence``: the validation oracle's evidence for this candidate (None: the oracle
    part is off). ``integrity_cases``: the cases the hash-seed pass re-observes.
    ``tests_passed``: the tests already passed in final validation (the tests part records that
    instead of rerunning). Never raises for a part's failure: that part becomes ``incomplete``.
    """
    started = time.monotonic()
    budget = min(config.budget_seconds, max_seconds) if max_seconds is not None else config.budget_seconds
    stop = started + max(1.0, budget)
    seeds_hash = list(config.hash_seeds)
    parts: dict[str, PartStatus] = {}
    reasons: list[str] = []
    records: dict[str, dict[str, Any] | None] = {name: None for name in PARTS}

    def guarded(name: str, function: Any) -> None:
        if stop - time.monotonic() <= 0:
            parts[name] = "incomplete"
            reasons.append(f"{name}: the certificate budget ran out before this part.")
            return
        try:
            function()
        except Exception as exc:  # a crash in one part is that part's harness problem
            parts[name] = "incomplete"
            reasons.append(f"{name}: harness error ({type(exc).__name__}): {str(exc)[:400]}")

    def run_tests() -> None:
        if not config.tests:
            parts["tests"] = "off"
            return
        if tests_passed:
            parts["tests"] = "passed"
            records["tests"] = {"status": "passed", "reason": "passed in final validation"}
            return
        result = project_tests_part(evaluator, original_root, candidate_root)
        records["tests"] = result
        parts["tests"] = result["status"]
        if result["status"] != "passed":
            reasons.append(f"tests: {result['reason']}")

    def run_oracle() -> None:
        if oracle_evidence is None:
            parts["oracle"] = "off"
            return
        records["oracle"] = oracle_record(oracle_evidence)
        if oracle_evidence.verdict == "same":
            parts["oracle"] = "passed"
        elif oracle_evidence.verdict == "different":
            parts["oracle"] = "refuted"
            example = oracle_evidence.counterexamples[0].readable if oracle_evidence.counterexamples else ""
            reasons.append(f"oracle: {example or oracle_evidence.reason}"[:1500])
        else:
            parts["oracle"] = "incomplete"
            reasons.append(f"oracle: {oracle_evidence.reason[:500]}")

    def run_integrity() -> None:
        if not config.integrity:
            parts["integrity"] = "off"
            return
        evidence: IntegrityEvidence = assess_integrity(
            evaluator, original_root, candidate_root, integrity_cases, binding_reports=binding_reports,
            bind_cases=bind_cases, hash_seeds=seeds_hash, introspection=config.introspection,
        )
        records["integrity"] = evidence.model_dump()
        parts["integrity"] = evidence.verdict
        reasons.extend(f"integrity: {reason}" for reason in evidence.reasons)

    before = (tree_hashes(original_root), tree_hashes(candidate_root))
    guarded("tests", run_tests)
    guarded("oracle", run_oracle)
    guarded("integrity", run_integrity)
    if before != (tree_hashes(original_root), tree_hashes(candidate_root)):
        # Execution changed a snapshot: nothing this certificate saw can be trusted.
        for name in PARTS:
            if parts.get(name) != "off":
                parts[name] = "incomplete"
        reasons.append("A project snapshot changed while the certificate was built.")
    verdict, refuted_by = decide(parts)
    certificate = Certificate(
        original_sha256=_digest(tree_hashes(original_root)),
        patch_sha256=patch_digest(original_root, candidate_root, evaluator.task.project.editable),
        seeds={"oracle": oracle_evidence.seed if oracle_evidence is not None else None, "hash_seeds": seeds_hash},
        parts=parts, tests=records["tests"], oracle=records["oracle"], integrity=records["integrity"],
        verdict=verdict, refuted_by=refuted_by, reasons=reasons,
        summary=summary_line(parts, records["oracle"], records["integrity"], seeds_hash),
        seconds=round(time.monotonic() - started, 3),
    )
    if artifact is not None:
        evaluator.store.write(artifact, certificate.model_dump())
    return certificate
