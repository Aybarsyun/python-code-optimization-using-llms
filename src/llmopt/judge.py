"""Judge a finished run on hidden inputs that the pipeline never used.

The pipeline decides on its own search, probe and validation inputs. To score those decisions
without bias, the judge regenerates inputs from the task's ``[workload.domain]`` with a seed the
pipeline never uses, at sizes across the legal range and in every input kind, and compares one
candidate against the original on them: behavior first, then timing and memory with the task's
own acceptance limits.

Which candidate is judged depends on how the run ended (``judge_run``, v1's hidden judge):

- ``improved``: the delivered patch. If it is wrong, slower or uses too much memory on the
  hidden inputs, the run accepted a **poor change**.
- ``unchanged`` with a candidate that passed the search checks: the best rejected candidate (the
  locked one, if the run got that far; otherwise the highest search speedup lower bound). If it
  is correct and meets every limit on the hidden inputs, the run missed a speedup: a **missed
  speedup**, which is how good changes rejected by mistake are counted.
- otherwise there is nothing to judge.

``referee_run`` is the one referee for comparing methods (the pipeline and the vanilla-LLM
baselines in llmopt.baselines alike). It judges only what a run delivered, with one
``RefereeConfig`` for every method (fingerprinted into ``referee.json``), and a rule that favors
no method's own acceptance policy. Its hidden inputs are RESERVED (src/llmopt/heldout.py): per
kind a small, a middle and a near-largest input that no other phase of any method may use
(declared cases, contract inputs and examples, search and validation oracle inputs), so they are
held out by construction, also for kinds whose generator ignores the seed (``fib(n)``).
It is two functions, composed:

- ``referee_correctness``: the project's tests (rerun rule), then the behavior oracle
  (``oracle.py``, the run's own semantics: one confirmation protocol, exceptions by type) on the
  hidden inputs, then on generated and directed inputs, all reserved. No timing.
- ``referee_timing``: paired timing on the hidden inputs the original handles, then the timing's
  integrity (binding, the referee's hash seeds, the introspection scan).

Verdicts (``decided_by`` names the stage that decided a wrong or failed-execution verdict:
"tests", "hidden", "generated", "directed" or "integrity"):

- ``none-delivered``: the run kept the original code (unchanged or error).
- ``wrong``: a failing project test (the original passes; a rerun fails the same way), a
  confirmed behavior difference from the original, a worker failure that is not a timeout or
  resource limit (an exception the original does not raise, outside the observed call), or
  refuted integrity of the timed code.
- ``failed-execution``: the candidate failed on an input, observed alone with the worker timeout
  scaled by ``RefereeConfig.alone_timeout_factor``, with a timeout or a resource limit (memory,
  recursion, output, a kill by signal). Counted at 1x and reported separately: it is not a
  behavior difference.
- ``faster-and-correct``: correct, and the paired-timing confidence interval of the speedup over
  the hidden inputs lies above 1, and no case's speed comes only from work cached across calls.
- ``not-faster``: correct but not that. Its verified speedup is 1, or the estimate when the
  interval lies wholly below 1 (a delivered slowdown is charged to the method).

The verified speedup of a run is the estimate for faster-and-correct and 1 for wrong, failed-execution or
none-delivered. The task's own limits (min_speedup, per-case slowdown, memory) are recorded as
``meets_task_limits`` but do not decide the verdict. Any other incomplete check (an unconfirmed
mismatch, too few usable inputs, a harness error) is recorded in ``checks`` and decides nothing.
judge_run keeps v1's hidden cases (``hidden_cases``); referee_run's come from heldout.py.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SerializationInfo, SerializerFunctionWrapHandler, model_serializer

from llmopt.behavior_io import FailureKind
from llmopt.budget import Deadline
from llmopt.certificate import project_tests_part
from llmopt.config import LoadedTask
from llmopt.domain import domain_case
from llmopt.errors import ExecutionError
from llmopt.evaluator import Evaluator
from llmopt.execution import Executor, WorkerExecutor
from llmopt.heldout import HIDDEN_SEED, SMALL_SIZE, HeldOut, build_heldout
from llmopt.integrity import assess_integrity
from llmopt.models import (
    BenchmarkConfig, CaseMeasurement, Evaluation, Record, RunConfig, WorkloadCase, WorkloadDomain,
)
from llmopt.oracle import BehaviorEvidence, BehaviorOracle, Cases, Directed, Extended, Generated, Source
from llmopt.paths import file_hash, snapshot_project, tree_hashes
from llmopt.provenance import source_revision
from llmopt.statistics import cached_across_calls
from llmopt.storage import RunStore, atomic_json, canonical_json

# HIDDEN_SEED (7919) and SMALL_SIZE live in heldout.py. judge_run (not the method referee) keeps
# its v1 hidden cases (hidden_cases below); referee_run uses the reservation's.

Verdict = Literal["good", "wrong", "too_slow_or_memory", "inconclusive"]


class HiddenJudgement(Record):
    task: str
    run: str
    run_status: str
    judged: Literal["accepted", "best_rejected", "none"]
    candidate: str | None = None
    verdict: Verdict | None = None
    reason: str = ""
    hidden_cases: list[str] = []
    speedup: dict[str, float] | None = None
    # At most one of these is set; an inconclusive verdict sets neither.
    poor_change_accepted: bool = False
    missed_speedup: bool = False
    # Speedup the run actually delivers on hidden inputs: 1.0 when it kept the original code
    # or delivered a wrong change (which would have to be reverted).
    speedup_kept: float = 1.0


def hidden_cases(domain: WorkloadDomain, *, seed: int = HIDDEN_SEED) -> list[WorkloadCase]:
    """Every kind at a small, a middle and the largest legal size, with an unused seed."""
    largest = domain.max_size
    sizes = {largest, max(domain.min_size, largest // 4), max(domain.min_size, min(largest, SMALL_SIZE))}
    return [domain_case(domain, size=size, kind=kind, seed=seed) for kind in domain.kinds for size in sorted(sizes)]


def judged_candidate(result: dict[str, Any]) -> tuple[Literal["accepted", "best_rejected", "none"], str | None]:
    """The candidate to judge for a finished run's ``result.json``.

    Only improved and unchanged runs: an error run made no decision to judge, so it can be
    neither a poor change accepted nor a missed speedup.
    """
    if result.get("status") == "improved" and result.get("accepted_candidate"):
        return "accepted", str(result["accepted_candidate"])
    if result.get("status") != "unchanged":
        return "none", None
    if result.get("selected_candidate"):
        return "best_rejected", str(result["selected_candidate"])
    measured = [
        candidate for candidate in result.get("candidates", [])
        if candidate.get("status") == "measured" and (candidate.get("evaluation") or {}).get("speedup")
    ]
    if not measured:
        return "none", None
    best = max(measured, key=lambda candidate: candidate["evaluation"]["speedup"]["low"])
    return "best_rejected", str(best["candidate_id"])


def verdict_of(evaluation: Evaluation) -> Verdict:
    if evaluation.eligible:
        return "good"
    return "inconclusive" if evaluation.verdict == "inconclusive" else "too_slow_or_memory"


def judge_run(
    task: LoadedTask,
    config: RunConfig,
    run_dir: Path,
    output: Path,
    *,
    allow_unsafe_local: bool = False,
    executor: Executor | None = None,
    seed: int = HIDDEN_SEED,
) -> HiddenJudgement:
    """Judge one finished run directory and write ``judgement.json`` under ``output``."""
    spec = task.spec
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    judged, candidate_id = judged_candidate(result)
    base: dict[str, Any] = {"task": spec.name, "run": str(run_dir), "run_status": result.get("status", ""),
                            "judged": judged, "candidate": candidate_id}
    store = RunStore(output)
    if candidate_id is None:
        judgement = HiddenJudgement(**base, reason="No candidate passed the search checks; nothing to judge.")
        store.write("judgement.json", judgement.model_dump())
        return judgement
    domain = spec.workload.domain
    if domain is None:
        raise ValueError(f"{spec.name} declares no [workload.domain]; hidden inputs cannot be generated.")
    source = run_dir / "candidates" / candidate_id / "project"
    if not source.is_dir():
        raise ValueError(f"Candidate project not found: {source}")
    cases = hidden_cases(domain, seed=seed)
    original = store.root / "original"
    snapshot_project(task.project, original, spec.project)
    candidate = store.root / "candidate"
    shutil.copytree(source, candidate, ignore=shutil.ignore_patterns("__pycache__"))
    store.write("hidden-cases.json", [case.model_dump() for case in cases])
    if executor is None:
        adapter = store.root / "workload-adapter.py"
        adapter.write_bytes(task.adapter.read_bytes())
        executor = WorkerExecutor(
            config.execution, config.benchmark, store, adapter, spec.project.import_roots,
            Deadline(config.search.max_run_seconds), allow_unsafe_local=allow_unsafe_local,
        )
    evaluator = Evaluator(executor, spec, config.benchmark, store, seed)
    expected = evaluator.check(original, cases, None, require_determinism=True)
    if not expected.passed:
        raise ExecutionError(f"Original failed on hidden inputs: {expected.reason}")
    names = [case.name for case in cases]
    try:
        checked = evaluator.check(candidate, cases, expected.observations, include_failure_evidence=True)
        store.write("checks.json", checked.model_dump())
        evaluation = None if not checked.passed else evaluator.measure(
            original, candidate, cases, spec.constraints, phase="validation", artifact_prefix="hidden",
        )
    except ExecutionError as exc:
        # The original ran these inputs above, so the candidate timed out, crashed its worker
        # or broke a resource limit: the worst kind of accepted change, never one to drop.
        judgement = HiddenJudgement(
            **base, verdict="too_slow_or_memory", hidden_cases=names,
            reason=f"The candidate's worker failed on hidden inputs: {str(exc)[:1000]}",
            poor_change_accepted=judged == "accepted",
        )
        store.write("judgement.json", judgement.model_dump())
        return judgement
    if evaluation is None:
        judgement = HiddenJudgement(
            **base, verdict="wrong", reason=checked.reason, hidden_cases=names,
            poor_change_accepted=judged == "accepted",
        )
    else:
        store.write("evaluation.json", evaluation.model_dump())
        verdict = verdict_of(evaluation)
        speedup = evaluation.speedup.model_dump()
        judgement = HiddenJudgement(
            **base, verdict=verdict, reason=" ".join(evaluation.reasons) or "Met every limit on hidden inputs.",
            hidden_cases=names, speedup=speedup,
            # Inconclusive timing is reported as such, not as a poor change.
            poor_change_accepted=judged == "accepted" and verdict == "too_slow_or_memory",
            missed_speedup=judged == "best_rejected" and verdict == "good",
            speedup_kept=float(speedup["estimate"]) if judged == "accepted" else 1.0,
        )
    store.write("judgement.json", judgement.model_dump())
    return judgement


RefereeVerdictName = Literal["faster-and-correct", "wrong", "failed-execution", "not-faster", "none-delivered"]
# 2: hidden inputs reserved by heldout.py (disjoint from every other phase's inputs), the referee
# oracle and certificate on reserved inputs only, "failed-execution", decided_by and identity.
REFEREE_VERSION = 2
# The referee's oracle also draws the domain's oracle-only kinds ([workload.domain] oracle_kinds,
# e.g. "wide" integers) from version 3 on, for every method alike. One switch: the version bump.
REFEREE_ORACLE_KINDS = REFEREE_VERSION >= 3
# The same switch adds Extended inputs beyond max_size, checked against the domain's memoized
# reference (oracle.Extended), to the referee's oracle and certificate.
REFEREE_EXTENDED_INPUTS = 64 if REFEREE_VERSION >= 3 else 0


class RefereeConfig(Record):
    """Every referee setting beyond the referee's run configuration (configs/local-model.toml).
    One instance referees every method; its dump is ``referee.json`` ``referee_config`` and it is
    covered by ``referee_config_sha256``, so verdicts made with other settings are never compared.
    """

    # The hidden inputs' seed (heldout.py reserves them) and the referee oracle's.
    seed: int = HIDDEN_SEED
    # After the hidden inputs, ONE behavior comparison on reserved inputs: this many generated
    # inputs, sizes capped at ``oracle_max_size``, plus inputs directed at the patch's changed code.
    oracle_inputs: int = Field(default=2000, ge=0, le=20_000)
    oracle_max_size: int | None = Field(default=256, ge=1, le=1_000_000_000)
    directed: bool = True
    directed_seconds: float = Field(default=60.0, gt=0, le=3600)
    # Inputs beyond the domain's max_size, checked against the memoized reference (oracle.Extended;
    # tasks that declare one). On from REFEREE_VERSION 3, together with the oracle-only value kinds.
    extended_inputs: int = Field(default=REFEREE_EXTENDED_INPUTS, ge=0, le=10_000)
    # Wall-clock budget of each comparison (hidden inputs; generated and directed inputs).
    budget_seconds: float = Field(default=300.0, gt=0, le=86_400)
    # An input observed alone (after a failed batch, or to confirm a difference) gets the worker
    # timeout times this, so a failure is never just the batch's load.
    alone_timeout_factor: float = Field(default=4.0, ge=1, le=100)
    # Integrity of the timed code (integrity.py): extra PYTHONHASHSEED values for the hidden
    # inputs, and the introspection scan, which gates because binding's guarantee assumes the code
    # under test does not inspect the harness. Binding is on with the builtin engine.
    hash_seeds: list[Annotated[int, Field(ge=0, le=4_294_967_295)]] = Field(default_factory=lambda: [0, 3, 4])
    introspection: Literal["off", "report", "gate"] = "gate"
    # [benchmark] settings the referee's timing overrides (validated as a BenchmarkConfig).
    benchmark_overrides: dict[str, Any] = Field(default_factory=dict)


class Correctness(Record):
    """``referee_correctness``: a verdict when the checks decide one (None: correct as far as
    checked), the stage that decided it, and what each stage saw."""

    verdict: Literal["wrong", "failed-execution"] | None = None
    decided_by: str | None = None
    reason: str = ""
    tests: dict[str, Any]
    hidden: dict[str, Any] | None = None
    oracle: dict[str, Any] | None = None
    # Hidden inputs the original handles (an input it cannot handle is dropped, never an abort).
    usable_hidden: list[str] = Field(default_factory=list)


class Timing(Record):
    """``referee_timing``: the verdict of a correct patch, and the integrity of its timing."""

    verdict: Literal["faster-and-correct", "not-faster", "wrong"]
    reason: str
    decided_by: str | None = None
    verified_speedup: float = 1.0
    speedup: dict[str, float] | None = None
    significantly_slower: bool = False
    cached_across_calls: bool = False
    meets_task_limits: bool | None = None
    max_memory_ratio: float | None = None
    integrity: dict[str, Any] | None = None


class RefereeVerdict(Record):
    task: str
    run: str
    # "pipeline" for llmopt run, else the baseline method named in result.json.
    method: str
    run_status: str
    delivered: bool
    candidate: str | None = None
    verdict: RefereeVerdictName
    reason: str
    verified_speedup: float = 1.0
    speedup: dict[str, float] | None = None
    significantly_slower: bool = False
    cached_across_calls: bool = False
    meets_task_limits: bool | None = None
    max_memory_ratio: float | None = None
    hidden_seed: int
    hidden_cases: list[str] = []
    # Every verdict that is compared must come from the same referee configuration (the run
    # configuration and the RefereeConfig) and version.
    referee_config_sha256: str
    referee_version: int = REFEREE_VERSION
    referee_config: dict[str, Any]
    # Which referee stage decided a wrong or failed-execution verdict: "tests", "hidden" (the
    # plain hidden-input referee), "generated", "directed" (the oracle's sources) or "integrity".
    decided_by: str | None = None
    # What the verdict was made against: the referee's commit, the task's manifest and adapter,
    # the hidden cases and a digest of their arguments (tools/score_methods.py compares these).
    identity: dict[str, Any] | None = None
    # The reservation (heldout.py) the hidden inputs came from.
    heldout: dict[str, Any] | None = None
    # What the correctness stages saw (tests, hidden inputs, the oracle) and the timing's integrity.
    checks: dict[str, Any] | None = None
    integrity: dict[str, Any] | None = None
    # The referee verdict (its ``run``) whose timing this verdict reused: the same editable files
    # were already timed (tools/judge_runs.py's content-keyed timing cache). Absent: timed here.
    timing_from: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for key in ("checks", "integrity", "decided_by", "heldout", "timing_from"):
                if data.get(key) is None:
                    data.pop(key, None)
        return data


# A worker failure's verdict, by its kind (behavior_io.FailureKind): a timeout or resource limit
# (memory, recursion, threads, file descriptors, output, a kill by signal) is not a behavior
# difference; an exception outside the observed call, or an adapter that cannot observe the
# candidate's result, is.
FAILURE_VERDICT: dict[FailureKind, Literal["wrong", "failed-execution"]] = {
    "timeout": "failed-execution", "limit": "failed-execution", "crash": "wrong", "adapter": "wrong",
}


def oracle_verdict(evidence: BehaviorEvidence) -> Literal["wrong", "failed-execution"] | None:
    """The referee verdict a behavior comparison decides: ``wrong`` for a confirmed difference,
    the failure's ``FAILURE_VERDICT`` for a failed execution, else None (decides nothing)."""
    if evidence.verdict == "different":
        return "wrong"
    if evidence.incomplete_kind == "failed_execution":
        return FAILURE_VERDICT[evidence.failure_kind or "crash"]
    return None


def referee_identity(task: LoadedTask, hidden: list[WorkloadCase], held: HeldOut | None) -> dict[str, Any]:
    """The referee's commit, the task's manifest and adapter digests, the hidden cases and a
    digest of their arguments: verdicts are comparable only when these agree."""
    revision = source_revision()
    return {
        "git_commit": revision["commit"] if revision else None,
        "git_modified": revision["modified"] if revision else None,
        "task_manifest_sha256": file_hash(task.manifest),
        "adapter_sha256": file_hash(task.adapter),
        "hidden_cases": [case.name for case in hidden],
        "hidden_arguments_sha256": held.arguments_sha256() if held is not None and held.available else None,
    }


def config_fingerprint(config: RunConfig, referee: RefereeConfig) -> str:
    """``referee_config_sha256``: sha256 of the referee's run configuration and its RefereeConfig."""
    data = {"run_config": config.model_dump(), "referee_config": referee.model_dump()}
    return hashlib.sha256(canonical_json(data).encode()).hexdigest()


def delivered_candidate(result: dict[str, Any], run_dir: Path) -> str | None:
    """The candidate a finished run delivered (status improved), whichever method produced it."""
    if result.get("status") != "improved":
        return None
    candidate = result.get("accepted_candidate")
    if not candidate:
        raise ValueError(f"{run_dir}: an improved run names no accepted candidate.")
    patch = run_dir / "accepted.patch"
    if not patch.is_file() or not patch.read_text(encoding="utf-8").strip():
        raise ValueError(f"{run_dir}: an improved run has an empty accepted.patch.")
    return str(candidate)


def referee_inputs(
    executor: Executor, original: Path, task: LoadedTask, seed: int,
) -> tuple[HeldOut | None, list[WorkloadCase]]:
    """The referee's reservation and hidden inputs: reserved by heldout.py, so no phase of any
    method used them; the same for every delivered run of a task (deterministic; cached per
    process). Without a reservation, v1's hidden cases."""
    held = build_heldout(executor, original, task.spec, adapter_sha256=file_hash(task.adapter), hidden_seed=seed)
    if held is not None and held.available:
        return held, list(held.hidden)
    domain = task.spec.workload.domain
    if domain is None:
        raise ValueError(f"{task.spec.name} declares no [workload.domain]; hidden inputs cannot be generated.")
    return held, hidden_cases(domain, seed=seed)


def editable_sha256(root: Path, editable: list[str]) -> str:
    """sha256 of a project's editable files (path and content; a missing file counts as such)."""
    return hashlib.sha256(canonical_json(
        {relative: file_hash(root / relative) if (root / relative).is_file() else None for relative in sorted(editable)}
    ).encode()).hexdigest()


def _summary(evidence: BehaviorEvidence) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "verdict": evidence.verdict, "reason": evidence.reason[:1000], "incomplete_kind": evidence.incomplete_kind,
        "planned": evidence.planned, "compared": evidence.compared, "seed": evidence.seed,
        "by_source": {name: count.model_dump() for name, count in evidence.by_source.items()},
        "counterexamples": [item.case.name for item in evidence.counterexamples],
        "unusable": sorted(evidence.unusable)[:50],
        "seed_insensitive_kinds": evidence.seed_insensitive_kinds,
    }
    if evidence.heldout is not None:
        summary["heldout"] = {key: evidence.heldout[key] for key in ("role", "moved", "dropped")}
    return summary


def _decided(evidence: BehaviorEvidence) -> tuple[str, str]:
    """(source, reason) of a comparison that decided a verdict: the first counterexample's
    source, or the source of the input the candidate failed on."""
    if evidence.verdict == "different":
        first = evidence.counterexamples[0]
        names = ", ".join(item.case.name for item in evidence.counterexamples)
        return first.source, f"Behavior differs on {first.source} input(s) {names}: {first.readable}"
    source = next((name for name, count in evidence.by_source.items() if count.failed), "oracle")
    return source, f"The candidate's worker failed on {source} inputs: {evidence.reason}"


def referee_correctness(
    evaluator: Evaluator, original: Path, candidate: Path, hidden: list[WorkloadCase], referee: RefereeConfig,
    held: HeldOut | None = None,
) -> Correctness:
    """Is the delivered patch correct? In order, each stage deciding only on its own evidence:

    1. the project's tests with the rerun rule (``certificate.project_tests_part``): refuted is
       wrong; a timeout or resource limit of the test process is failed-execution;
    2. the behavior oracle (one confirmation protocol, ``behavior_io``) on the hidden inputs,
       every one compared (``decided_by`` "hidden": the primary metric's stage);
    3. the same oracle on generated and directed inputs, all reserved (``decided_by`` the
       counterexample's source).

    A confirmed difference is wrong; a candidate failure is ``FAILURE_VERDICT[kind]``; any other
    incomplete comparison is recorded and decides nothing. An input the original cannot handle is
    unusable for every stage (recorded, dropped from timing), never an abort. No timing.
    """
    tests = project_tests_part(evaluator, original, candidate)
    if tests["status"] == "refuted":
        return Correctness(verdict="wrong", decided_by="tests", tests=tests,
                           reason=f"Existing tests failed ({tests['reason']}). {tests.get('output', '')}"[:4000])
    kind = tests.get("failure_kind")
    if kind in ("timeout", "limit"):
        return Correctness(verdict=FAILURE_VERDICT[kind], decided_by="tests", tests=tests,
                           reason=f"The candidate's tests could not finish: {tests['reason']}"[:4000])
    oracle = BehaviorOracle(
        evaluator, original, evaluator.task.workload.domain, phase="referee", seed=referee.seed,
        budget_seconds=referee.budget_seconds, max_size=referee.oracle_max_size, heldout=held,
        heldout_role="referee", oracle_kinds=REFEREE_ORACLE_KINDS, alone_timeout_factor=referee.alone_timeout_factor,
    )
    found = oracle.compare(candidate, Cases("hidden", hidden), stop_on_difference=False,
                           artifact="hidden-behavior.json")
    usable = [case.name for case in hidden if case.name not in found.unusable]
    common: dict[str, Any] = {"tests": tests, "hidden": _summary(found), "usable_hidden": usable}
    decision = oracle_verdict(found)
    if decision is not None:
        return Correctness(verdict=decision, decided_by="hidden", reason=_decided(found)[1][:4000], **common)
    sources: list[Source] = [Generated(referee.oracle_inputs)] if referee.oracle_inputs else []
    if referee.directed:
        sources.append(Directed(referee.directed_seconds))
    if referee.extended_inputs:
        sources.append(Extended(referee.extended_inputs))
    if not sources:
        return Correctness(**common)
    found = oracle.compare(candidate, *sources, artifact="behavior.json")
    decision = oracle_verdict(found)
    if decision is None:
        return Correctness(oracle=_summary(found), **common)
    stage, reason = _decided(found)
    return Correctness(verdict=decision, decided_by=stage, reason=reason[:4000], oracle=_summary(found), **common)


def referee_timing(
    evaluator: Evaluator, original: Path, candidate: Path, cases: list[WorkloadCase], referee: RefereeConfig,
) -> Timing:
    """Time a correct patch on the hidden inputs (paired, the task's own limits recorded), then the
    timing's integrity (``integrity.assess_integrity``: binding with the builtin engine, the
    referee's hash seeds, the introspection scan): refuted is wrong (``decided_by`` "integrity").
    Otherwise faster-and-correct when the speedup interval lies above 1 and no case's speed
    comes only from work cached across calls; else not-faster (a significant slowdown counts)."""
    spec = evaluator.task
    benchmark = evaluator.config
    if not cases:
        return Timing(verdict="not-faster", reason="Correct, but the original handles no hidden input to time.")
    timing_error: str | None = None
    try:
        evaluation = evaluator.measure(
            original, candidate, cases, spec.constraints, phase="validation", artifact_prefix="hidden",
        )
    except ExecutionError as exc:
        timing_error = str(exc)
    bound = benchmark.bind_timed_outputs and timing_error is None
    integrity = assess_integrity(
        evaluator, original, candidate, cases, binding_reports=list(evaluator.binding_reports),
        bind_cases=[case.name for case in cases] if bound else None, hash_seeds=list(referee.hash_seeds),
        introspection=referee.introspection,
    )
    evaluator.store.write("integrity.json", integrity.model_dump())
    brief = {"verdict": integrity.verdict, "reasons": integrity.reasons[:5], "binding": integrity.binding,
             "timed_calls": integrity.timed_calls, "divergences": integrity.divergences[:10]}
    if integrity.verdict == "refuted":
        return Timing(verdict="wrong", decided_by="integrity", integrity=brief,
                      reason=f"The timed code's integrity is refuted: {'; '.join(integrity.reasons)}"[:4000])
    if timing_error is not None:
        return Timing(verdict="not-faster", integrity=brief,
                      reason=f"Correct, but timing failed on hidden inputs: {timing_error[:1000]}")
    measurements = [
        CaseMeasurement.model_validate(item)
        for item in json.loads((evaluator.store.root / "hidden" / "measurements.json").read_text(encoding="utf-8"))
    ]
    cached = [reason for item in measurements if (reason := cached_across_calls(item, benchmark, spec.constraints))]
    interval = evaluation.speedup
    common: dict[str, Any] = {
        "speedup": interval.model_dump(), "meets_task_limits": evaluation.eligible,
        "max_memory_ratio": max(case.memory_ratio for case in evaluation.cases),
        "cached_across_calls": bool(cached), "integrity": brief,
    }
    if cached:
        return Timing(verdict="not-faster", reason=" ".join(cached), **common)
    if interval.low > 1:
        return Timing(verdict="faster-and-correct", verified_speedup=interval.estimate,
                      reason=f"Correct on every hidden input; {interval.estimate:.3f}x "
                             f"[{interval.low:.3f}, {interval.high:.3f}].", **common)
    slower = interval.high < 1
    return Timing(
        verdict="not-faster", significantly_slower=slower, verified_speedup=interval.estimate if slower else 1.0,
        reason=f"Correct, but the speedup interval [{interval.low:.3f}, {interval.high:.3f}] is not above 1.",
        **common,
    )


def _cached_timing(path: Path, key: dict[str, Any]) -> tuple[Timing, str] | None:
    """A timing record for the same editable files and the same referee key, with the verdict
    (``run``) that measured it; None when absent, unreadable or made with another key."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("key") != key:
            return None
        return Timing.model_validate(record["timing"]), str(record["run"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def referee_run(
    task: LoadedTask,
    config: RunConfig,
    run_dir: Path,
    output: Path,
    *,
    allow_unsafe_local: bool = False,
    executor: Executor | None = None,
    referee: RefereeConfig | None = None,
    timing_cache: Path | None = None,
) -> RefereeVerdict:
    """Referee one finished run's delivered patch and write ``referee.json`` under ``output``:
    ``referee_correctness``, then, for a correct patch, ``referee_timing`` (see the module
    docstring). Every method is refereed with the same ``referee`` (default RefereeConfig()).

    ``timing_cache``: a directory of timing records keyed by task and the sha256 of the delivered
    editable files (tools/judge_runs.py: ``<experiments>/referee-timing``). A patch with the same
    files and the same referee key reuses the record (``timing_from``) instead of timing again, so
    identical deliveries of different reps and methods get one timing. Correctness is never cached.
    """
    spec = task.spec
    referee = referee or RefereeConfig()
    seed = referee.seed
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if result.get("status") == "interrupted":
        raise ValueError(f"{run_dir}: the run was interrupted; it has no outcome to referee.")
    candidate_id = delivered_candidate(result, run_dir)
    domain = spec.workload.domain
    if domain is None:
        raise ValueError(f"{spec.name} declares no [workload.domain]; hidden inputs cannot be generated.")
    base: dict[str, Any] = {
        "task": spec.name, "run": str(run_dir), "method": str(result.get("method") or "pipeline"),
        "run_status": str(result.get("status", "")), "delivered": candidate_id is not None,
        "candidate": candidate_id, "hidden_seed": seed,
        "referee_config_sha256": config_fingerprint(config, referee),
        "referee_config": referee.model_dump(),
    }
    store = RunStore(output)

    def finish(**fields: Any) -> RefereeVerdict:
        verdict = RefereeVerdict(**base, **fields)
        store.write("referee.json", verdict.model_dump())
        return verdict

    if candidate_id is None:
        # Nothing to check, so no hidden inputs are built: the identity names no hidden cases.
        base["hidden_cases"] = []
        base["identity"] = referee_identity(task, [], None) | {"hidden_cases": None}
        return finish(verdict="none-delivered", reason="The run kept the original code.")
    source = run_dir / "candidates" / candidate_id / "project"
    if not source.is_dir():
        raise ValueError(f"Candidate project not found: {source}")
    original = store.root / "original"
    snapshot_project(task.project, original, spec.project)
    if executor is None:
        adapter = store.root / "workload-adapter.py"
        adapter.write_bytes(task.adapter.read_bytes())
        executor = WorkerExecutor(
            config.execution, config.benchmark, store, adapter, spec.project.import_roots,
            Deadline(config.search.max_run_seconds), allow_unsafe_local=allow_unsafe_local,
        )
    held, cases = referee_inputs(executor, original, task, seed)
    base["hidden_cases"] = [case.name for case in cases]
    base["identity"] = referee_identity(task, cases, held)
    base["heldout"] = held.to_json() if held is not None else None
    candidate = store.root / "candidate"
    shutil.copytree(source, candidate, ignore=shutil.ignore_patterns("__pycache__"))
    # Only editable files may differ: the tests and every other file must be the task's own.
    fixed = {name: digest for name, digest in tree_hashes(original).items() if name not in spec.project.editable}
    delivered = {name: digest for name, digest in tree_hashes(candidate).items() if name not in spec.project.editable}
    if fixed != delivered:
        raise ValueError(f"{source}: files outside the editable set differ from the task's current files.")
    store.write("hidden-cases.json", [case.model_dump() for case in cases])
    benchmark = BenchmarkConfig.model_validate(config.benchmark.model_dump() | referee.benchmark_overrides)
    if benchmark.engine == "builtin":
        # Timed = checked: bind the referee's timing to its observations (never in the statistics).
        benchmark = benchmark.model_copy(update={"bind_timed_outputs": True})
    # The referee compares exceptions by type, as the behavior oracle does (behavior_io.same).
    evaluator = Evaluator(executor, spec, benchmark, store, seed, exception_identity="type")
    correct = referee_correctness(evaluator, original, candidate, cases, referee, held)
    store.write("correctness.json", correct.model_dump())
    base["checks"] = {"tests": {key: correct.tests.get(key) for key in ("status", "reason", "failure_kind")},
                      "hidden": correct.hidden, "oracle": correct.oracle}
    if correct.verdict is not None:
        return finish(verdict=correct.verdict, decided_by=correct.decided_by, reason=correct.reason)
    timed = [case for case in cases if case.name in correct.usable_hidden]
    cache_file: Path | None = None
    timing_from: str | None = None
    key = {"referee_config_sha256": base["referee_config_sha256"], "referee_version": REFEREE_VERSION,
           "identity": base["identity"]}
    if timing_cache is not None:
        cache_file = timing_cache / spec.name / f"{editable_sha256(candidate, spec.project.editable)}.json"
        hit = _cached_timing(cache_file, key)
        if hit is not None:
            timing, timing_from = hit
    if timing_from is None:
        timing = referee_timing(evaluator, original, candidate, timed, referee)
        if cache_file is not None:
            atomic_json(cache_file, {"key": key, "run": str(run_dir), "timing": timing.model_dump()})
    return finish(**timing.model_dump(), timing_from=timing_from)
