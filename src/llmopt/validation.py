"""Final validation: what happens to the search's candidates after the model calls are spent.

The stage order, in one place:

1. **Lock.** v1 locks the candidate with the highest search lower bound. v2 (``behavior.enabled``)
   tries the eligible candidates in that order and locks the first one that passes the fresh
   behavior stage; the others are recorded as fallbacks. A confirmed behavior difference is a fact
   about the candidate, not a statistical test, so choosing on it leaves timing untouched.
2. **Fresh behavior.** The project's tests and every declared search, validation and discovered
   probe case, compared with the original; v2 adds the validation oracle (a fresh seed and many
   more generated inputs, ``certificate.validation_oracle``).
3. **Timing**, once, on the locked candidate only: fresh paired timing on the declared cases,
   then the guardrails on the discovered probes.
4. **Certificate** (v2 ``[certificate]``), which records the evidence above and adds integrity.

Timing and the certificate run once, never again after a refusal. Nothing here reaches the model.
"""
from __future__ import annotations

import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from llmopt.budget import Deadline
from llmopt.certificate import build_certificate, validation_oracle
from llmopt.errors import ExecutionError
from llmopt.evaluator import Evaluator, stable_seed
from llmopt.models import (
    CandidateResult, CheckResult, Evaluation, FallbackTry, RunConfig, RunStatus, ScalingVerdict, TaskSpec,
    WorkloadCase,
)
from llmopt.oracle import BehaviorEvidence, BehaviorOracle, Source
from llmopt.paths import tree_hashes
from llmopt.scaling import check_scaling, scale_points
from llmopt.search import ranked
from llmopt.storage import RunStore

if TYPE_CHECKING:
    from llmopt.contract import BehaviorContract
    from llmopt.heldout import HeldOut

Outcome = tuple[RunStatus, str, str | None]  # status, reason, accepted candidate


@dataclass(frozen=True)
class V2Run:
    """The v2 engines of one run, built once before call 1 (all empty in v1).

    ``heldout``: the referee's reservation, which every generated input avoids. ``search_oracle``:
    compares candidates on generated inputs (``behavior.enabled``) and confirms the counterexamples
    the model sees (any v2 setting). ``contract`` and ``advice``: the briefing (search.guidance).
    """

    heldout: HeldOut | None = None
    search_oracle: BehaviorOracle | None = None
    contract: BehaviorContract | None = None
    advice: dict[str, Any] | None = None
    # Argument digests of screened probe inputs (heldout.screen's cache).
    heldout_digests: dict[str, str | None] = field(default_factory=dict)


@contextmanager
def locked(*roots: Path, during: str) -> Iterator[None]:
    """Run the block and then require every root's source tree unchanged (an early return from
    the block is checked too; an exception propagates unchecked)."""
    before = [tree_hashes(root) for root in roots]
    yield
    if [tree_hashes(root) for root in roots] != before:
        raise ExecutionError(f"Source snapshot changed during {during}.")


V1_RULE = "maximum search speedup lower bound; fewer changed lines break ties"
V2_RULE = ("maximum search speedup lower bound among the candidates that pass fresh behavior checks; "
           "fewer changed lines break ties")


class FinalValidation:
    """Stages 1-4 of the module docstring for one run. Its attributes are the run's outcome
    record (``RunResult``) and stay readable after an exception."""

    def __init__(
        self, task: TaskSpec, config: RunConfig, store: RunStore, evaluator: Evaluator, original: Path,
        deadline: Deadline, v2: V2Run, warnings: list[str],
    ) -> None:
        self.task, self.config, self.store, self.evaluator = task, config, store, evaluator
        self.original, self.deadline, self.v2, self.warnings = original, deadline, v2, warnings
        self.selected: CandidateResult | None = None
        self.validation: Evaluation | None = None
        self.probe_validation: Evaluation | None = None
        self.scaling: ScalingVerdict | None = None
        self.certificate: dict[str, Any] | None = None
        self.fallbacks: list[FallbackTry] = []
        self._scaling_cases: list[WorkloadCase] = []

    def _root(self, candidate: CandidateResult) -> Path:
        return self.store.root / "candidates" / candidate.candidate_id / "project"

    def _lock(self, candidate: CandidateResult, **record: Any) -> None:
        self.selected = candidate
        self.store.write("selection.json", {
            "candidate": candidate.candidate_id, "source_hashes": tree_hashes(self._root(candidate)),
            "patch_sha256": candidate.patch.sha256 if candidate.patch else None, **record,
        })
        self.store.event("selection.locked", candidate=candidate.candidate_id)

    def validate_selected(self, history: list[CandidateResult]) -> Outcome:
        order = ranked(history)
        if not order:
            self.store.write("selection.json", {"candidate": None, "reason": "No eligible search candidate."})
            return "unchanged", "No candidate passed the search checks and performance guardrails.", None
        fallback = self.config.behavior.enabled
        if not fallback:  # v1: one try, locked before its fresh checks
            self._lock(order[0], rule=V1_RULE)
        spec = self.task.workload
        discovered = {probe.case.name: probe.case for candidate in history for probe in candidate.probes
                      if probe.status != "invalid_input"}
        probe_cases = [discovered[name] for name in sorted(discovered)]
        self.store.write("validation/probe-cases.json", [case.model_dump() for case in probe_cases])
        cases = spec.search + spec.validation
        check_cases = cases + probe_cases
        expected = self.evaluator.check(self.original, check_cases, None, require_determinism=True)
        if not expected.passed:
            raise ExecutionError(f"Original failed final checks: {expected.reason}")
        oracle: tuple[BehaviorOracle, tuple[Source, ...]] | None = None
        if fallback:
            # Fresh inputs from a seed search never used, many more of them; one oracle (and one set
            # of original observations) for every candidate tried.
            oracle = validation_oracle(
                self.evaluator, self.original, self.config.behavior,
                seed=stable_seed(self.config.search.seed, "behavior-validation"), heldout=self.v2.heldout,
            )
        refusals: list[FallbackTry] = []
        evidence: BehaviorEvidence | None = None
        for candidate in order if fallback else order[:1]:
            suffix = f"-{candidate.candidate_id}" if fallback else ""
            refused, evidence = self._fresh_behavior(self._root(candidate), check_cases, expected, oracle, suffix)
            if refused is None:
                break
            refusals.append(FallbackTry(candidate_id=candidate.candidate_id, reason=refused))
        else:
            if fallback:
                self.selected, self.fallbacks = order[0], refusals  # the search's choice, for the record
                self.store.write("selection.json", {
                    "candidate": None, "rule": V2_RULE, "fallbacks": [item.model_dump() for item in refusals],
                    "reason": "No eligible candidate passed fresh behavior checks.",
                })
            reason = refusals[0].reason
            if len(refusals) > 1:
                reason = f"None of {len(refusals)} eligible candidates passed fresh behavior checks. " + reason
            return "unchanged", reason, None
        if fallback:
            for name in ("checks", "behavior"):  # the locked candidate's evidence under the plain names
                path = self.store.root / "validation" / f"{name}-{candidate.candidate_id}.json"
                if path.exists():
                    path.replace(path.with_name(f"{name}.json"))
            self.fallbacks = refusals
            self._lock(candidate, rule=V2_RULE, fallbacks=[item.model_dump() for item in refusals])
        return self._time_and_certify(candidate, cases, probe_cases, check_cases, evidence)

    def _fresh_behavior(
        self, root: Path, check_cases: list[WorkloadCase], expected: CheckResult,
        oracle: tuple[BehaviorOracle, tuple[Source, ...]] | None, suffix: str,
    ) -> tuple[str | None, BehaviorEvidence | None]:
        """Stage 2 for one candidate: the refusal reason (None: passed) and the oracle's evidence."""
        # The original passed these inputs, so a worker failure here (a timeout, a crash, a memory
        # limit) is the candidate failing final validation.
        try:
            checked = self.evaluator.check(root, check_cases, expected.observations)
        except ExecutionError as exc:
            return f"Selected patch failed during final behavior checks: {str(exc)[:1000]}", None
        self.store.write(f"validation/checks{suffix}.json", checked.model_dump())
        if not checked.passed:
            return f"Selected patch failed independent behavior checks: {checked.reason}", None
        if oracle is None:
            return None, None
        validation, sources = oracle
        evidence = validation.compare(root, *sources, artifact=f"validation/behavior{suffix}.json")
        if evidence.verdict == "different":
            return f"Selected patch failed fresh behavior checks on generated inputs: {evidence.reason}", evidence
        if evidence.verdict != "same":
            return f"Fresh behavior checks on generated inputs were incomplete: {evidence.reason}", evidence
        return None, evidence

    def _time_and_certify(
        self, candidate: CandidateResult, cases: list[WorkloadCase], probe_cases: list[WorkloadCase],
        check_cases: list[WorkloadCase], evidence: BehaviorEvidence | None,
    ) -> Outcome:
        """Stages 3 and 4, once, on the locked candidate."""
        spec, root, original = self.task, self._root(candidate), self.original
        self._scaling_cases = check_cases
        with locked(original, root, during="final validation"):
            try:
                self.validation = self.evaluator.measure(
                    original, root, cases, spec.constraints, phase="validation", artifact_prefix="validation",
                )
            except ExecutionError as exc:
                return "unchanged", f"Selected patch failed during final measurement: {str(exc)[:1000]}", None
            # Before the guardrails decide, so a rejected patch still reports how it behaved across
            # sizes. Probe measurements refresh this below.
            self._check_scaling()
        if not self.validation.eligible:
            if self.validation.verdict == "inconclusive":
                return "unchanged", "Fresh validation was inconclusive; the original code is retained.", None
            return "unchanged", "Selected patch failed fresh performance or memory guardrails.", None
        if probe_cases:
            with locked(original, root, during="final probe validation"):
                try:
                    self.probe_validation = self.evaluator.measure(
                        original, root, probe_cases, spec.constraints,
                        phase="validation", artifact_prefix="validation/probes", guardrail_only=True,
                    )
                except ExecutionError as exc:
                    return "unchanged", f"Selected patch failed during final probe measurement: {str(exc)[:1000]}", None
                self._check_scaling()
            if not self.probe_validation.eligible:
                return "unchanged", "Selected patch did not pass fresh guardrails on discovered probes.", None
        if self.config.certificate.mode != "off":
            with locked(original, root, during="the certificate"):
                refused = self._certify(root, cases, probe_cases, evidence)
            if refused is not None:
                return "unchanged", refused, None
        patch = (self.store.root / "candidates" / candidate.candidate_id / "patch.diff").read_bytes().decode("utf-8")
        self.store.text("accepted.patch", patch)
        return "improved", "Selected patch passed behavior checks and fresh performance/memory guardrails.", \
            candidate.candidate_id

    def _certify(
        self, root: Path, cases: list[WorkloadCase], probe_cases: list[WorkloadCase],
        oracle_evidence: BehaviorEvidence | None,
    ) -> str | None:
        """v2 certificate for the locked candidate; a rejection reason only when gating a refutation.

        It records final validation's tests and oracle evidence (no second run) and adds the
        integrity part. Report mode never changes the outcome; an incomplete certificate never
        does. Harness compute only: nothing here reaches the model.
        """
        config = self.config.certificate
        measured = [case.name for case in cases + probe_cases]
        try:
            certificate = build_certificate(
                self.evaluator, self.original, root, config, oracle_evidence=oracle_evidence,
                integrity_cases=cases, binding_reports=list(self.evaluator.binding_reports),
                bind_cases=measured if self.config.benchmark.bind_timed_outputs else None,
                tests_passed=True, max_seconds=max(0.0, self.deadline.ends - self.deadline.clock()),
                artifact="validation/certificate.json",
            )
        except Exception as exc:  # building it failed outright: incomplete, never a changed outcome
            self.store.text("certificate-error.log", traceback.format_exc())
            self.certificate = {"mode": config.mode, "verdict": "incomplete", "refuted_by": [],
                                "summary": "certificate unavailable", "parts": {},
                                "reasons": [f"harness error ({type(exc).__name__}): {str(exc)[:400]}"]}
            self.warnings.append("The certificate could not be built; see certificate-error.log.")
            self.store.event("certificate.issued", verdict="incomplete", refuted_by=[], mode=config.mode)
            return None
        self.certificate = {"mode": config.mode, **certificate.brief("validation/certificate.json")}
        self.store.event(
            "certificate.issued", verdict=certificate.verdict, refuted_by=certificate.refuted_by,
            summary=certificate.summary, mode=config.mode,
        )
        if config.mode == "gate" and certificate.verdict == "refuted":
            detail = next((reason for reason in certificate.reasons
                           if reason.split(":", 1)[0] in certificate.refuted_by), "")
            return (f"The certificate refuted the selected patch ({', '.join(certificate.refuted_by)}): "
                    f"{detail}")[:4000]
        return None

    def _check_scaling(self) -> None:
        """Describe how the locked candidate's speedup behaves across input sizes.

        Advisory only: this never decides acceptance, and it runs before the guardrails do, so a
        rejected patch still reports what the sizes showed. Called again once probes are measured,
        replacing the earlier verdict with one computed over more sizes.
        """
        scale = self.task.workload.scale_dimension
        if scale is None or self.validation is None:
            return
        summaries = list(self.validation.cases)
        if self.probe_validation is not None:
            summaries += list(self.probe_validation.cases)
        points, excluded = scale_points(self._scaling_cases, summaries, scale)
        constraints = self.task.constraints
        self.scaling = check_scaling(
            points, min_speedup=constraints.min_speedup,
            max_case_slowdown=constraints.max_case_slowdown, excluded=excluded,
        )
        self.store.write("validation/scaling.json", self.scaling.model_dump())
        self.store.event(
            "scaling.checked", dimension=scale, status=self.scaling.status,
            sizes=self.scaling.sizes,
        )
