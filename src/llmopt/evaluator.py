from __future__ import annotations

import fcntl
import math
import os
import random
import re
import socket
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal

from llmopt.behavior_io import ExceptionIdentity, counterexample, normal_form, same
from llmopt.behavior_io import stable_seed as stable_seed
from llmopt.domain import is_domain_case
from llmopt.errors import ExecutionError
from llmopt.execution import Executor
from llmopt.models import (
    BenchmarkConfig,
    CaseMeasurement,
    CheckFailure,
    CheckResult,
    Constraints,
    Evaluation,
    MeasurementPhase,
    TaskSpec,
    TimingPair,
    WorkloadCase,
)
from llmopt.integrity import BindingReport, compare_bindings
from llmopt.paths import tree_hashes
from llmopt.runtime.program import difference_label
from llmopt.sequential import CaseDecision, case_decision
from llmopt.sequential import overall as sequential_overall
from llmopt.sequential import thresholds as sequential_thresholds
from llmopt.statistics import summarize
from llmopt.storage import RunStore, canonical_json


def first_call_seconds(response: dict[str, Any]) -> float | None:
    """The first call's duration from a builtin-timer response (its 1-loop calibration batch)."""
    calibration = response.get("calibration")
    if not isinstance(calibration, list) or not calibration or not isinstance(calibration[0], dict):
        return None
    first = calibration[0]
    seconds = first.get("seconds")
    if first.get("loops") != 1 or isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return None
    return float(seconds) if math.isfinite(seconds) and seconds > 0 else None


@contextmanager
def measurement_lock() -> Iterator[None]:
    # One measuring run per host. The host name is part of the file name because the temporary
    # directory can be shared between hosts (a TMPDIR on network storage, exported into batch jobs
    # on several nodes), and a lock there would stop runs on other nodes from measuring.
    host = re.sub(r"[^A-Za-z0-9_.-]", "_", socket.gethostname()) or "host"
    path = Path(tempfile.gettempdir()) / f"llmopt-measure-{os.getuid()}-{host}.lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "a") as handle:
            descriptor = -1
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ExecutionError("Another LLMOpt run is measuring on this host.") from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        if descriptor >= 0:
            os.close(descriptor)


class Evaluator:
    def __init__(
        self, executor: Executor, task: TaskSpec, config: BenchmarkConfig,
        store: RunStore, seed: int, *, exception_identity: ExceptionIdentity = "message",
    ) -> None:
        self.executor, self.task, self.config, self.store, self.seed = executor, task, config, store, seed
        # What ``check`` compares (behavior_io.same): "message" (v1) or "type" (v2, the oracle's).
        self.exception_identity: ExceptionIdentity = exception_identity
        # Binding reports of this evaluator's bound (validation) measurements, in order.
        self.binding_reports: list[BindingReport] = []

    def observe(self, project: Path, cases: list[WorkloadCase]) -> dict[str, Any]:
        observations: dict[str, Any] = {}
        for case in cases:
            response = self.executor.run(project, "observe", {"case": case.model_dump()})
            if "observation" not in response:
                raise ExecutionError(f"Worker omitted the observation for {case.name}.")
            try:
                canonical_json(response["observation"])
            except (TypeError, ValueError) as exc:
                raise ExecutionError(f"Worker returned an invalid observation for {case.name}.") from exc
            observations[case.name] = response["observation"]
        return observations

    def check(
        self,
        project: Path,
        cases: list[WorkloadCase],
        expected: dict[str, Any] | None,
        *,
        require_determinism: bool = False,
        include_failure_evidence: bool = False,
    ) -> CheckResult:
        if include_failure_evidence:
            search_cases = {
                case.name: canonical_json(case.model_dump())
                for case in self.task.workload.search + self.task.workload.probes
            }
            # Inputs generated from the domain are search-side too; validation cases never are.
            domain = self.task.workload.domain
            if any(
                search_cases.get(case.name) != canonical_json(case.model_dump())
                and not is_domain_case(domain, case)
                for case in cases
            ):
                raise ValueError(
                    "Failure feedback is restricted to declared search workloads, probes and generated inputs."
                )
        before = tree_hashes(project)
        tests = self.executor.run(
            project, "checks", {"command": self.task.checks.command},
            timeout=self.task.checks.timeout_seconds,
        )
        if not isinstance(tests.get("passed"), bool):
            raise ExecutionError("Worker returned an invalid test verdict; expected a boolean.")
        if not tests["passed"]:
            stdout, stderr = str(tests.get("stdout", "")), str(tests.get("stderr", ""))
            return CheckResult(
                passed=False,
                reason=f"Existing tests failed. {(stderr or stdout)[-2000:]}",
                failure=CheckFailure(
                    kind="tests", stdout=stdout[-2000:], stderr=stderr[-2000:],
                    stdout_truncated=len(stdout) > 2000, stderr_truncated=len(stderr) > 2000,
                ) if include_failure_evidence else None,
            )
        observations = self.observe(project, cases)
        if require_determinism:
            repeated = self.observe(project, cases)
            if canonical_json(repeated) != canonical_json(observations):
                return CheckResult(
                    passed=False, reason="Original observations are not deterministic.",
                    failure=CheckFailure(kind="nondeterminism") if include_failure_evidence else None,
                )
        if tree_hashes(project) != before:
            return CheckResult(
                passed=False, reason="Execution modified the project snapshot.",
                failure=CheckFailure(kind="snapshot_changed") if include_failure_evidence else None,
            )
        if expected is not None:
            mismatches = [
                case.name for case in cases
                if not same(expected[case.name], observations[case.name], self.exception_identity)
            ]
            if mismatches:
                labelled = []
                for name in mismatches:
                    # Whole programs: say what differs, e.g. a whitespace-only stdout difference.
                    label = difference_label(expected[name], observations[name])
                    labelled.append(f"{name} ({label})" if label else name)
                return CheckResult(
                    passed=False, reason=f"Behavior differs on: {', '.join(labelled)}.",
                    observations=observations,
                    failure=CheckFailure(
                        kind="behavior", total_mismatches=len(mismatches),
                        counterexamples=[
                            counterexample(case, normal_form(expected[case.name], self.exception_identity),
                                           normal_form(observations[case.name], self.exception_identity))
                            for case in cases if case.name in mismatches[:3]
                        ],
                    ) if include_failure_evidence else None,
                )
        return CheckResult(passed=True, reason="Existing tests and workload observations passed.",
                           observations=observations)

    def _timed_pair(
        self, original: Path, candidate: Path, case: WorkloadCase, pair_order: Literal["AB", "BA"],
        pair_index: int, *, phase: MeasurementPhase, artifact_prefix: str,
        bindings: dict[str, list[dict[str, Any]]] | None,
    ) -> TimingPair:
        durations: dict[str, float] = {}
        firsts: dict[str, float | None] = {}
        for variant in pair_order:
            source = original if variant == "A" else candidate
            payload: dict[str, Any] = {"case": case.model_dump(), "phase": phase}
            if bindings is not None:
                payload["bind"] = True
            response = self.executor.run(source, "bench", payload)
            value = response.get("seconds")
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ExecutionError("Worker returned an invalid timing; expected a number.")
            try:
                seconds = float(value)
            except OverflowError as exc:
                raise ExecutionError("Worker timing exceeds the supported numeric range.") from exc
            if not math.isfinite(seconds) or seconds <= 0:
                raise ExecutionError("Worker returned a non-positive or non-finite timing.")
            durations[variant] = seconds
            firsts[variant] = first_call_seconds(response)
            if bindings is not None:
                _record_binding(bindings, variant, response)
            self.store.event(
                "measurement", phase=phase, case=case.name, pair=pair_index,
                variant=variant, seconds=seconds, artifact=response.get("artifact"),
                artifact_prefix=artifact_prefix,
            )
        return TimingPair(
            original=durations["A"], candidate=durations["B"], order=pair_order,
            original_first=firsts["A"], candidate_first=firsts["B"],
        )

    def _binding_reference(self, original: Path, case: WorkloadCase) -> Any:
        """One reference observation of the original for binding; None on a harness failure."""
        try:
            response = self.executor.run(original, "observe", {"case": case.model_dump()})
        except ExecutionError:
            return None
        return response.get("observation") if isinstance(response, dict) else None

    def measure(
        self,
        original: Path,
        candidate: Path,
        cases: list[WorkloadCase],
        constraints: Constraints,
        *,
        phase: MeasurementPhase,
        artifact_prefix: str,
        search_remeasurement: bool = False,
        guardrail_only: bool = False,
        pairs: int | None = None,
        sequential: bool | None = None,
    ) -> Evaluation:
        """Time ``candidate`` against ``original`` on ``cases``.

        ``pairs`` overrides the configured timed pairs per case for this call; the optimizer
        uses it to split a per-candidate search budget across inputs. ``sequential``
        overrides ``benchmark.sequential`` for this call (False: callers that need every
        pair, such as a size ladder). Sequential timing stops a case early only toward a
        failure (futility); a pass always comes from every planned pair. With ``benchmark.bind_timed_outputs``, validation
        measurements bind timed results to a reference observation (see integrity.py).
        """
        if phase not in {"search", "validation"}:
            raise ValueError("Unknown measurement phase.")
        if pairs is not None and (pairs < 3 or search_remeasurement):
            raise ValueError("A pairs override needs at least 3 pairs and no search remeasurement.")
        if not cases:
            raise ValueError("At least one workload case is required.")
        if search_remeasurement and (phase != "search" or not self.config.search_remeasurement_pairs):
            raise ValueError("Search remeasurement requires an enabled budget and the search phase.")
        original_hashes, candidate_hashes = tree_hashes(original), tree_hashes(candidate)
        if pairs is None:
            pairs = self.config.search_pairs if phase == "search" else self.config.validation_pairs
        if search_remeasurement:
            pairs = self.config.search_remeasurement_pairs
        use_sequential = self.config.sequential if sequential is None else sequential
        min_pairs = min(self.config.sequential_min_pairs, pairs)
        # Search is never bound, so nothing about binding can reach the model.
        bind = phase == "validation" and self.config.bind_timed_outputs
        measurements: list[CaseMeasurement] = []
        seed = stable_seed(self.seed, phase, artifact_prefix)
        batch_record: dict[str, Any] = {
            "phase": phase, "pairs_per_case": pairs, "seed": seed,
            "search_remeasurement": search_remeasurement,
            "guardrail_only": guardrail_only,
        }
        if use_sequential:
            batch_record["sequential"] = {
                "min_pairs": min_pairs, "alpha_per_direction": self.config.sequential_alpha,
            }
        if bind:
            batch_record["bind"] = True
        self.store.write(f"{artifact_prefix}/batch.json", batch_record)
        orders: list[list[Literal["AB", "BA"]]] = []
        decisions: list[CaseDecision | None] = []
        bindings: dict[str, dict[str, list[dict[str, Any]]]] = {}
        references: dict[str, Any] = {}
        pass_log, low_log = sequential_thresholds(constraints, guardrail_only=guardrail_only)
        alpha = self.config.sequential_alpha / len(cases)
        # With a slowdown floor, a guardrail breach must also be material (v1), which the
        # sequential test does not see: such breaches are left to the fixed design.
        allow_low = not (guardrail_only and constraints.min_case_slowdown_seconds)
        with measurement_lock():
            rng = random.Random(seed)
            for case in cases:
                pair_orders: list[Literal["AB", "BA"]] = ["AB", "BA"]
                if use_sequential:
                    # Balanced blocks, so a run stopped early keeps the two orders even.
                    order: list[Literal["AB", "BA"]] = []
                    for _ in range(pairs // 2):
                        block = list(pair_orders)
                        rng.shuffle(block)
                        order += block
                    if pairs % 2:
                        order.append(rng.choice(pair_orders))
                else:
                    order = pair_orders * (pairs // 2)
                    if pairs % 2:
                        order.append(rng.choice(pair_orders))
                    rng.shuffle(order)
                orders.append(order)
                case_bindings: dict[str, list[dict[str, Any]]] | None = None
                if bind:
                    references[case.name] = self._binding_reference(original, case)
                    case_bindings = bindings.setdefault(case.name, {"A": [], "B": []})
                timing_pairs = []
                decision: CaseDecision | None = None
                for pair_index, pair_order in enumerate(order):
                    timing_pairs.append(self._timed_pair(
                        original, candidate, case, pair_order, pair_index, phase=phase,
                        artifact_prefix=artifact_prefix, bindings=case_bindings,
                    ))
                    if use_sequential and min_pairs <= len(timing_pairs) < len(order):
                        # Futility only: a "pass" is decided on every planned pair (sequential.py).
                        decision = case_decision(
                            [math.log(item.original / item.candidate) for item in timing_pairs],
                            pass_log=pass_log, low_log=low_log, alpha=alpha, allow_low=allow_low,
                            allow_pass=False,
                        )
                        if decision is not None:
                            break
                decisions.append(decision)
                original_memory: list[int] = []
                candidate_memory: list[int] = []
                for _ in range(self.config.memory_repeats):
                    sides = ["A", "B"]
                    rng.shuffle(sides)
                    for variant in sides:
                        source = original if variant == "A" else candidate
                        payload: dict[str, Any] = {"case": case.model_dump()}
                        if bind:
                            payload["bind"] = True
                        measured = self.executor.run(source, "memory", payload)
                        peak = measured.get("peak_rss_bytes")
                        if isinstance(peak, bool) or not isinstance(peak, int) or peak <= 0:
                            raise ExecutionError("Invalid peak RSS measurement.")
                        (original_memory if variant == "A" else candidate_memory).append(peak)
                        if case_bindings is not None:
                            _record_binding(case_bindings, variant, measured)
                measurements.append(CaseMeasurement(
                    name=case.name, weight=case.weight, pairs=timing_pairs,
                    original_memory=original_memory, candidate_memory=candidate_memory,
                ))
                self.store.write(
                    f"{artifact_prefix}/measurements.json", [item.model_dump() for item in measurements],
                )
            verdict = None
            if use_sequential:
                verdict = sequential_overall(decisions, guardrail_only=guardrail_only)
                early = verdict is not None and any(
                    len(item.pairs) < len(order) for item, order in zip(measurements, orders, strict=True))
                if verdict is not None:
                    trial = summarize(
                        measurements, self.config, constraints, seed=seed, phase=phase,
                        guardrail_only=guardrail_only, sequential=verdict,
                    )
                    if trial.verdict != verdict:
                        verdict = None
                if verdict is None and any(
                        len(item.pairs) < len(order) for item, order in zip(measurements, orders, strict=True)):
                    # Undecided overall: finish every case to the configured pairs, so the
                    # fixed design decides on exactly the data it would have had.
                    early = False
                    for index, (case, order) in enumerate(zip(cases, orders, strict=True)):
                        extended = list(measurements[index].pairs)
                        for pair_index in range(len(extended), len(order)):
                            extended.append(self._timed_pair(
                                original, candidate, case, order[pair_index], pair_index, phase=phase,
                                artifact_prefix=artifact_prefix, bindings=bindings.get(case.name),
                            ))
                        measurements[index] = measurements[index].model_copy(update={"pairs": extended})
                    self.store.write(
                        f"{artifact_prefix}/measurements.json", [item.model_dump() for item in measurements],
                    )
                self.store.write(f"{artifact_prefix}/sequential.json", {
                    "verdict": verdict, "stopped_early": early, "alpha_per_direction": self.config.sequential_alpha,
                    "alpha_per_test": alpha, "pass_threshold": math.exp(pass_log), "low_threshold": math.exp(low_log),
                    "cases": [
                        {"name": item.name, "decision": decision, "pairs": len(item.pairs), "planned": len(order)}
                        for item, decision, order in zip(measurements, decisions, orders, strict=True)
                    ],
                })
        if tree_hashes(original) != original_hashes or tree_hashes(candidate) != candidate_hashes:
            raise ExecutionError("A benchmark changed the project snapshot.")
        # Options are passed only when set, as before (tests substitute v1's signature).
        options: dict[str, Any] = {}
        if guardrail_only:
            options["guardrail_only"] = True
        if verdict is not None:
            options["sequential"] = verdict
        evaluation = summarize(measurements, self.config, constraints, seed=seed, phase=phase, **options)
        if bind:
            report = BindingReport(phase=phase, artifact_prefix=artifact_prefix, cases=[
                compare_bindings(case.name, references.get(case.name), bindings[case.name]["A"],
                                 bindings[case.name]["B"])
                for case in cases
            ])
            self.binding_reports.append(report)
            self.store.write(f"{artifact_prefix}/binding.json", {
                **report.model_dump(), "divergences": report.divergences, "unbindable": report.unbindable,
                "bound_calls": report.bound_calls, "timed_calls": report.timed_calls,
                "detection": report.detection(),
            })
            if report.divergences:
                evaluation = evaluation.model_copy(update={
                    "eligible": False, "verdict": "fail", "reasons": [*evaluation.reasons, *report.reasons()],
                })
        self.store.write(f"{artifact_prefix}/evaluation.json", evaluation.model_dump())
        return evaluation


def _record_binding(bindings: dict[str, list[dict[str, Any]]], variant: str, response: dict[str, Any]) -> None:
    """Keep a worker's binding record; a missing or malformed one is recorded as such."""
    record = response.get("binding")
    bindings[variant].append(dict(record) if isinstance(record, dict) else {"status": "missing"})
