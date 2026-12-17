from __future__ import annotations

import importlib.metadata
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from llmopt import __version__
from llmopt.budget import Deadline
from llmopt.config import LoadedTask
from llmopt.context import ContextBuilder
from llmopt.context_factory import create_context_builder
from llmopt.errors import BudgetExceeded, ConfigurationError, ExecutionError, PatchError, LLMOptError
from llmopt.evaluator import Evaluator, stable_seed
from llmopt.execution import Executor, WorkerExecutor
from llmopt.models import (
    CandidateResult, CheckFailure, CheckResult, Counterexample, ModelReply, ProbeResult, Proposal, RunConfig,
    RunResult, RunStatus, WorkloadCase,
)
from llmopt.oracle import BehaviorEvidence, BehaviorOracle, Cases, Directed, Extended, Generated, Source
from llmopt.optimization_examples import retrieve_examples
from llmopt.patches import apply_proposal
from llmopt.paths import file_hash, snapshot_project, tree_hashes
from llmopt.providers.base import Provider, messages
from llmopt.providers.chat import ChatCompletionsProvider
from llmopt.providers.replay import ReplayProvider
from llmopt.domain_probes import choose_domain_probe
from llmopt.probes import choose_probe
from llmopt.provenance import host_record
from llmopt.reporting import render_report
from llmopt.repetition import (
    implementation_key, invalid_response_key, rejected_proposal_key, response_error_reason,
)
from llmopt.search import DiversePolicy, FeedbackPolicy, IndependentPolicy, SearchPolicy
from llmopt.storage import RunStore, canonical_json
from llmopt.validation import FinalValidation, V2Run, locked

# v2: counterexamples the model sees per rejected candidate. Only confirmed ones (each side
# re-observed alone), only from search-side inputs.
MODEL_COUNTEREXAMPLES = 2


def create_provider(config: RunConfig) -> Provider:
    if config.provider.kind == "chat-completions":
        return ChatCompletionsProvider(config.provider)
    if not config.provider.replay:
        raise ConfigurationError("Set provider.replay or pass --replay for offline proposals.")
    return ReplayProvider(Path(config.provider.replay))



class Optimizer:
    def __init__(
        self,
        task: LoadedTask,
        config: RunConfig,
        output: Path,
        *,
        allow_unsafe_local: bool = False,
        provider: Provider | None = None,
        executor: Executor | None = None,
        context_builder: ContextBuilder | None = None,
        search_policy: SearchPolicy | None = None,
    ) -> None:
        output = output.resolve()
        if output == task.project or task.project in output.parents:
            raise ConfigurationError("Keep run output outside the target project.")
        workload = task.spec.workload
        if config.search.probe_budget and not workload.probes and workload.domain is None:
            raise ConfigurationError(
                "A positive probe_budget requires a declared workload.probes pool or a [workload.domain]."
            )
        if config.behavior.enabled and workload.domain is None:
            raise ConfigurationError("[behavior] generated or directed inputs require a [workload.domain].")
        self.task, self.config = task, config
        # A per-candidate search budget, split evenly over the declared search cases and the
        # probe slots. Leftover pairs (budget not divisible by slots) are not spent.
        self.pairs_per_search_input: int | None = None
        if config.benchmark.search_pair_budget:
            slots = len(workload.search) + config.search.probe_budget
            per_input = config.benchmark.search_pair_budget // slots
            if per_input < 3:
                raise ConfigurationError(
                    f"search_pair_budget {config.benchmark.search_pair_budget} leaves {per_input} timed pairs "
                    f"for each of {slots} search inputs and probe slots; at least 3 are needed."
                )
            self.pairs_per_search_input = per_input
        # Validate configured builders before creating run artifacts or starting workers.
        self.context_builder = (
            context_builder if context_builder is not None else create_context_builder(config.search)
        )
        self.store = RunStore(output)
        self.deadline = Deadline(config.search.max_run_seconds)
        self.allow_unsafe_local = allow_unsafe_local
        self.provider = provider
        self.executor = executor
        self.results: list[CandidateResult] = []
        self.warnings: list[str] = []
        self.proposals: dict[str, Proposal] = {}
        self.model_replies: list[ModelReply] = []
        self.provider_calls = 0
        if search_policy is None:
            search_policy = (
                FeedbackPolicy(guided=config.search.guidance != "off") if config.search.mode == "feedback"
                else DiversePolicy() if config.search.mode == "diverse" else IndependentPolicy()
            )
        self.policy = search_policy
        self._uses_feedback = type(self.policy) in (FeedbackPolicy, DiversePolicy)
        self._invalid_responses: dict[str, CandidateResult] = {}
        self._rejected_proposals: dict[str, CandidateResult] = {}
        self._implementations: dict[str, str] = {}
        # The v2 engines, built once before call 1 (validation.V2Run; empty in v1).
        self.v2 = V2Run()
        # Final validation (validation.py): its record of the locked candidate, once search ends.
        self.final: FinalValidation | None = None

    def run(self) -> RunResult:
        status: RunStatus = "error"
        reason = "Run did not complete."
        accepted: str | None = None
        try:
            self.store.event("run.started", task=self.task.spec.name)
            self.store.write("task.json", self.task.spec.model_dump())
            self.store.write("config.json", self.config.model_dump())
            adapter_snapshot = self.store.root / "workload-adapter.py"
            adapter_snapshot.write_bytes(self.task.adapter.read_bytes())
            self.store.write("host.json", {
                "llmopt_version": __version__, "python": sys.version, "platform": platform.platform(),
                "dependencies": {
                    name: importlib.metadata.version(name) for name in ("pydantic", "httpx")
                },
                "adapter_sha256": file_hash(adapter_snapshot),
                "task_manifest_sha256": file_hash(self.task.manifest),
                **host_record(),
            })
            status, reason, accepted = self._run()
        except KeyboardInterrupt:
            status, reason = "interrupted", "Interrupted. Original code retained."
        except BudgetExceeded as exc:
            status, reason = "unchanged", str(exc)
        except (LLMOptError, OSError, ValidationError) as exc:
            status, reason = "error", str(exc)
        except Exception:
            self.store.text("unexpected-error.log", traceback.format_exc())
            reason = "Unexpected internal error; see unexpected-error.log. Original code retained."
            raise
        finally:
            if self.provider:
                try:
                    self.provider.close()
                except Exception:
                    self.warnings.append("Provider cleanup failed after the run.")
            result = self._finish(status, reason, accepted)
        return result

    def _run(self) -> tuple[RunStatus, str, str | None]:
        spec = self.task.spec
        original = self.store.root / "original"
        manifest = snapshot_project(self.task.project, original, spec.project)
        self.store.write("source-manifest.json", manifest)
        adapter_snapshot = self.store.root / "workload-adapter.py"
        if self.executor is None:
            self.executor = WorkerExecutor(
                self.config.execution, self.config.benchmark, self.store, adapter_snapshot,
                spec.project.import_roots, self.deadline, allow_unsafe_local=self.allow_unsafe_local,
            )
        if self.provider is None:
            self.provider = create_provider(self.config)
        describe = getattr(self.provider, "describe", None)
        if callable(describe):
            self.store.write("model-server.json", describe())
        if self.config.execution.backend == "local":
            self.warnings.append(
                "UNSAFE LOCAL MODE: resource limits and process cleanup are not a security sandbox. "
                "Network access and access to the host filesystem are not prevented."
            )
        if self.config.provider.kind == "replay":
            self.warnings.append(
                "Offline replay uses manually supplied patches. It tests the pipeline, not LLM capability."
            )
        environment = self.executor.run(original, "environment", {})
        if isinstance(self.executor, WorkerExecutor):
            environment["docker_image_id"] = self.executor.image_id
            # Backend-neutral record of the runner image (Docker image ID or SIF sha256).
            environment["execution_backend"] = self.config.execution.backend
            environment["container_image_id"] = self.executor.image_id
        self.store.write("worker-environment.json", environment)
        # v2 compares exceptions by type in every check, as its oracle does (behavior_io.same).
        evaluator = Evaluator(self.executor, spec, self.config.benchmark, self.store, self.config.search.seed,
                              exception_identity="type" if self.config.behavior.enabled else "message")
        baseline = evaluator.check(original, spec.workload.search, None, require_determinism=True)
        self.store.write("baseline-checks.json", baseline.model_dump())
        if not baseline.passed:
            raise ExecutionError(f"Original is not a valid baseline: {baseline.reason}")
        self.store.event("baseline.passed")
        profile: dict[str, Any] = {}
        if self.config.search.profile:
            profile = self.executor.run(original, "profile", {"case": spec.workload.search[-1].model_dump()})
            profile = {"hotspots": profile.get("hotspots", [])}
        if tree_hashes(original) != manifest:
            raise ExecutionError("Original snapshot changed during preparation.")
        self.store.write("profile.json", profile)
        self.v2 = self._prepare_v2(evaluator, original, profile)
        context = self.context_builder.build(spec, original, profile)
        if self.config.search.guidance != "off":
            enriched, trims = self._fit_guidance(context, original, [])
            self.warnings.extend(trims)
            self.store.event("guidance.ready", mode=self.config.search.guidance,
                             sections=sorted(set(enriched) - set(context)))
            context = enriched
        self.store.write("context.json", context)
        seen: dict[str, CandidateResult] = {}
        uses_feedback = self._uses_feedback
        consecutive_duplicates = 0
        attempts = 1 if self.config.search.mode == "single" else self.config.search.max_candidates
        for index in range(attempts):
            self.deadline.remaining()
            candidate_id = f"{index + 1:03d}"
            directory = self.store.root / "candidates" / candidate_id
            directory.mkdir()
            candidate_context, feedback = self.policy.request(context, self.results, self.proposals)
            plan = candidate_context.get("search_plan")
            suppress_examples = uses_feedback and (
                bool(self.results) and (
                    self.results[-1].status == "duplicate" or self.results[-1].duplicate_of is not None
                )
                or plan is not None and plan.get("action") == "repair"
            )
            if suppress_examples:
                candidate_context = {
                    key: value for key, value in candidate_context.items() if key != "optimization_examples"
                }
            elif self.config.search.example_limit:
                examples = retrieve_examples(candidate_context, limit=self.config.search.example_limit)
                if examples:
                    candidate_context = {**candidate_context, "optimization_examples": examples}
            request_messages = messages(candidate_context, feedback)
            if len(canonical_json(request_messages)) > self.config.search.max_context_chars and self.results:
                candidate_context = self._refit_guidance(candidate_id, candidate_context, feedback)
                request_messages = messages(candidate_context, feedback)
            if len(canonical_json(request_messages)) > self.config.search.max_context_chars:
                if not self.results:
                    raise ConfigurationError(
                        "Initial model request exceeds max_context_chars, including prompt overhead; "
                        "narrow the context or increase the budget."
                    )
                self.warnings.append("Search stopped because feedback exceeded the context budget.")
                break
            self.store.write(f"candidates/{candidate_id}/messages.json", request_messages)
            result = self._attempt(
                candidate_id, original, evaluator, baseline.observations,
                candidate_context, feedback, seen,
            )
            if plan is not None and (uses_feedback or isinstance(self.policy, DiversePolicy)):
                result = result.model_copy(update={
                    "search_action": plan["action"], "strategy": plan["strategy"],
                    "parent_candidate_id": plan["parent_candidate_id"],
                })
            if result.patch and result.status != "duplicate":
                seen.setdefault(result.patch.sha256, result)
            self.results.append(result)
            self.store.write(f"candidates/{candidate_id}/result.json", result.model_dump())
            self.store.event("candidate.finished", candidate=candidate_id, status=result.status)
            repeated = result.status == "duplicate" or result.duplicate_of is not None
            consecutive_duplicates = consecutive_duplicates + 1 if repeated else 0
            if uses_feedback and consecutive_duplicates >= 2:
                self.warnings.append(
                    "Search stopped after two consecutive repeated proposals or invalid responses; any earlier eligible "
                    "candidate still requires fresh validation."
                )
                self.store.event(
                    "search.stopped", reason="consecutive_repeated_attempts", candidate=candidate_id,
                    consecutive_duplicates=consecutive_duplicates,
                )
                break
        self.final = FinalValidation(spec, self.config, self.store, evaluator, original, self.deadline, self.v2,
                                     self.warnings)
        return self.final.validate_selected(self.results)

    def _prepare_v2(self, evaluator: Evaluator, original: Path, profile: dict[str, Any]) -> V2Run:
        """The v2 engines (validation.V2Run), before call 1: the referee's reservation, the search
        oracle (with ``behavior`` it also prepares its generated inputs) and the guidance."""
        config = self.config
        guided = config.search.guidance != "off"
        heldout = self._reserve_heldout(original)
        oracle: BehaviorOracle | None = None
        if config.behavior.enabled or guided:
            # The search phase confirms only as many counterexamples as the model may see.
            behavior = config.behavior
            oracle = BehaviorOracle(
                evaluator, original, self.task.spec.workload.domain, phase="search", seed=config.search.seed,
                budget_seconds=behavior.budget_seconds, max_size=behavior.max_size, sizes=behavior.sizes,
                max_counterexamples=MODEL_COUNTEREXAMPLES, heldout=heldout, oracle_kinds=True,
            )
            fixed = [source for source in self._behavior_sources() if not isinstance(source, Directed)]
            if config.behavior.enabled and fixed:
                prepared = oracle.prepare(*fixed, artifact="behavior-inputs.json")
                if prepared.get("warning"):
                    self.warnings.append(prepared["warning"])
        contract, advice = self._measure_guidance(original, profile, heldout) if guided else (None, None)
        return V2Run(heldout=heldout, search_oracle=oracle, contract=contract, advice=advice)

    def _reserve_heldout(self, original: Path) -> Any:
        """v2 only: the referee's reservation, so this run's generated inputs avoid it. None (and no
        worker call) when no v2 engine generates inputs. A worker failure leaves this run's inputs
        unscreened, with a warning and ``heldout.json`` saying so; it never changes an outcome."""
        config, workload = self.config, self.task.spec.workload
        v2 = config.search.guidance != "off" or config.behavior.enabled or config.certificate.mode != "off"
        if not v2 or workload.domain is None:
            return None
        from llmopt.heldout import build_heldout

        assert self.executor is not None
        try:
            heldout = build_heldout(self.executor, original, self.task.spec, adapter_sha256=file_hash(self.task.adapter))
        except ExecutionError as exc:
            self.warnings.append(f"Held-out reservation unavailable; generated inputs are unscreened: {str(exc)[:300]}")
            self.store.write("heldout.json", {"available": False, "reason": str(exc)[:1000]})
            return None
        if heldout is not None:
            # A summary only: the run records neither the referee's hidden cases nor their inputs.
            summary = heldout.to_json()
            summary["hidden_cases"] = len(summary["hidden_cases"])
            summary["forced"] = len(summary["forced"])
            self.store.write("heldout.json", summary)
        return heldout

    def _heldout_probe(self, case: WorkloadCase) -> WorkloadCase | None:
        """A generated probe that avoids the referee's reservation (the case itself, a moved one, or None)."""
        assert self.executor is not None and self.v2.heldout is not None
        try:
            screened = self.v2.heldout.screen(self.executor, self.store.root / "original", [case], role="avoid",
                                              cache=self.v2.heldout_digests)
        except ExecutionError:
            return case
        return screened.cases[0] if screened.cases else None

    def _measure_guidance(self, original: Path, profile: dict[str, Any], heldout: Any) -> tuple[Any, dict[str, Any] | None]:
        """v2: measure the original's behavior contract and performance advice before call 1.

        Harness compute only (no model calls), search-side inputs only. A worker failure leaves
        the briefing out with a warning; it never changes how candidates are judged.
        """
        from llmopt import contract as contract_engine
        from llmopt import performance_advisor

        assert self.executor is not None
        search = self.config.search
        mode, budget = search.guidance, search.guidance_seconds
        spec = self.task.spec
        contract: Any = None
        advice: dict[str, Any] | None = None
        try:
            if mode in {"contract", "full"}:
                contract = contract_engine.build_contract(
                    self.executor, original, spec, seed=search.seed, budget_seconds=budget * 2 / 3, heldout=heldout,
                )
                self.store.write("guidance/contract.json", contract.to_json())
            if mode in {"advice", "full"}:
                advice = performance_advisor.advise(
                    self.executor, original, spec, profile, budget_seconds=budget / 3, contract=contract,
                    heldout=heldout,
                )
                self.store.write("guidance/advice.json", advice)
        except (ExecutionError, ValueError) as exc:
            self.warnings.append(f"Guidance unavailable; the first request has no briefing: {str(exc)[:500]}")
        return contract, advice

    def _fit_guidance(
        self, context: dict[str, Any], original: Path, feedback: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], list[str]]:
        """The guidance sections added to ``context``, trimmed (examples, line profile, findings,
        then whole sections) until the request with ``feedback`` fits max_context_chars; and the
        trims made. A refine request carries ``parent_profile`` instead of the original's
        diagnosis (search.py), so only the contract is fitted back into it."""
        from llmopt import contract as contract_engine

        mode = self.config.search.guidance
        if "parent_profile" in context:
            mode = "contract" if mode in {"contract", "full"} else "off"
        bare = {key: value for key, value in context.items() if key not in contract_engine.GUIDANCE_SECTIONS}
        return contract_engine.fit_guidance(
            bare, mode, self.v2.contract, self.v2.advice, original, self.task.spec,
            lambda value: len(canonical_json(messages(value, feedback))), self.config.search.max_context_chars,
        )

    def _refit_guidance(
        self, candidate_id: str, context: dict[str, Any], feedback: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """A later request over max_context_chars: trim the v2 guidance as for the first request
        to make room for the feedback.

        Feedback grows with every call, and with the guidance on the fourth request of a larger
        task can exceed the shared budget (30,000 characters in the local configuration); stopping there would give
        v2 fewer model calls than the baselines. The counterexamples in the feedback already
        carry what the guidance said about the failing behavior.
        """
        if self.config.search.guidance == "off":
            return context
        fitted, trims = self._fit_guidance(context, self.store.root / "original", feedback)
        if trims:
            self.warnings.append(f"Candidate {candidate_id}: {trims[-1]}")
        return fitted

    def _confirmed_failure(
        self, candidate_id: str, candidate: Path, checked: CheckResult, cases: list[WorkloadCase],
    ) -> CheckFailure | None:
        """The failure evidence the model sees for a failed declared or probe check.

        v1: ``checked.failure`` unchanged. v2 (the search oracle exists): the behavior kernel
        re-observes the failing search cases, after the contract's smallest generated inputs,
        each side alone (oracle rule 2). At most ``MODEL_COUNTEREXAMPLES`` confirmed
        counterexamples, each naming the contract facts it breaks, replace the raw first-difference
        excerpts (which stay in checks.json); when nothing is confirmed the model gets none and the
        rejection stands. A candidate that hits a resource limit or times out on those inputs (and
        shows no confirmed difference) failed to execute: ExecutionError, never "behavior differs".
        """
        failure = checked.failure
        oracle = self.v2.search_oracle
        if failure is None or failure.kind != "behavior" or oracle is None:
            return failure
        from llmopt.contract import small_inputs
        from llmopt.judge import oracle_verdict

        named = {item.case_name for item in failure.counterexamples}
        sources = [Cases("failing-search-cases", [case for case in cases if case.name in named] or cases[:1])]
        if self.v2.contract is not None:
            sources.insert(0, Cases("contract-small", small_inputs(self.v2.contract)))
        try:
            evidence = oracle.compare(candidate, *sources, artifact=f"candidates/{candidate_id}/behavior-failing-cases.json")
        except (ExecutionError, ValueError) as exc:  # feedback only: never changes the verdict
            self.warnings.append(f"Candidate {candidate_id}: counterexample confirmation failed: {str(exc)[:300]}")
            return failure.model_copy(update={"counterexamples": []})
        if evidence.verdict != "different" and oracle_verdict(evidence) == "failed-execution":
            raise ExecutionError(f"Behavior checks on search inputs could not complete. {evidence.reason}"[:4000],
                                 kind=evidence.failure_kind)
        return failure.model_copy(update={"counterexamples": self._shown_counterexamples(evidence)})

    def _shown_counterexamples(self, evidence: BehaviorEvidence) -> list[Counterexample]:
        """Search-phase oracle evidence for the model: up to ``MODEL_COUNTEREXAMPLES`` confirmed
        counterexamples (smallest input first), each naming the behavior-contract facts it breaks;
        a later one that breaks the same facts as an earlier one adds nothing and is left out.
        Validation and referee evidence never reach the model."""
        if evidence.phase != "search":
            return []
        from llmopt.contract import annotate_readable, breaks_contract

        contract = self.v2.contract
        shown: list[Counterexample] = []
        stated: set[tuple[str, ...]] = set()
        for item in evidence.counterexamples:
            broken = tuple(breaks_contract(contract, item.expected, item.actual))
            if len(shown) == MODEL_COUNTEREXAMPLES or broken and broken in stated:
                continue
            stated.add(broken)
            readable = annotate_readable(item.readable, contract, item.expected, item.actual)
            shown.append(item.detail.model_copy(update={"readable": readable}))
        return shown

    def _profile_candidate(self, candidate_id: str, root: Path) -> dict[str, Any] | None:
        """An eligible candidate's own profile, for refining it: with the performance advice on
        (search.guidance "advice" or "full") the advisor runs on its code (``parent_profile``,
        budget guidance_seconds/3); DiversePolicy keeps its cProfile hotspots. None otherwise.
        Harness compute only."""
        search = self.config.search
        guided = search.guidance in {"advice", "full"}
        if not guided and not (search.profile and isinstance(self.policy, DiversePolicy)):
            return None
        from llmopt import performance_advisor

        assert self.executor is not None
        spec = self.task.spec
        profile: dict[str, Any] | None = None
        with locked(root, during="profiling"):
            try:
                if search.profile:
                    response = self.executor.run(root, "profile", {"case": spec.workload.search[-1].model_dump()})
                    profile = {"hotspots": response.get("hotspots", [])}
                if guided:
                    advice = performance_advisor.advise(
                        self.executor, root, spec, profile, budget_seconds=search.guidance_seconds / 3,
                        contract=self.v2.contract, heldout=self.v2.heldout,
                    )
                    profile = performance_advisor.parent_profile(
                        advice, root, spec, original_growth=(self.v2.advice or {}).get("growth"),
                        hotspots=(profile or {}).get("hotspots"),
                    )
            except (ExecutionError, ValueError) as exc:
                profile = {"status": "unavailable", "reason": str(exc)[:1000]}
                self.warnings.append(f"Candidate {candidate_id} re-profile unavailable: {str(exc)[:1000]}")
        self.store.write(f"candidates/{candidate_id}/profile.json", profile)
        return None if guided and profile is not None and "status" in profile else profile

    def _attempt(
        self,
        candidate_id: str,
        original: Path,
        evaluator: Evaluator,
        observations: dict[str, Any],
        context: dict[str, Any],
        feedback: list[dict[str, Any]],
        seen: dict[str, CandidateResult],
    ) -> CandidateResult:
        assert self.provider is not None
        reply: ModelReply | None = None
        prefix = f"candidates/{candidate_id}"
        try:
            self.provider_calls += 1
            reply = self.provider.generate(
                context, feedback, timeout=self.deadline.remaining(self.config.provider.timeout_seconds),
            )
            self.model_replies.append(reply)
            self.store.write("model-usage.json", [item.model_dump() for item in self.model_replies])
            self.store.write(f"{prefix}/model-reply.json", reply.model_dump())
            if reply.error:
                return CandidateResult(candidate_id=candidate_id, status="provider_error", reason=reply.error, reply=reply)
        except BudgetExceeded as exc:
            return CandidateResult(candidate_id=candidate_id, status="failed_execution", reason=str(exc), reply=reply)
        except LLMOptError as exc:
            return CandidateResult(candidate_id=candidate_id, status="provider_error", reason=str(exc), reply=reply)
        try:
            proposal = Proposal.model_validate_json(reply.text)
        except ValidationError as exc:
            result = CandidateResult(
                candidate_id=candidate_id, status="invalid_response",
                reason=response_error_reason(exc), reply=reply,
            )
            if self._uses_feedback:
                key = invalid_response_key(reply.text, exc)
                previous = self._invalid_responses.setdefault(key, result)
                if previous is not result:
                    result = result.model_copy(update={
                        "duplicate_of": previous.candidate_id, "duplicate_kind": "response",
                        "reason": f"Repeated invalid response from candidate {previous.candidate_id}. " + result.reason,
                    })
            return result
        self.proposals[candidate_id] = proposal
        self.store.write(f"{prefix}/proposal.json", proposal.model_dump())
        candidate_root = self.store.root / prefix / "project"
        try:
            metrics, diff = apply_proposal(
                proposal, original, candidate_root, self.task.spec.project.editable, self.task.spec.constraints,
                import_paths=self.task.spec.project.import_roots,
            )
        except PatchError as exc:
            result = CandidateResult(candidate_id=candidate_id, status="rejected_patch", reason=str(exc), reply=reply)
            if self._uses_feedback:
                key = rejected_proposal_key(proposal)
                previous = self._rejected_proposals.setdefault(key, result)
                if previous is not result:
                    result = result.model_copy(update={
                        "duplicate_of": previous.candidate_id, "duplicate_kind": "rejected_patch",
                        "reason": f"Repeated rejected proposal from candidate {previous.candidate_id}. " + result.reason,
                    })
            return result
        self.store.text(f"{prefix}/patch.diff", diff)
        if metrics.sha256 in seen:
            previous = seen[metrics.sha256]
            return CandidateResult(
                candidate_id=candidate_id, status="duplicate", duplicate_of=previous.candidate_id,
                duplicate_kind="patch",
                reason=(
                    f"Exact repeat of candidate {previous.candidate_id}. Its original outcome was "
                    f"{previous.status}: {previous.reason[:1500]} "
                    "This duplicate was not checked or timed again. Change the implementation to "
                    "address the original evidence, or try a different bottleneck or approach. "
                    "Changing the rationale alone does not create a new patch."
                ),
                patch=metrics, reply=reply,
            )
        if self._uses_feedback:
            implementation = implementation_key(proposal, original)
            if implementation is None:
                result = CandidateResult(
                    candidate_id=candidate_id, status="rejected_patch", patch=metrics, reply=reply,
                    reason="Only comments or source layout changed; no Python syntax changed to optimize.",
                )
                previous = self._rejected_proposals.setdefault("unchanged_syntax", result)
                if previous is not result:
                    result = result.model_copy(update={
                        "duplicate_of": previous.candidate_id, "duplicate_kind": "syntax",
                    })
                return result
            previous_id = self._implementations.setdefault(implementation, candidate_id)
            if previous_id != candidate_id:
                return CandidateResult(
                    candidate_id=candidate_id, status="duplicate", duplicate_of=previous_id,
                    duplicate_kind="syntax", patch=metrics, reply=reply,
                    reason=(
                        f"Same Python syntax as candidate {previous_id}; only comments or source layout differ. "
                        "This retry was not checked or timed again. Change the implementation using its original feedback."
                    ),
                )
        remeasurements = 0
        probes: list[ProbeResult] = []
        try:
            checked = evaluator.check(
                candidate_root, self.task.spec.workload.search, observations,
                include_failure_evidence=True,
            )
            self.store.write(f"{prefix}/checks.json", checked.model_dump())
            if not checked.passed:
                failure = self._confirmed_failure(candidate_id, candidate_root, checked, self.task.spec.workload.search)
                return CandidateResult(
                    candidate_id=candidate_id, status="failed_checks", reason=checked.reason,
                    patch=metrics, reply=reply, failure=failure,
                )
            if self.config.behavior.enabled:
                assert self.v2.search_oracle is not None
                evidence = self.v2.search_oracle.compare(
                    candidate_root, *self._behavior_sources(), artifact=f"{prefix}/behavior.json",
                )
                rejected = self._behavior_rejection(candidate_id, evidence, metrics, reply)
                if rejected is not None:
                    return rejected
            with locked(original, candidate_root, during="search measurement"):
                evaluation = evaluator.measure(
                    original, candidate_root, self.task.spec.workload.search, self.task.spec.constraints,
                    phase="search", artifact_prefix=prefix, pairs=self.pairs_per_search_input,
                )
            evidence_prefix = prefix
            if evaluation.verdict == "inconclusive" and self.config.benchmark.search_remeasurement_pairs:
                self.deadline.remaining()
                remeasurements = 1
                evidence_prefix = f"{prefix}/remeasurement"
                self.store.event(
                    "candidate.remeasurement", candidate=candidate_id,
                    pairs=self.config.benchmark.search_remeasurement_pairs,
                    initial_reasons=evaluation.reasons,
                )
                with locked(original, candidate_root, during="search remeasurement"):
                    evaluation = evaluator.measure(
                        original, candidate_root, self.task.spec.workload.search, self.task.spec.constraints,
                        phase="search", artifact_prefix=evidence_prefix, search_remeasurement=True,
                    )
            self.store.write(f"{prefix}/measurement-selection.json", {
                "stage": "remeasurement" if remeasurements else "initial",
                "evaluation": f"{evidence_prefix}/evaluation.json",
                "search_remeasurements": remeasurements,
            })
            if evaluation.eligible and self.config.search.probe_budget:
                with locked(original, candidate_root, during="workload probes"):
                    self._run_probes(original, candidate_root, evaluator, candidate_id, probes)
                failed_checks = next((probe for probe in probes if probe.status == "failed_checks"), None)
                if failed_checks is not None:
                    return CandidateResult(
                        candidate_id=candidate_id, status="failed_checks", reason=failed_checks.reason,
                        patch=metrics, reply=reply, failure=failed_checks.failure, probes=probes,
                        search_remeasurements=remeasurements,
                    )
                problems = [probe for probe in probes if probe.status not in {"passed", "invalid_input"}]
                if problems:
                    evaluation = evaluation.model_copy(update={
                        "eligible": False,
                        "verdict": "fail" if any(probe.status == "regression" for probe in problems) else "inconclusive",
                        "reasons": evaluation.reasons + [f"Probe {probe.case.name}: {probe.reason}" for probe in problems],
                    })
            reason = "Eligible for selection." if evaluation.eligible else " ".join(evaluation.reasons)
            if evaluation.verdict == "inconclusive":
                reason = "Timing evidence is inconclusive. " + reason
            profile = self._profile_candidate(candidate_id, candidate_root) if evaluation.eligible else None
            return CandidateResult(
                candidate_id=candidate_id, status="measured", reason=reason, patch=metrics,
                evaluation=evaluation, reply=reply, profile=profile, search_remeasurements=remeasurements, probes=probes,
            )
        except BudgetExceeded as exc:
            return CandidateResult(
                candidate_id=candidate_id, status="failed_execution", reason=str(exc), patch=metrics, reply=reply,
                search_remeasurements=remeasurements,
                probes=probes,
            )
        except (ExecutionError, ValueError) as exc:
            return CandidateResult(
                candidate_id=candidate_id, status="failed_execution", reason=str(exc), patch=metrics, reply=reply,
                search_remeasurements=remeasurements,
                probes=probes,
            )

    def _behavior_sources(self) -> list[Source]:
        behavior = self.config.behavior
        sources: list[Source] = []
        if behavior.generated_inputs:
            sources.append(Generated(behavior.generated_inputs))
        if behavior.directed:
            sources.append(Directed(behavior.directed_seconds))
        if behavior.extended_inputs:
            sources.append(Extended(behavior.extended_inputs))
        return sources

    def _behavior_rejection(
        self, candidate_id: str, evidence: BehaviorEvidence, metrics: Any, reply: ModelReply | None,
    ) -> CandidateResult | None:
        """failed_checks with readable counterexamples for a confirmed difference; failed_execution
        when the comparison is incomplete (a crash or harness limit is never a behavior change)."""
        if evidence.verdict == "different":
            return CandidateResult(
                candidate_id=candidate_id, status="failed_checks", patch=metrics, reply=reply,
                reason=f"Behavior differs from the original on generated inputs. {evidence.reason}",
                failure=CheckFailure(
                    kind="behavior", counterexamples=self._shown_counterexamples(evidence),
                    total_mismatches=max(len(evidence.mismatches), len(evidence.counterexamples)),
                ),
            )
        if evidence.verdict == "incomplete":
            return CandidateResult(
                candidate_id=candidate_id, status="failed_execution", patch=metrics, reply=reply,
                reason=f"Behavior check on generated inputs was incomplete. {evidence.reason}"[:4000],
            )
        return None

    def _run_probes(
        self, original: Path, candidate: Path, evaluator: Evaluator,
        candidate_id: str, probes: list[ProbeResult],
    ) -> None:
        spec = self.task.spec
        history = [probe for result in self.results for probe in result.probes]
        # A declared pool takes precedence; otherwise generate probes from the domain.
        domain = spec.workload.domain if not spec.workload.probes else None
        for _ in range(self.config.search.probe_budget):
            self.deadline.remaining()
            if domain is not None:
                # One seed per run, so every candidate sees the same generated inputs.
                choice = choose_domain_probe(
                    domain, spec.workload.search, probes, history,
                    strategy=self.config.search.probe_strategy, seed=self.config.search.seed,
                    allowed=self._heldout_probe if self.v2.heldout is not None and self.v2.heldout.available else None,
                )
            else:
                choice = choose_probe(
                    spec.workload.search, spec.workload.probes, spec.workload.probe_dimensions, probes, history,
                    strategy=self.config.search.probe_strategy,
                    seed=stable_seed(self.config.search.seed, candidate_id),
                )
            if choice is None:
                break
            case = choice.case
            prefix = f"candidates/{candidate_id}/probes/{case.name}"
            probes.append(ProbeResult(
                case=case, status="inconclusive", reason="Probe did not complete.", selection_reason=choice.reason,
            ))
            self.store.event("probe.started", candidate=candidate_id, case=case.name, reason=choice.reason)
            try:
                try:
                    expected = evaluator.check(original, [case], None, require_determinism=True)
                    self.store.write(f"{prefix}/baseline-checks.json", expected.model_dump())
                    invalid = None if expected.passed else expected.reason
                except ExecutionError as exc:
                    invalid = str(exc)
                if invalid is not None:
                    probes[-1] = ProbeResult(
                        case=case, status="invalid_input", selection_reason=choice.reason,
                        reason=f"The original failed on this input, so it cannot judge the candidate: {invalid[:1000]}",
                    )
                    continue
                checked = evaluator.check(candidate, [case], expected.observations, include_failure_evidence=True)
                self.store.write(f"{prefix}/checks.json", checked.model_dump())
                if not checked.passed:
                    failure = self._confirmed_failure(candidate_id, candidate, checked, [case])
                    probes[-1] = ProbeResult(
                        case=case, status="failed_checks", reason=checked.reason, failure=failure,
                        selection_reason=choice.reason,
                    )
                    break
                evaluation = evaluator.measure(
                    original, candidate, [case], spec.constraints, phase="search",
                    artifact_prefix=prefix, guardrail_only=True, pairs=self.pairs_per_search_input,
                )
                probes[-1] = ProbeResult(
                    case=case, status="passed" if evaluation.eligible else (
                        "regression" if evaluation.verdict == "fail" else "inconclusive"
                    ), reason="Probe guardrails passed." if evaluation.eligible else " ".join(evaluation.reasons),
                    evaluation=evaluation, selection_reason=choice.reason,
                )
            finally:
                self.store.write(f"{prefix}/result.json", probes[-1].model_dump())
                self.store.event("probe.finished", candidate=candidate_id, case=case.name, status=probes[-1].status)

    def _finish(self, status: RunStatus, reason: str, accepted: str | None) -> RunResult:
        replies = self.model_replies
        complete = bool(replies) and all(
            item.input_tokens is not None and item.output_tokens is not None and item.transport_attempts == 1
            for item in replies
        ) and len(replies) == self.provider_calls
        input_tokens = sum(item.input_tokens or 0 for item in replies)
        output_tokens = sum(item.output_tokens or 0 for item in replies)
        provider = self.config.provider
        cost = None
        if provider.kind == "replay":
            cost = 0.0
        elif complete and provider.input_usd_per_million is not None and provider.output_usd_per_million is not None:
            cost = (input_tokens * provider.input_usd_per_million + output_tokens * provider.output_usd_per_million) / 1_000_000
        if any(item.transport_attempts > 1 for item in replies):
            self.warnings.append("Retried provider requests may incur unreported usage; known tokens are a lower bound.")
        # Warn once from the final verdict: _check_scaling can run twice, and it
        # runs before the guardrails decide, so the patch may not be accepted.
        final = self.final
        scaling = final.scaling if final else None
        if scaling is not None and scaling.status == "regression":
            self.warnings.append(
                "The selected patch regresses on at least one measured size; see validation/scaling.json. "
                "Scaling is advisory; the guardrails decided acceptance."
            )
        result = RunResult(
            task=self.task.spec.name, status=status, reason=reason,
            selected_candidate=final.selected.candidate_id if final and final.selected else None,
            accepted_candidate=accepted, candidates=self.results, validation=final.validation if final else None,
            probe_validation=final.probe_validation if final else None, scaling=scaling,
            elapsed_seconds=self.deadline.elapsed, timing_engine=self.config.benchmark.engine,
            input_tokens_known=input_tokens,
            output_tokens_known=output_tokens, token_usage_complete=complete,
            estimated_usd=cost, warnings=self.warnings, certificate=final.certificate if final else None,
            fallbacks=final.fallbacks if final else [],
        )
        if not accepted:
            self.store.text("accepted.patch", "")
        self.store.write("result.json", result.model_dump())
        self.store.text("report.md", render_report(result))
        self.store.event("run.finished", status=status, accepted_candidate=accepted)
        return result
