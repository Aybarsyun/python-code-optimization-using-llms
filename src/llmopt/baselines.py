"""Vanilla-LLM baselines: the same model asked directly, without LLMOpt's behavior harness.

The project's question is whether the pipeline is more useful than simply asking the same model
to optimize the code. Every method here uses the same provider, model, per-call timeout and
maximum output tokens as the pipeline (all come from the run configuration), sees the same task
context (the task description and the editable source files), and makes at most
``MAX_MODEL_CALLS`` model calls per task, the pipeline's own default budget:

- ``coffe-generate`` (B0): COFFE's own prompt; the model writes the function from scratch from
  the task description, never seeing the original code. One call.
- ``zero-shot`` (B1): one call, "optimize this code for speed, preserve behavior", returning the
  pipeline's full-file proposal JSON (parsed identically).
- ``best-of-k`` (B2): ``K`` independent zero-shot calls; the fastest test-passing version.
- ``self-refine`` (B3): ``K`` sequential calls, each told the previous version's test failures or
  timing results; the fastest test-passing version.

Ablation ``guidance="contract"`` (``--guidance contract``; not for coffe-generate, which never sees
the original): before call 1 the method gets the pipeline's behavior contract, measured the same
way (``contract.contract_briefing``: the original on inputs generated with the run seed, the
prover's comparison-only check, ``search.guidance_seconds * 2/3``), as a ``behavior_contract``
section of its request plus the pipeline's contract line in the system prompt. Harness compute
only: model calls, the budget and how candidates are kept do not change, so "B3 + contract" vs
B3 isolates the contract's effect from the rest of the harness. Recorded in ``baseline.json``.

A candidate is kept on the project's existing TESTS only: no differential observations, probes,
fresh validation or confidence bounds. Patches still pass the task's legality guards (editable
files only, the original file hash, valid syntax, file count, size and changed-line limits, no
new third-party imports); the public-signature guard is the harness's API check and is not
applied. Timed methods measure every test-passing candidate against the original with the same
randomized paired timing the pipeline uses on the task's declared search inputs, and deliver the
one with the highest speedup estimate when that estimate exceeds 1.

A run directory has the pipeline's layout (``result.json`` with status improved, unchanged or
error; ``accepted.patch``; ``candidates/NNN/project``), so one referee (llmopt.judge) and one
scoring tool treat every method alike. For a baseline, ``improved`` means the method delivered a
patch, not that anything validated it; the referee decides that on hidden inputs.
"""

from __future__ import annotations

import ast
import importlib.metadata
import json
import platform
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import Field, ValidationError, model_validator

from llmopt import __version__
from llmopt.budget import Deadline
from llmopt.config import LoadedTask
from llmopt.errors import BudgetExceeded, ConfigurationError, ExecutionError, PatchError, LLMOptError
from llmopt.evaluator import Evaluator
from llmopt.execution import Executor, WorkerExecutor
from llmopt.models import (
    CheckFailure, Evaluation, FileEdit, ModelReply, PatchMetrics, Proposal, Record, RunConfig, RunStatus,
)
from llmopt.patches import apply_proposal
from llmopt.paths import contained_path, file_hash, snapshot_project, tree_hashes
from llmopt.provenance import host_record
from llmopt.providers.base import CONTRACT_PROMPT, proposal_schema
from llmopt.providers.chat import ChatCompletionsProvider
from llmopt.providers.replay import ReplayProvider
from llmopt.repetition import response_error_reason
from llmopt.storage import RunStore, canonical_json

BaselineMethod = Literal["coffe-generate", "zero-shot", "best-of-k", "self-refine"]
METHODS: tuple[BaselineMethod, ...] = ("coffe-generate", "zero-shot", "best-of-k", "self-refine")
BaselineGuidance = Literal["off", "contract"]
GUIDANCE: tuple[BaselineGuidance, ...] = ("off", "contract")
# The pipeline's default search budget (search.max_candidates = 4, one model call each).
MAX_MODEL_CALLS = 4
K = 4
MODEL_CALLS: dict[BaselineMethod, int] = {"coffe-generate": 1, "zero-shot": 1, "best-of-k": K, "self-refine": K}
TIMED: frozenset[str] = frozenset({"best-of-k", "self-refine"})
FEEDBACK_CHARS = 2000
# Earlier replies in a self-refine request beyond max_context_chars are cut to this, as the
# pipeline's feedback cuts a previous response (search.py: 3,000 characters).
EARLIER_REPLY_CHARS = 3000

ZERO_SHOT_SYSTEM = """You are an expert Python programmer. Optimize the given code for speed while preserving its behavior.
Return one JSON object conforming to response_schema: a concise rationale and edits. Each edit has exactly
path, original_sha256 (the SHA-256 given for that file) and content (the COMPLETE new contents of the file).
No Markdown fences and no text outside the JSON object."""
ZERO_SHOT_INSTRUCTION = "Optimize this code for speed, preserve behavior."
REFINE_REMINDER = ("Return the complete JSON object again. Every edit replaces the ORIGINAL file: use the "
                   "original_sha256 from the first message and give the file's complete content.")


class MessageProvider(Protocol):
    def complete(
        self, request_messages: list[dict[str, str]], *, timeout: float, structured: bool = True,
    ) -> ModelReply: ...

    def close(self) -> None: ...


def create_message_provider(config: RunConfig) -> MessageProvider:
    if config.provider.kind == "chat-completions":
        return ChatCompletionsProvider(config.provider)
    if not config.provider.replay:
        raise ConfigurationError("Set provider.replay or pass --replay for offline proposals.")
    return ReplayProvider(Path(config.provider.replay))


class CoffePrompt(Record):
    dataset: str
    task_id: str | int
    entry_point: str
    record_sha256: str
    prompt: str
    source_commit: str


def load_coffe_prompt(prompts_file: Path, task: LoadedTask) -> CoffePrompt:
    """COFFE's prompt for this task, matched through the task's provenance.json (never by name)."""
    provenance_file = task.manifest.parent / "provenance.json"
    try:
        provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
        stored = json.loads(prompts_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"coffe-generate needs {provenance_file} and a prompts file: {exc}") from exc
    matches = [
        entry for entry in stored.get("tasks", {}).values()
        if entry.get("dataset") == provenance.get("dataset") and entry.get("task_id") == provenance.get("task_id")
    ]
    if len(matches) != 1:
        raise ConfigurationError(f"No COFFE prompt for {provenance.get('task_id')!r} in {prompts_file}.")
    entry = matches[0]
    if entry.get("record_sha256") != provenance.get("record_sha256"):
        raise ConfigurationError(f"The COFFE record for {provenance.get('task_id')!r} differs from the task's.")
    return CoffePrompt(**entry, source_commit=str(stored.get("commit", "")))


def editable_files(task: LoadedTask, original: Path) -> list[dict[str, str]]:
    files = []
    for name in task.spec.project.editable:
        path = contained_path(original, name, must_exist=True)
        files.append({"path": name, "original_sha256": file_hash(path), "source": path.read_text(encoding="utf-8")})
    return files


def zero_shot_messages(
    task: LoadedTask, original: Path, briefing: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """The zero-shot request; ``briefing`` (the contract ablation) adds the ``behavior_contract``
    section and the pipeline's contract line. Without it the request is unchanged."""
    payload: dict[str, Any] = {
        "response_schema": proposal_schema(), "task": task.spec.description,
        "files": editable_files(task, original),
    }
    system = ZERO_SHOT_SYSTEM
    if briefing:
        payload.update(briefing)
        system = f"{ZERO_SHOT_SYSTEM}\n{CONTRACT_PROMPT}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{ZERO_SHOT_INSTRUCTION}\n{canonical_json(payload)}"},
    ]


def coffe_messages(prompt: CoffePrompt) -> list[dict[str, str]]:
    """COFFE's chat request (coffe/dataset.py get_chat): the prompt as one user message."""
    return [{"role": "user", "content": prompt.prompt}]


_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)(?:```|\Z)", re.S)
_PYTHON_LABELS = {"", "python", "py", "python3"}


def _defines(code: str, name: str) -> bool:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name for node in tree.body)


def extract_generated_code(text: str, prompt: CoffePrompt) -> str | None:
    """The module the model wrote for COFFE's prompt, or None when the reply holds none.

    Tried in order: fenced Python blocks, then the text before the first fence (COFFE's prompt
    ends inside an opened ```python fence, so a reply may just continue it). The first that parses
    and defines the entry point at top level wins. For HumanEval, whose prompt is a signature and
    docstring to complete, a parsable body-only reply is appended to the prompt. The prompt's own
    import lines are kept when the generated module omits them.
    """
    text = text.replace("\r\n", "\n")
    blocks: list[str] = [body for label, body in _FENCE.findall(text) if label.lower() in _PYTHON_LABELS]
    pieces = [*blocks, text.split("```", 1)[0]]
    code: str | None = next((piece for piece in pieces if _defines(piece, prompt.entry_point)), None)
    if code is None and prompt.dataset == "openai_humaneval":
        code = next((
            prompt.prompt + "\n" + piece for piece in pieces
            if piece.strip() and _defines(prompt.prompt + "\n" + piece, prompt.entry_point)
        ), None)
    if code is None:
        return None
    if prompt.dataset == "openai_humaneval":
        imports = [node for node in ast.parse(prompt.prompt).body if isinstance(node, (ast.Import, ast.ImportFrom))]
        present = {ast.dump(node) for node in ast.parse(code).body if isinstance(node, (ast.Import, ast.ImportFrom))}
        missing = [ast.get_source_segment(prompt.prompt, node) or "" for node in imports if ast.dump(node) not in present]
        if missing:
            code = "\n".join(missing) + "\n\n" + code
    return code.strip() + "\n"


class BaselineCandidate(Record):
    candidate_id: str
    # passed_tests: kept by an untimed method; measured: passed the tests and was timed.
    status: Literal[
        "provider_error", "invalid_response", "rejected_patch", "duplicate", "failed_checks",
        "failed_execution", "passed_tests", "measured",
    ]
    reason: str
    duplicate_of: str | None = None
    patch: PatchMetrics | None = None
    reply: ModelReply | None = None
    failure: CheckFailure | None = None
    evaluation: Evaluation | None = None

    @property
    def passed_tests(self) -> bool:
        return self.status in ("passed_tests", "measured")


class BaselineResult(Record):
    schema_version: Literal[1] = 1
    kind: Literal["baseline"] = "baseline"
    method: BaselineMethod
    task: str
    status: RunStatus
    reason: str
    selected_candidate: str | None = None
    accepted_candidate: str | None = None
    selection_rule: str
    candidates: list[BaselineCandidate] = Field(default_factory=list)
    model_calls: int = Field(ge=0, le=MAX_MODEL_CALLS)
    max_model_calls: int = MAX_MODEL_CALLS
    elapsed_seconds: float = Field(ge=0)
    model_seconds: float = Field(default=0, ge=0)
    timing_engine: Literal["builtin", "pyperf"] = "builtin"
    input_tokens_known: int = Field(default=0, ge=0)
    output_tokens_known: int = Field(default=0, ge=0)
    token_usage_complete: bool = False
    estimated_usd: float | None = Field(default=None, ge=0)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def delivered_candidate_passed_tests(self) -> BaselineResult:
        if self.status == "improved":
            chosen = {item.candidate_id: item for item in self.candidates}.get(self.accepted_candidate or "")
            if chosen is None or self.selected_candidate != self.accepted_candidate or not chosen.passed_tests:
                raise ValueError("A delivered baseline patch must be a selected candidate that passed the tests.")
        elif self.accepted_candidate is not None:
            raise ValueError("Only an improved result may deliver a candidate.")
        return self


def refine_feedback(candidate: BaselineCandidate, search_pairs: int) -> str:
    """What a careful engineer would tell the model after trying its version: tests, then timing."""
    if candidate.status == "invalid_response":
        text = f"Your reply was not a valid JSON object of the required form: {candidate.reason[:FEEDBACK_CHARS]}"
    elif candidate.status == "rejected_patch":
        text = f"Your edit could not be applied to the project: {candidate.reason[:FEEDBACK_CHARS]}"
    elif candidate.status == "duplicate":
        text = (f"That is exactly the code of attempt {candidate.duplicate_of}; it was not tested again. "
                "Try a different change.")
    elif candidate.status == "failed_checks":
        failure = candidate.failure
        output = ((failure.stderr or failure.stdout) if failure else "") or candidate.reason
        text = f"Your version failed the project's tests. Test output (end):\n{output[-FEEDBACK_CHARS:]}"
    elif candidate.status == "failed_execution":
        text = f"Running your version failed: {candidate.reason[:FEEDBACK_CHARS]}"
    elif candidate.status == "measured" and candidate.evaluation is not None:
        interval = candidate.evaluation.speedup
        cases = "; ".join(
            f"{case.name}: original {case.original_seconds:.6g} s, yours {case.candidate_seconds:.6g} s"
            for case in candidate.evaluation.cases
        )
        text = (f"Your version passed the project's tests. Timed against the original on the benchmark inputs "
                f"({search_pairs} paired runs per input): speedup {interval.estimate:.3f}x "
                f"(95% interval {interval.low:.3f}-{interval.high:.3f}). Median time per call: {cases}. "
                "Make it faster if you can, preserving behavior.")
    else:
        text = f"Your version could not be evaluated: {candidate.reason[:FEEDBACK_CHARS]}"
    return f"{text}\n{REFINE_REMINDER}"


def fit_conversation(conversation: list[dict[str, str]], limit: int) -> tuple[list[dict[str, str]], list[str]]:
    """The self-refine request within ``limit`` characters of canonical JSON (max_context_chars, the
    same budget every method's request is checked against), trimmed the way the pipeline bounds its
    feedback: earlier replies are cut to EARLIER_REPLY_CHARS, then the oldest rounds are dropped.
    The system message, the first request and the latest round are kept. Returns (request, notes);
    the request can still exceed ``limit`` when even that does not fit (the caller stops then)."""
    request = [dict(message) for message in conversation]
    if len(canonical_json(request)) <= limit:
        return request, []
    notes: list[str] = []
    head, rounds = request[:2], [request[index:index + 2] for index in range(2, len(request), 2)]
    for item in rounds[:-1]:
        reply = item[0]
        text = reply.get("content", "")
        if reply.get("role") == "assistant" and len(text) > EARLIER_REPLY_CHARS:
            reply["content"] = (f"{text[:EARLIER_REPLY_CHARS]}\n[... {len(text) - EARLIER_REPLY_CHARS} more "
                                "characters of this earlier reply omitted to fit the context budget]")
            notes.append("earlier replies cut")
    while len(rounds) > 1 and len(canonical_json(head + [m for item in rounds for m in item])) > limit:
        rounds.pop(0)
        notes.append("oldest round dropped")
    fitted = head + [message for item in rounds for message in item]
    return fitted, sorted(set(notes))


class BaselineRunner:
    def __init__(
        self,
        task: LoadedTask,
        config: RunConfig,
        output: Path,
        method: str,
        *,
        allow_unsafe_local: bool = False,
        provider: MessageProvider | None = None,
        executor: Executor | None = None,
        coffe_prompts: Path | None = None,
        guidance: str = "off",
    ) -> None:
        if method not in METHODS:
            raise ConfigurationError(f"Unknown baseline method {method!r}; choose one of {', '.join(METHODS)}.")
        if guidance not in GUIDANCE:
            raise ConfigurationError(f"Unknown baseline guidance {guidance!r}; choose one of {', '.join(GUIDANCE)}.")
        if guidance != "off" and method == "coffe-generate":
            raise ConfigurationError("coffe-generate never sees the original code; it takes no contract briefing.")
        self.guidance: BaselineGuidance = "contract" if guidance == "contract" else "off"
        self.briefing: dict[str, Any] = {}
        output = output.resolve()
        if output == task.project or task.project in output.parents:
            raise ConfigurationError("Keep run output outside the target project.")
        self.method: BaselineMethod = method
        self.coffe_prompt: CoffePrompt | None = None
        if self.method == "coffe-generate":
            if coffe_prompts is None:
                raise ConfigurationError("coffe-generate needs --coffe-prompts (benchmarks/coffe/coffe-prompts.json).")
            if len(task.spec.project.editable) != 1:
                raise ConfigurationError("coffe-generate needs a task with exactly one editable file.")
            self.coffe_prompt = load_coffe_prompt(coffe_prompts, task)
        self.task, self.config = task, config
        self.store = RunStore(output)
        self.deadline = Deadline(config.search.max_run_seconds)
        self.allow_unsafe_local = allow_unsafe_local
        self.provider = provider
        self.executor = executor
        self.candidates: list[BaselineCandidate] = []
        self.replies: list[ModelReply] = []
        self.calls = 0
        self.warnings: list[str] = []
        self.selected: BaselineCandidate | None = None
        # Same legality guards as the pipeline, minus its public-API check (see module docstring).
        self.constraints = task.spec.constraints.model_copy(update={"preserve_signatures": False})

    @property
    def selection_rule(self) -> str:
        if self.method in TIMED:
            return ("highest search speedup estimate among test-passing candidates, delivered when it exceeds 1; "
                    "fewer changed lines, then the earlier candidate, break ties")
        return "the single candidate, delivered when it passes the project's tests"

    def run(self) -> BaselineResult:
        status: RunStatus = "error"
        reason = "Run did not complete."
        accepted: str | None = None
        try:
            self.store.event("run.started", task=self.task.spec.name, method=self.method)
            self.store.write("task.json", self.task.spec.model_dump())
            self.store.write("config.json", self.config.model_dump())
            self.store.write("baseline.json", {
                "method": self.method, "max_model_calls": MAX_MODEL_CALLS, "model_calls": MODEL_CALLS[self.method],
                "timed": self.method in TIMED, "selection_rule": self.selection_rule,
                "accepts_on": "the project's existing tests only",
                "guards": "task constraints without preserve_signatures",
                "coffe_prompt": self.coffe_prompt.model_dump() if self.coffe_prompt else None,
                # The ablation is recorded only when on, so a plain baseline's file is unchanged.
                **({"guidance": self.guidance, "guidance_seconds": self.config.search.guidance_seconds}
                   if self.guidance != "off" else {}),
            })
            adapter_snapshot = self.store.root / "workload-adapter.py"
            adapter_snapshot.write_bytes(self.task.adapter.read_bytes())
            self.store.write("host.json", {
                "llmopt_version": __version__, "python": sys.version, "platform": platform.platform(),
                "dependencies": {name: importlib.metadata.version(name) for name in ("pydantic", "httpx")},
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
        if self.executor is None:
            self.executor = WorkerExecutor(
                self.config.execution, self.config.benchmark, self.store, self.store.root / "workload-adapter.py",
                spec.project.import_roots, self.deadline, allow_unsafe_local=self.allow_unsafe_local,
            )
        if self.provider is None:
            self.provider = create_message_provider(self.config)
        describe = getattr(self.provider, "describe", None)
        if callable(describe):
            self.store.write("model-server.json", describe())
        if self.config.execution.backend == "local":
            self.warnings.append(
                "UNSAFE LOCAL MODE: resource limits and process cleanup are not a security sandbox. "
                "Network access and access to the host filesystem are not prevented."
            )
        if self.config.provider.kind == "replay":
            self.warnings.append("Offline replay uses manually supplied replies; it does not test an LLM.")
        environment = self.executor.run(original, "environment", {})
        if isinstance(self.executor, WorkerExecutor):
            environment["execution_backend"] = self.config.execution.backend
            environment["container_image_id"] = self.executor.image_id
        self.store.write("worker-environment.json", environment)
        evaluator = Evaluator(self.executor, spec, self.config.benchmark, self.store, self.config.search.seed)
        # Tests only: no observations, so nothing beyond the project's own tests judges a candidate.
        baseline = evaluator.check(original, [], None)
        self.store.write("baseline-checks.json", baseline.model_dump())
        if not baseline.passed:
            raise ExecutionError(f"Original does not pass its own tests: {baseline.reason}")
        if tree_hashes(original) != manifest:
            raise ExecutionError("Original snapshot changed during preparation.")
        if self.guidance == "contract":
            self._brief(original)
        seen: dict[str, BaselineCandidate] = {}
        conversation = zero_shot_messages(self.task, original, self.briefing)
        for index in range(MODEL_CALLS[self.method]):
            try:
                self.deadline.remaining()
            except BudgetExceeded:
                if not self.candidates:
                    raise
                # Versions already tested remain selectable: their evidence is complete.
                self.warnings.append("The run time budget ran out before every model call was made.")
                break
            candidate_id = f"{index + 1:03d}"
            if self.method == "coffe-generate":
                assert self.coffe_prompt is not None
                request = coffe_messages(self.coffe_prompt)
            elif self.method == "self-refine":
                request, trims = fit_conversation(conversation, self.config.search.max_context_chars)
                if trims:
                    note = (f"Candidate {candidate_id}: the conversation was trimmed to fit max_context_chars "
                            f"({', '.join(trims)}).")
                    self.warnings.append(note)
            else:
                request = zero_shot_messages(self.task, original, self.briefing)
            if len(canonical_json(request)) > self.config.search.max_context_chars:
                if not self.candidates:
                    raise ConfigurationError("Initial model request exceeds max_context_chars.")
                self.warnings.append("Refinement stopped because the conversation exceeded the context budget.")
                break
            (self.store.root / "candidates" / candidate_id).mkdir()
            self.store.write(f"candidates/{candidate_id}/messages.json", request)
            candidate = self._attempt(candidate_id, request, original, evaluator, seen)
            self.candidates.append(candidate)
            self.store.write(f"candidates/{candidate_id}/result.json", candidate.model_dump())
            self.store.event("candidate.finished", candidate=candidate_id, status=candidate.status)
            if self.method == "self-refine" and candidate.reply is not None and not candidate.reply.error:
                conversation += [
                    {"role": "assistant", "content": candidate.reply.text},
                    {"role": "user", "content": refine_feedback(candidate, self.config.benchmark.search_pairs)},
                ]
        if tree_hashes(original) != manifest:
            raise ExecutionError("Original snapshot changed during the run.")
        return self._select()

    def _brief(self, original: Path) -> None:
        """The contract ablation: the pipeline's contract briefing, measured from the original
        before call 1 (no model call). A worker failure leaves it out, as in the pipeline."""
        from llmopt.contract import contract_briefing

        assert self.executor is not None
        try:
            sections, contract = contract_briefing(
                self.executor, original, self.task.spec, seed=self.config.search.seed,
                budget_seconds=self.config.search.guidance_seconds * 2 / 3,
            )
        except (ExecutionError, ValueError) as exc:
            self.warnings.append(f"Contract briefing unavailable; requests carry none: {str(exc)[:500]}")
            return
        self.store.write("guidance/contract.json", contract.to_json())
        self.briefing = sections
        if not sections:
            self.warnings.append("The contract states no facts for this task; requests carry no briefing.")
        self.store.event("guidance.ready", mode="contract", sections=sorted(sections))

    def _select(self) -> tuple[RunStatus, str, str | None]:
        passing = [item for item in self.candidates if item.passed_tests]
        if not passing:
            self.store.write("selection.json", {"candidate": None, "rule": self.selection_rule})
            return "unchanged", "No candidate passed the project's tests.", None
        if self.method in TIMED:
            measured = [item for item in passing if item.evaluation is not None]
            if not measured:
                self.store.write("selection.json", {"candidate": None, "rule": self.selection_rule})
                return "unchanged", "No test-passing candidate could be timed.", None

            def rank(item: BaselineCandidate) -> tuple[float, int, int]:
                assert item.evaluation is not None and item.patch is not None
                return (item.evaluation.speedup.estimate, -(item.patch.added_lines + item.patch.removed_lines),
                        -int(item.candidate_id))

            fastest = max(measured, key=rank)
            assert fastest.evaluation is not None
            estimate = fastest.evaluation.speedup.estimate
            self.store.write("selection.json", {
                "candidate": fastest.candidate_id if estimate > 1 else None, "fastest": fastest.candidate_id,
                "speedup_estimate": estimate, "rule": self.selection_rule,
            })
            if estimate <= 1:
                return ("unchanged", f"The fastest test-passing candidate ({fastest.candidate_id}, "
                        f"{estimate:.3f}x) is not faster than the original.", None)
            chosen = fastest
            reason = f"Delivered the fastest test-passing candidate ({estimate:.3f}x on the search inputs)."
        else:
            chosen = passing[0]
            self.store.write("selection.json", {"candidate": chosen.candidate_id, "rule": self.selection_rule})
            reason = "Delivered the candidate: it passed the project's tests (not timed)."
        self.selected = chosen
        patch = (self.store.root / "candidates" / chosen.candidate_id / "patch.diff").read_text(encoding="utf-8")
        self.store.text("accepted.patch", patch)
        return "improved", reason, chosen.candidate_id

    def _proposal(self, reply: ModelReply, original: Path) -> Proposal:
        if self.coffe_prompt is None:
            return Proposal.model_validate_json(reply.text)
        code = extract_generated_code(reply.text, self.coffe_prompt)
        if code is None:
            raise ValueError(f"No Python code defining {self.coffe_prompt.entry_point} found in the reply.")
        path = self.task.spec.project.editable[0]
        return Proposal(
            rationale="Generated from scratch with COFFE's prompt (coffe-generate).",
            edits=[FileEdit(path=path, original_sha256=file_hash(contained_path(original, path)), content=code)],
        )

    def _attempt(
        self, candidate_id: str, request: list[dict[str, str]], original: Path, evaluator: Evaluator,
        seen: dict[str, BaselineCandidate],
    ) -> BaselineCandidate:
        assert self.provider is not None
        prefix = f"candidates/{candidate_id}"
        reply: ModelReply | None = None
        try:
            self.calls += 1
            reply = self.provider.complete(
                request, timeout=self.deadline.remaining(self.config.provider.timeout_seconds),
                structured=self.coffe_prompt is None,
            )
            self.replies.append(reply)
            self.store.write("model-usage.json", [item.model_dump() for item in self.replies])
            self.store.write(f"{prefix}/model-reply.json", reply.model_dump())
            if reply.error:
                return BaselineCandidate(candidate_id=candidate_id, status="provider_error", reason=reply.error,
                                         reply=reply)
        except BudgetExceeded as exc:
            return BaselineCandidate(candidate_id=candidate_id, status="failed_execution", reason=str(exc), reply=reply)
        except LLMOptError as exc:
            return BaselineCandidate(candidate_id=candidate_id, status="provider_error", reason=str(exc), reply=reply)
        try:
            proposal = self._proposal(reply, original)
        except ValidationError as exc:
            return BaselineCandidate(candidate_id=candidate_id, status="invalid_response",
                                     reason=response_error_reason(exc), reply=reply)
        except ValueError as exc:
            return BaselineCandidate(candidate_id=candidate_id, status="invalid_response", reason=str(exc)[:3000],
                                     reply=reply)
        self.store.write(f"{prefix}/proposal.json", proposal.model_dump())
        project = self.store.root / prefix / "project"
        try:
            metrics, diff = apply_proposal(
                proposal, original, project, self.task.spec.project.editable, self.constraints,
                import_paths=self.task.spec.project.import_roots,
            )
        except PatchError as exc:
            return BaselineCandidate(candidate_id=candidate_id, status="rejected_patch", reason=str(exc), reply=reply)
        self.store.text(f"{prefix}/patch.diff", diff)
        if metrics.sha256 in seen:
            previous = seen[metrics.sha256]
            return BaselineCandidate(
                candidate_id=candidate_id, status="duplicate", duplicate_of=previous.candidate_id,
                reason=f"Same patch as candidate {previous.candidate_id} ({previous.status}); not tested again.",
                patch=metrics, reply=reply,
            )
        try:
            checked = evaluator.check(project, [], None, include_failure_evidence=True)
            self.store.write(f"{prefix}/checks.json", checked.model_dump())
            if not checked.passed:
                result = BaselineCandidate(
                    candidate_id=candidate_id, status="failed_checks", reason=checked.reason, patch=metrics,
                    reply=reply, failure=checked.failure,
                )
            elif self.method not in TIMED:
                result = BaselineCandidate(
                    candidate_id=candidate_id, status="passed_tests", reason="Passed the project's tests.",
                    patch=metrics, reply=reply,
                )
            else:
                before = tree_hashes(project)
                evaluation = evaluator.measure(
                    original, project, self.task.spec.workload.search, self.task.spec.constraints,
                    phase="search", artifact_prefix=prefix,
                )
                if tree_hashes(project) != before:
                    raise ExecutionError("Candidate snapshot changed during timing.")
                result = BaselineCandidate(
                    candidate_id=candidate_id, status="measured",
                    reason=f"Passed the project's tests; search speedup estimate {evaluation.speedup.estimate:.3f}x.",
                    patch=metrics, reply=reply, evaluation=evaluation,
                )
        except BudgetExceeded as exc:
            result = BaselineCandidate(candidate_id=candidate_id, status="failed_execution", reason=str(exc),
                                       patch=metrics, reply=reply)
        except (ExecutionError, ValueError) as exc:
            result = BaselineCandidate(candidate_id=candidate_id, status="failed_execution", reason=str(exc)[:3000],
                                       patch=metrics, reply=reply)
        seen[metrics.sha256] = result
        return result

    def _finish(self, status: RunStatus, reason: str, accepted: str | None) -> BaselineResult:
        replies = self.replies
        complete = bool(replies) and len(replies) == self.calls and all(
            item.input_tokens is not None and item.output_tokens is not None and item.transport_attempts == 1
            for item in replies
        )
        input_tokens = sum(item.input_tokens or 0 for item in replies)
        output_tokens = sum(item.output_tokens or 0 for item in replies)
        provider = self.config.provider
        cost = None
        if provider.kind == "replay":
            cost = 0.0
        elif complete and provider.input_usd_per_million is not None and provider.output_usd_per_million is not None:
            cost = (input_tokens * provider.input_usd_per_million
                    + output_tokens * provider.output_usd_per_million) / 1_000_000
        if any(item.transport_attempts > 1 for item in replies):
            self.warnings.append("Retried provider requests may incur unreported usage; known tokens are a lower bound.")
        result = BaselineResult(
            method=self.method, task=self.task.spec.name, status=status, reason=reason,
            selected_candidate=self.selected.candidate_id if self.selected and accepted else None,
            accepted_candidate=accepted, selection_rule=self.selection_rule, candidates=self.candidates,
            model_calls=self.calls, elapsed_seconds=self.deadline.elapsed,
            model_seconds=sum(item.elapsed_seconds for item in replies),
            timing_engine=self.config.benchmark.engine,
            input_tokens_known=input_tokens, output_tokens_known=output_tokens, token_usage_complete=complete,
            estimated_usd=cost, warnings=self.warnings,
        )
        if not accepted:
            self.store.text("accepted.patch", "")
        self.store.write("result.json", result.model_dump())
        self.store.text("report.md", render_baseline_report(result))
        self.store.event("run.finished", status=status, accepted_candidate=accepted)
        return result


def render_baseline_report(result: BaselineResult) -> str:
    lines = [
        f"# {result.task}: baseline {result.method}", "", f"**Result:** {result.status}", "", result.reason, "",
        "A baseline accepts on the project's tests only; tools/judge_runs.py --referee judges a delivered "
        "patch on hidden inputs.", "",
        f"Model calls: {result.model_calls} of at most {result.max_model_calls}. "
        f"Tokens in/out: {result.input_tokens_known:,}/{result.output_tokens_known:,}"
        f"{'' if result.token_usage_complete else ' (at least)'}. Elapsed: {result.elapsed_seconds:.1f} s.", "",
        "| Candidate | Outcome | Search speedup | Reason |", "| --- | --- | --- | --- |",
    ]
    for item in result.candidates:
        speedup = "—"
        if item.evaluation is not None:
            interval = item.evaluation.speedup
            speedup = f"{interval.estimate:.3f}× [{interval.low:.3f}, {interval.high:.3f}]"
        reason = item.reason.replace("|", "\\|").replace("\n", " ")[:300]
        lines.append(f"| {item.candidate_id} | {item.status} | {speedup} | {reason} |")
    if result.warnings:
        lines += ["", "## Warnings", "", *[f"- {warning}" for warning in result.warnings]]
    return "\n".join(lines) + "\n"
