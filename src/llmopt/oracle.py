"""The behavior oracle: does a candidate behave like the original on these inputs?

One engine for every place that compares behavior: search (counterexamples go to the model),
final validation (fresh seed, never shown to the model), the referee (judge seed), the
contract builder (the original's observations) and mutation adequacy.

Input sources (planners that yield ordinary ``WorkloadCase``s):

- ``Declared()``: the task's search cases (plus validation cases outside the search phase);
- ``Generated(n)``: ``n`` inputs from ``[workload.domain]``, the kinds round-robin, each kind's
  picks spread from its smallest to its largest size (doubling ladder, or dense: every size
  when the range is small, a geometric spread otherwise). A kind whose generator ignores the
  seed (the size IS the input, as in ``fib(n)``) gets distinct sizes only;
- ``Directed(seconds)``: integer thresholds from comparisons and slice bounds in BOTH versions'
  changed files (module constants resolved, arithmetic folded) as sizes c-1, c, c+1 per kind;
  a k-ary size search on the candidate, driven by which of its changed lines each input
  executes (``runtime/coverage.py``), that adds both sizes at each coverage boundary; and one
  input per kind at the largest legal size;
- ``Extended(n)``: ``n`` inputs beyond the domain's ``max_size``, up to its
  ``reference_max_size``, where the original is too slow to run as written (pure recursion): the
  original side is observed through its memoized reference (``[workload.domain] reference``: the
  worker rebinds the editable modules' functions to ``functools.cache``), both sides with a deep
  stack. Sizes: a doubling ladder from twice ``max_size`` up to ``reference_max_size``, then
  seeded random sizes, the kinds round-robin. A premise check runs first, once per oracle: the
  memoized reference must give the plain original's digest on the regular domain (every kind,
  the doubling ladder, two seeds), else Extended plans nothing and the evidence says why. A
  candidate failure (timeout, limit, crash) on an extended input leaves that input and the
  larger ones unchecked; it never refutes and never makes the check incomplete, and extended
  inputs do not count toward rule 4. A confirmed difference refutes as anywhere else;
- ``Cases(name, cases)``: any explicit list (hidden inputs, mutation adequacy).

Semantics (each rule cost a bug before):

1. The original's observations are cached per case for the oracle's phase. When the original's
   batch fails, its inputs are retried one at a time; a case the original cannot handle
   (adapter error, crash, timeout, memory) is *unusable*, cached, and never retried.
2. A mismatch counts only after it is re-observed ALONE on both sides, with the original
   re-observed twice alone for determinism, once on a padded heap (three samples with the
   batch): ``behavior_io.confirm_difference``, the one confirmation protocol, through the public
   ``confirm``. A mismatch that does not reproduce alone is *unconfirmed*: ``incomplete``, never
   ``different``. So is a mismatch never re-observed (attempt cap or budget): it can never end
   in ``same``. Attempts that find the original itself unusable have their own cap, so the
   original's nondeterminism on small inputs cannot starve real ones.
3. A crash, timeout or resource limit of the candidate (MemoryError included) is
   ``incomplete``/``failed_execution``, never ``different``; ``failure_kinds`` records each
   failure's ``behavior_io.FailureKind``, which consumers map to verdicts by table. Exhausted
   resources that surface as ordinary exceptions are resource limits too (the worker classifies
   them: ``behavior_io.resource_limit``): RecursionError, RuntimeError "can't start new
   thread", OSError EAGAIN/ENOMEM/ENFILE/EMFILE. A confirmed mismatch whose candidate side
   raised one is a failure, and an input on which the original raises one is unusable.
4. Fewer than half of the planned inputs compared makes the check ``incomplete``
   (``too_few_usable``), not a pass.
5. Kinds whose generator ignores the seed are reported (``seed_insensitive_kinds``), so reports
   can exclude them from "unseen input" claims. With a reservation (``heldout``, see
   ``heldout.py``) every generated and directed input is screened: phases other than the
   referee never use a reserved input, the referee uses only reserved ones; the reservation's
   seed-insensitive kinds (from argument digests) replace the observation-based detection.
6. Observations are digested in one worker process per batch (``observe_batch``), within a
   budget; only confirmations transfer full observations. Exceptions are compared by type
   (``exception_identity="type"``, the default here; the message stays in the observation for
   display): interpreter-generated messages are not behavior.
7. Counterexamples are readable (``readable.py``); only search feedback shows them to the model.
"""
from __future__ import annotations

import ast
import difflib
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, SerializationInfo, SerializerFunctionWrapHandler, model_serializer

from llmopt.behavior_io import (
    CandidateFailure, Confirmation, Confirmed, ExceptionIdentity, Failure, FailureKind, OriginalUnusable, Sample,
    Unconfirmed, changed_lines, confirm_difference, counterexample, explain, normal_form, observe_batch,
    original_problem, stable_seed,
)
from llmopt.domain import domain_case, reference_modules, reference_premise_cases
from llmopt.errors import ConfigurationError, ExecutionError
from llmopt.heldout import HeldOut, Role
from llmopt.models import Counterexample, Record, WorkloadCase, WorkloadDomain
from llmopt.paths import tree_hashes
from llmopt.readable import describe

if TYPE_CHECKING:
    from llmopt.evaluator import Evaluator

Phase = Literal["search", "validation", "referee", "contract", "adequacy"]
Verdict = Literal["same", "different", "incomplete"]
IncompleteKind = Literal["failed_execution", "too_few_usable", "unconfirmed", "snapshot_changed"]

# k of the k-ary coverage search: each refinement round puts K - 1 sizes inside an interval.
SEARCH_ARITY = 8
MAX_REFINED_INTERVALS = 8
MAX_THRESHOLDS = 16
MAX_CONFIRMATIONS = 6
# Confirmation attempts that found the ORIGINAL unusable on the input (nondeterministic, or
# failing alone) have their own cap, so they cannot use up MAX_CONFIRMATIONS.
MAX_UNUSABLE_CONFIRMATIONS = 24
# Extended inputs: a batch's budget, and the executor's timeout beyond it, so a candidate still
# exponential beyond max_size costs seconds, not the worker timeout.
EXTENDED_BATCH_SECONDS = 10.0
EXTENDED_TIMEOUT_SLACK = 10.0


# ----------------------------------------------------------------------------- sources


@dataclass(frozen=True)
class Declared:
    """The task's declared cases: search, plus validation outside the search phase."""

    name: str = "declared"


@dataclass(frozen=True)
class Generated:
    count: int
    name: str = "generated"


@dataclass(frozen=True)
class Directed:
    seconds: float = 60.0
    name: str = "directed"


@dataclass(frozen=True)
class Extended:
    """Inputs beyond the domain's max_size, checked against the memoized reference."""

    count: int
    name: str = "extended"


@dataclass(frozen=True)
class Cases:
    name: str
    cases: list[WorkloadCase] = field(default_factory=list)


Source = Declared | Generated | Directed | Extended | Cases


# ----------------------------------------------------------------------------- evidence


class SourceCount(Record):
    planned: int = 0
    compared: int = 0
    unusable: int = 0
    skipped: int = 0
    failed: int = 0
    different: int = 0


class OracleCounterexample(Record):
    """One confirmed difference: the input, a readable account, the v1 detail record, and both
    sides' full observations (each observed alone) plus the recorded call, for reuse."""

    case: WorkloadCase
    source: str
    readable: str
    detail: Counterexample
    expected: Any = None
    actual: Any = None
    call: dict[str, Any] | None = None


class BehaviorEvidence(Record):
    phase: str
    seed: int
    verdict: Verdict
    reason: str
    incomplete_kind: IncompleteKind | None = None
    planned: int
    compared: int
    unusable: dict[str, str] = Field(default_factory=dict)
    skipped: list[str] = Field(default_factory=list)
    failed: dict[str, str] = Field(default_factory=dict)
    # The kind of each failure in ``failed`` (behavior_io.FailureKind); consumers map kinds to
    # verdicts by table, never by parsing ``reason``.
    failure_kinds: dict[str, FailureKind] = Field(default_factory=dict)
    mismatches: list[str] = Field(default_factory=list)
    unconfirmed: list[str] = Field(default_factory=list)
    counterexamples: list[OracleCounterexample] = Field(default_factory=list)
    changed_lines: dict[str, list[int]] = Field(default_factory=dict)
    executed_lines: dict[str, list[int]] = Field(default_factory=dict)
    thresholds: list[int] = Field(default_factory=list)
    boundaries: list[tuple[int, int]] = Field(default_factory=list)
    by_source: dict[str, SourceCount] = Field(default_factory=dict)
    seed_insensitive_kinds: list[str] = Field(default_factory=list)
    seconds: float = 0.0
    # With a reservation only (heldout.py): inputs moved or dropped by the screen, and its role.
    heldout: dict[str, Any] | None = None
    # With an Extended source only: the reference's premise ("held on N inputs", or why Extended
    # planned nothing) and the extended inputs beyond the candidate's reach (left unchecked).
    extended: dict[str, Any] | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_heldout(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for name in ("heldout", "extended"):
                if data.get(name) is None:
                    data.pop(name, None)
        return data

    def counterexample_records(self) -> list[Counterexample]:
        return [item.detail for item in self.counterexamples]

    @property
    def failure_kind(self) -> FailureKind | None:
        """The kind of the failure the reason names (the first), or None without failures."""
        return next(iter(self.failure_kinds.values()), None)


# ----------------------------------------------------------------------------- planning helpers


def ladder_sizes(low: int, high: int) -> list[int]:
    """Doubling sizes from ``low`` to ``high``, both included."""
    sizes = {low, high}
    power = 1
    while power <= high:
        if power >= low:
            sizes.add(power)
        power *= 2
    return sorted(sizes)


def dense_sizes(low: int, high: int, count: int) -> list[int]:
    """Every size when the range holds at most ``count``; else at least ``count`` distinct sizes,
    geometrically spread so small sizes stay dense, plus the doubling ladder."""
    if high - low + 1 <= count:
        return list(range(low, high + 1))
    span = high - low + 1
    chosen: set[int] = set()
    points = count
    while len(chosen) < count and points <= 64 * count:
        chosen = {low + round(span ** (index / (points - 1))) - 1 for index in range(points)}
        chosen = {min(high, max(low, size)) for size in chosen}
        points += max(1, count // 4)
    return sorted(chosen | set(ladder_sizes(low, high)))


def spread(values: list[int], picks: int) -> list[int]:
    """``picks`` entries of sorted ``values`` from the smallest to the largest (repeats allowed)."""
    if picks <= 0 or not values:
        return []
    if picks == 1:
        return [values[len(values) // 2]]
    last = len(values) - 1
    return [values[round(index * last / (picks - 1))] for index in range(picks)]


def _removed_lines(original: str, candidate: str) -> set[int]:
    """1-based ORIGINAL lines that the candidate replaced or deleted."""
    matcher = difflib.SequenceMatcher(a=original.splitlines(), b=candidate.splitlines(), autojunk=False)
    lines: set[int] = set()
    for tag, start, end, _, _ in matcher.get_opcodes():
        if tag in {"replace", "delete"}:
            lines.update(range(start + 1, end + 1))
    return lines


_FOLD_LIMIT = 10**12


def _fold(node: ast.AST, constants: dict[str, int]) -> int | None:
    """An integer value for a constant expression (literals, module constants, arithmetic)."""
    if isinstance(node, ast.Constant):
        value = node.value
        return value if isinstance(value, int) and not isinstance(value, bool) else None
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, ast.UnaryOp):
        operand = _fold(node.operand, constants)
        if operand is None:
            return None
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.Invert):
            return ~operand
        return None
    if isinstance(node, ast.BinOp):
        left, right = _fold(node.left, constants), _fold(node.right, constants)
        if left is None or right is None:
            return None
        op = node.op
        try:
            if isinstance(op, ast.Add):
                value = left + right
            elif isinstance(op, ast.Sub):
                value = left - right
            elif isinstance(op, ast.Mult):
                value = left * right
            elif isinstance(op, ast.FloorDiv):
                value = left // right
            elif isinstance(op, ast.Mod):
                value = left % right
            elif isinstance(op, ast.Pow) and 0 <= right <= 64 and abs(left) <= 10**6:
                value = left**right
            elif isinstance(op, ast.LShift) and 0 <= right <= 40:
                value = left << right
            elif isinstance(op, ast.RShift) and 0 <= right <= 64:
                value = left >> right
            else:
                return None
        except ZeroDivisionError:
            return None
        return value if abs(value) <= _FOLD_LIMIT else None
    return None


def module_constants(tree: ast.Module) -> dict[str, int]:
    """Top-level ``NAME = <integer expression>`` bindings, in order (later ones may use earlier)."""
    constants: dict[str, int] = {}
    for statement in tree.body:
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(statement, ast.Assign):
            targets, value = statement.targets, statement.value
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets, value = [statement.target], statement.value
        if value is None:
            continue
        folded = _fold(value, constants)
        for target in targets:
            if isinstance(target, ast.Name):
                if folded is None:
                    constants.pop(target.id, None)
                else:
                    constants[target.id] = folded
    return constants


def integer_thresholds(source: str, focus: set[int] | None = None) -> tuple[list[int], list[int]]:
    """Integer constants compared against or used as slice bounds in ``source``.

    Returns (constants on ``focus`` lines, all other constants), each sorted and distinct.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [], []
    constants = module_constants(tree)
    focused: set[int] = set()
    other: set[int] = set()

    def add(node: ast.AST | None, line: int) -> None:
        if node is None:
            return
        value = _fold(node, constants)
        if value is not None:
            (focused if focus is not None and line in focus else other).add(value)

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            line = node.lineno
            for operand in [node.left, *node.comparators]:
                add(operand, line)
                # len(x) > LIMIT - 1 and friends: also the constant side of an arithmetic operand.
                if isinstance(operand, ast.BinOp):
                    add(operand.left, line)
                    add(operand.right, line)
        elif isinstance(node, ast.Slice):
            line = getattr(node, "lineno", 0)
            for bound in (node.lower, node.upper, node.step):
                add(bound, line)
    return sorted(focused), sorted(other - focused)


# ----------------------------------------------------------------------------- the oracle


@dataclass
class _Original:
    digest: str
    observation: Any = None
    call: dict[str, Any] | None = None
    # Times the original was observed alone, each in a fresh process (the first one full).
    alone_samples: int = 0


@dataclass
class _DirectedPlan:
    cases: list[WorkloadCase]
    changed: dict[str, list[int]]
    executed: dict[str, list[int]]
    thresholds: list[int]
    boundaries: list[tuple[int, int]]


class BehaviorOracle:
    """Compares candidates with one original, for one phase and seed.

    ``evaluator`` supplies the executor (workers), the run store (artifacts) and the task.
    ``budget_seconds`` bounds one ``compare`` call (original observations included).
    """

    def __init__(
        self,
        evaluator: Evaluator,
        original_root: Path,
        domain: WorkloadDomain | None,
        *,
        phase: Phase,
        seed: int,
        budget_seconds: float = 300.0,
        max_size: int | None = None,
        sizes: Literal["ladder", "dense"] = "dense",
        batch_size: int = 64,
        batch_seconds: float | None = None,
        max_counterexamples: int = 3,
        use_monitoring: bool | None = None,
        hash_seed: int | None = None,
        heldout: HeldOut | None = None,
        heldout_role: Role | None = None,
        oracle_kinds: bool = False,
        exception_identity: ExceptionIdentity = "type",
        alone_timeout_factor: float = 1.0,
    ) -> None:
        self.evaluator = evaluator
        self.executor = evaluator.executor
        self.task = evaluator.task
        self.original_root = original_root
        self.domain = domain
        # The kinds this oracle draws: the domain's kinds, plus its oracle-only kinds (for
        # example "wide" integers) when ``oracle_kinds`` is set.
        self.kinds: list[str] = [] if domain is None else list(domain.kinds)
        if domain is not None and oracle_kinds:
            self.kinds += domain.oracle_kinds or []
        self.phase, self.seed = phase, seed
        self.budget_seconds = budget_seconds
        self.sizes = sizes
        self.max_size = max_size
        self.batch_size = batch_size
        timeout = float(getattr(getattr(self.executor, "config", None), "timeout_seconds", 60.0))
        self.batch_seconds = max(1.0, 0.4 * timeout) if batch_seconds is None else batch_seconds
        # Rule 3: an input observed alone (after a failed batch, or to confirm a mismatch) gets
        # the worker timeout times this factor (the referee's 4: a failure must not be the
        # batch's load). 1: the executor's own timeout, and requests exactly as without it.
        self.alone_timeout = None if alone_timeout_factor == 1.0 else alone_timeout_factor * timeout
        self.max_counterexamples = max_counterexamples
        self.use_monitoring = use_monitoring
        # PYTHONHASHSEED for every observation of this oracle (both sides); None: the workers'
        # fixed default, and requests identical to an oracle without the option.
        self.hash_seed = hash_seed
        # Rule 6: what "same" compares (behavior_io.normal_form); the oracle is v2-only.
        self.exception_identity: ExceptionIdentity = exception_identity
        # Generated inputs use a seed derived from the phase seed, so search, validation and the
        # referee never share inputs, and none equals the declared or judge-hidden ones.
        self.case_seed = stable_seed(seed, "oracle", phase) % 2**31
        self._original: dict[str, _Original] = {}
        self._unusable: dict[str, str] = {}
        self._seed_insensitive: list[str] | None = None
        self._deadline = math.inf
        # The referee's reservation (heldout.py): None plans exactly as before.
        self.heldout = heldout if heldout is not None and heldout.available else None
        self.heldout_role: Role = heldout_role or ("referee" if phase == "referee" else "avoid")
        self._argument_digests: dict[str, str | None] = {}
        self._screened: dict[str, Any] = {"role": self.heldout_role, "moved": {}, "dropped": [], "errors": []}
        # Extended inputs planned so far (by name; observed in their own batches), and the
        # reference's premise: None until checked, then "" (it holds) or why it does not.
        self._extended: set[str] = set()
        self._premise: str | None = None
        self._premise_inputs = 0
        if self.heldout is not None:
            self._seed_insensitive = list(self.heldout.insensitive)

    # -- planning ------------------------------------------------------------------------------

    def _require_domain(self) -> WorkloadDomain:
        if self.domain is None:
            raise ConfigurationError(f"{self.task.name} declares no [workload.domain]; "
                                     "generated and directed inputs need one.")
        return self.domain

    def _case(self, size: int, kind: str, seed: int) -> WorkloadCase:
        return domain_case(self._require_domain(), size=size, kind=kind, seed=seed % 2**31)

    def declared_cases(self) -> list[WorkloadCase]:
        workload = self.task.workload
        return list(workload.search) + ([] if self.phase == "search" else list(workload.validation))

    def _cap(self) -> int:
        domain = self._require_domain()
        cap = domain.max_size if self.max_size is None else min(domain.max_size, self.max_size)
        return max(domain.min_size, cap)

    def size_list(self, picks: int) -> list[int]:
        domain = self._require_domain()
        cap = self._cap()
        if self.sizes == "ladder":
            return ladder_sizes(domain.min_size, cap)
        return dense_sizes(domain.min_size, cap, max(2, picks))

    def generated_cases(self, count: int) -> list[WorkloadCase]:
        """``count`` generated inputs (fewer when seed-insensitive kinds run out of sizes)."""
        self._require_domain()
        if count <= 0:
            return []
        insensitive = set(self.seed_insensitive_kinds())
        kinds = list(self.kinds)
        quota = {kind: count // len(kinds) + (1 if index < count % len(kinds) else 0)
                 for index, kind in enumerate(kinds)}
        # A seed-insensitive kind has one input per size; give its unused picks to the others.
        for _ in range(len(kinds)):
            spare = 0
            for kind in kinds:
                if kind in insensitive:
                    available = len(self.size_list(quota[kind]))
                    if quota[kind] > available:
                        spare += quota[kind] - available
                        quota[kind] = available
            sensitive = [kind for kind in kinds if kind not in insensitive]
            if not spare or not sensitive:
                break
            for index in range(spare):
                quota[sensitive[index % len(sensitive)]] += 1
        cases: list[WorkloadCase] = []
        seen: set[str] = set()
        for kind in kinds:
            picks = quota[kind]
            sizes = self.size_list(picks)
            chosen = spread(sizes, min(picks, len(sizes))) if kind in insensitive else spread(sizes, picks)
            variants: dict[int, int] = {}
            for size in chosen:
                variant = variants.get(size, 0)
                variants[size] = variant + 1
                case = self._case(size, kind, self.case_seed + variant)
                if case.name not in seen:
                    seen.add(case.name)
                    cases.append(case)
        return sorted(cases, key=self._order)

    def seed_insensitive_kinds(self) -> list[str]:
        """Kinds whose generator ignores the seed: the original behaves identically on three seeds
        at two sizes. Conservative: an observer that hides the input also flags its kind."""
        if self._seed_insensitive is not None:
            return self._seed_insensitive
        domain = self._require_domain()
        cap = self._cap()
        probe_sizes = sorted({min(cap, max(domain.min_size, 16)), min(cap, max(domain.min_size, (domain.min_size + cap) // 2))})
        groups: dict[tuple[str, int], list[WorkloadCase]] = {}
        for kind in self.kinds:
            for size in probe_sizes:
                groups[(kind, size)] = [self._case(size, kind, self.case_seed + 1000 + k) for k in range(3)]
        cases = [case for group in groups.values() for case in group]
        deadline = self._deadline
        if deadline == math.inf:
            self._deadline = time.monotonic() + self.budget_seconds
        try:
            self._observe_original(cases)
        finally:
            self._deadline = deadline
        flagged: list[str] = []
        for kind in self.kinds:
            same = True
            for size in probe_sizes:
                digests = {self._original[case.name].digest for case in groups[(kind, size)] if case.name in self._original}
                if len(digests) != 1 or any(case.name not in self._original for case in groups[(kind, size)]):
                    same = False
            if same:
                flagged.append(kind)
        self._seed_insensitive = flagged
        return flagged

    def extended_cases(self, count: int) -> list[WorkloadCase]:
        """``count`` inputs in (max_size, reference_max_size]: per kind the doubling ladder from
        twice max_size, then seeded random sizes. None without a reference or when its premise
        check fails (``reference_premise``)."""
        domain = self._require_domain()
        top = domain.reference_max_size
        if count <= 0 or top is None or self.reference_premise() is not None:
            return []
        low = domain.max_size + 1
        rng = random.Random(stable_seed(self.case_seed, "extended"))
        cases: list[WorkloadCase] = []
        for index, kind in enumerate(self.kinds):
            quota = count // len(self.kinds) + (1 if index < count % len(self.kinds) else 0)
            ladder = ladder_sizes(min(2 * domain.max_size, top), top)
            sizes = ladder if quota >= len(ladder) else spread(ladder, quota)
            while len(sizes) < min(quota, top - low + 1):
                size = rng.randint(low, top)
                if size not in sizes:
                    sizes.append(size)
            cases += [domain_case(domain, size=size, kind=kind, seed=self.case_seed, extended=True) for size in sizes]
        return sorted(cases, key=self._order)

    def reference_premise(self) -> str | None:
        """Why the domain's memoized reference cannot stand in for the original, or None when it
        can: on the regular domain (every kind, the doubling ladder, two seeds for a kind that
        uses its seed) it must give the plain original's digest on every input the original
        handles. Checked once per oracle; a failure disables Extended and decides nothing else."""
        if self._premise is None:
            self._premise = self._check_reference() or ""
        return self._premise or None

    def _check_reference(self) -> str | None:
        domain = self._require_domain()
        if domain.reference is None:
            return "the domain declares no reference"
        if not self._reference_modules():
            return "no editable Python module to memoize"
        insensitive = set(self.seed_insensitive_kinds())
        seeds = (self.case_seed, (self.case_seed + 1) % 2**31)
        cases = [case for kind in self.kinds
                 for case in reference_premise_cases(domain, [kind], seeds[:1] if kind in insensitive else seeds)]
        self._observe_original(cases)
        checked = [case for case in cases if case.name in self._original]
        if len(checked) * 2 < len(cases):
            return f"the plain original was observed on only {len(checked)} of {len(cases)} premise inputs"
        for start in range(0, len(checked), self.batch_size):
            batch = checked[start:start + self.batch_size]
            try:
                items = self._batch(self.original_root, batch, reference=True)
            except ExecutionError as exc:
                return f"the memoized reference failed: {str(exc)[:300]}"
            for case, item in zip(batch, items):
                if item.get("skipped"):
                    return "the premise check ran out of time"
                if "error" in item or item.get("digest") != self._original[case.name].digest:
                    return f"the memoized reference differs from the original on {case.name}"
        self._premise_inputs = len(checked)
        return None

    def _reference_modules(self) -> list[str]:
        return reference_modules(self.task.project)

    def _order(self, case: WorkloadCase) -> tuple[float, int, str]:
        size: Any = case.params.get(self.domain.size) if self.domain is not None else None
        number = float(size) if isinstance(size, int) and not isinstance(size, bool) else math.inf
        kinds = self.kinds
        kind = case.params.get("kind")
        position = kinds.index(kind) if isinstance(kind, str) and kind in kinds else len(kinds)
        return number, position, case.name

    # -- workers -------------------------------------------------------------------------------

    def _remaining(self) -> float:
        return self._deadline - time.monotonic()

    def _batch(
        self, root: Path, cases: list[WorkloadCase], *, full: bool = False, heap_padding: int | None = None,
        reference: bool = False, alone: bool = False,
    ) -> list[dict[str, Any]]:
        """One worker process observes ``cases``. Extended inputs (one batch never mixes them with
        others) run with a deep stack and a short timeout, the original through its memoized
        reference; ``reference`` observes the original's reference on regular inputs (premise)."""
        extended = bool(cases) and cases[0].name in self._extended
        budget = max(0.5, min(EXTENDED_BATCH_SECONDS if extended else self.batch_seconds, self._remaining()))
        memoize = reference or (extended and root == self.original_root)
        return observe_batch(self.executor, root, cases, budget_seconds=budget, full=full, hash_seed=self.hash_seed,
                             heap_padding=heap_padding, exception_identity=self.exception_identity,
                             memoize=self._reference_modules() if memoize else None, deep_stack=extended,
                             timeout=budget + EXTENDED_TIMEOUT_SLACK if extended else (self.alone_timeout if alone else None))

    def _take(self, todo: list[WorkloadCase]) -> tuple[list[WorkloadCase], list[WorkloadCase]]:
        """The next batch from ``todo``: up to batch_size inputs, extended or not (never mixed)."""
        extended = todo[0].name in self._extended
        count = 1
        while count < min(len(todo), self.batch_size) and (todo[count].name in self._extended) == extended:
            count += 1
        return todo[:count], todo[count:]

    def _sample(self, root: Path, case: WorkloadCase, padding: int, *, full: bool) -> Sample:
        """``case`` alone in a fresh worker (``padding`` rounds of heap padding; 0: none)."""
        try:
            (item,) = self._batch(root, [case], full=full, heap_padding=padding or None, alone=True)
        except ExecutionError as exc:
            return Sample(failure=Failure.from_error(exc))
        return Sample.from_item(item)

    def _observe_original(self, cases: list[WorkloadCase]) -> None:
        """Rule 1: digests of the original, cached; failed batches retried one input at a time."""
        todo = [case for case in cases if case.name not in self._original and case.name not in self._unusable]
        while todo and self._remaining() > 0:
            batch, todo = self._take(todo)
            try:
                results = self._batch(self.original_root, batch)
            except ExecutionError:
                for case in batch:
                    if self._remaining() <= 0:
                        break
                    try:
                        (item,) = self._batch(self.original_root, [case], alone=True)
                    except ExecutionError as exc:
                        self._unusable[case.name] = f"the original failed on this input alone: {str(exc)[:300]}"
                        continue
                    self._record_original(case, item)
                continue
            requeue = []
            for case, item in zip(batch, results):
                if item.get("skipped"):
                    requeue.append(case)
                else:
                    self._record_original(case, item)
            todo = requeue + todo

    def _record_original(self, case: WorkloadCase, item: dict[str, Any]) -> None:
        if "error" in item or isinstance(item.get("digest"), str):
            sample = Sample.from_item(item)
            problem = original_problem(sample, None)
            if problem is not None:
                self._unusable[case.name] = problem
            else:
                self._original[case.name] = _Original(digest=str(sample.key))

    def original_observations(self, cases: list[WorkloadCase]) -> dict[str, Any]:
        """Full observations (and recorded inputs) of the original, one process per input.

        For the contract builder: ``{name: {"observation", "input"} | {"unusable": why}}``.
        """
        if self._deadline == math.inf:
            self._deadline = time.monotonic() + self.budget_seconds
        try:
            out: dict[str, Any] = {}
            for case in cases:
                record = self._original_alone(case)
                out[case.name] = ({"unusable": self._unusable.get(case.name, "budget exhausted")} if record is None
                                  else {"observation": record.observation, "input": record.call})
            return out
        finally:
            self._deadline = math.inf

    def _original_alone(self, case: WorkloadCase) -> _Original | None:
        """The original's full observation of ``case`` alone, checked against the batch digest
        (``behavior_io.original_problem``); None when the input is unusable or out of budget."""
        if case.name in self._unusable:
            return None
        record = self._original.get(case.name)
        if record is not None and record.alone_samples:
            return record
        if self._remaining() <= 0:
            return None
        sample = self._sample(self.original_root, case, 0, full=True)
        problem = original_problem(sample, record.digest if record is not None else None)
        if problem is not None:
            self._mark_unusable(case, problem)
            return None
        record = _Original(digest=str(sample.key), observation=sample.observation, call=sample.call, alone_samples=1)
        self._original[case.name] = record
        return record

    def _mark_unusable(self, case: WorkloadCase, why: str) -> None:
        self._unusable[case.name] = why
        self._original.pop(case.name, None)

    # -- directed inputs -----------------------------------------------------------------------

    def _changed_files(self, candidate_root: Path) -> dict[str, tuple[str, str]]:
        files: dict[str, tuple[str, str]] = {}
        for relative in self.task.project.editable:
            before_path, after_path = self.original_root / relative, candidate_root / relative
            before = before_path.read_text(encoding="utf-8") if before_path.is_file() else ""
            after = after_path.read_text(encoding="utf-8") if after_path.is_file() else ""
            if before != after:
                files[relative] = (before, after)
        return files

    def _coverage(
        self, candidate_root: Path, cases: list[WorkloadCase], files: dict[str, list[int]], stop: float,
    ) -> dict[str, frozenset[tuple[str, int]] | None]:
        """{case name: executed changed lines} (None when the input failed or was skipped)."""
        signatures: dict[str, frozenset[tuple[str, int]] | None] = {}
        todo = list(cases)
        while todo and time.monotonic() < stop:
            batch, todo = todo[: self.batch_size], todo[self.batch_size:]
            budget = max(0.5, min(self.batch_seconds, stop - time.monotonic()))
            payload: dict[str, Any] = {
                "cases": [case.model_dump() for case in batch], "files": files, "budget_seconds": budget,
            }
            if self.use_monitoring is not None:
                payload["use_monitoring"] = self.use_monitoring
            try:
                response = self.executor.run(candidate_root, "coverage", payload)
            except ExecutionError:
                for case in batch:
                    signatures[case.name] = None
                # A slow or crashing candidate: the comparison itself will report it.
                return signatures
            results = response.get("results")
            if not isinstance(results, list) or len(results) != len(batch):
                raise ExecutionError("coverage returned a malformed result list.")
            for case, item in zip(batch, results):
                if item.get("skipped") or "error" in item:
                    signatures[case.name] = None
                    continue
                lines = item.get("lines") or {}
                signatures[case.name] = frozenset(
                    (str(name), int(line)) for name, values in lines.items() for line in values
                )
        return signatures

    def directed_plan(self, candidate_root: Path, seconds: float) -> _DirectedPlan:
        domain = self._require_domain()
        stop = min(time.monotonic() + seconds, self._deadline)
        files = self._changed_files(candidate_root)
        changed = {relative: changed_lines(before, after) for relative, (before, after) in files.items()}
        changed = {relative: lines for relative, lines in changed.items() if lines}
        focused: set[int] = set()
        other: set[int] = set()
        for relative, (before, after) in files.items():
            for source, focus in ((after, set(changed.get(relative, []))), (before, _removed_lines(before, after))):
                near, far = integer_thresholds(source, focus)
                focused.update(near)
                other.update(far)
        ordered = sorted(focused) + sorted(other - focused)
        thresholds = [value for value in ordered
                      if domain.min_size - 1 <= value <= domain.max_size + 1][:MAX_THRESHOLDS]
        seed = self.case_seed + 7919
        cases: dict[str, WorkloadCase] = {}

        def add(size: int, kind: str) -> None:
            if domain.min_size <= size <= domain.max_size:
                case = self._case(size, kind, seed)
                cases.setdefault(case.name, case)

        for kind in self.kinds:
            add(domain.max_size, kind)
            for value in thresholds:
                for size in (value - 1, value, value + 1):
                    add(size, kind)
        executed: set[tuple[str, int]] = set()
        boundaries: list[tuple[int, int]] = []
        if changed:
            for kind in self.kinds:
                if time.monotonic() >= stop:
                    break
                found, hit = self._size_search(candidate_root, kind, seed, changed, stop)
                executed |= hit
                for low, high in found:
                    boundaries.append((low, high))
                    add(low, kind)
                    add(high, kind)
        executed_lines: dict[str, list[int]] = {}
        for name, line in executed:
            executed_lines.setdefault(name, []).append(line)
        return _DirectedPlan(
            cases=sorted(cases.values(), key=self._order), changed=changed,
            executed={name: sorted(lines) for name, lines in sorted(executed_lines.items())},
            thresholds=thresholds, boundaries=sorted(set(boundaries)),
        )

    def _size_search(
        self, candidate_root: Path, kind: str, seed: int, changed: dict[str, list[int]], stop: float,
    ) -> tuple[list[tuple[int, int]], set[tuple[str, int]]]:
        """k-ary search for sizes where the set of executed changed lines changes.

        Returns the adjacent size pairs (a, a + 1) at each boundary found (or the closest pair
        reached within the budget) and every changed line executed by any probed size.
        """
        domain = self._require_domain()
        signature: dict[int, frozenset[tuple[str, int]]] = {}

        def probe(sizes: list[int]) -> None:
            fresh = sorted({size for size in sizes if size not in signature})
            if not fresh:
                return
            batch = [self._case(size, kind, seed) for size in fresh]
            found = self._coverage(candidate_root, batch, changed, stop)
            for size, case in zip(fresh, batch):
                value = found.get(case.name)
                if value is not None:
                    signature[size] = value

        probe(ladder_sizes(domain.min_size, domain.max_size))
        while time.monotonic() < stop:
            known = sorted(signature)
            intervals = [(low, high) for low, high in zip(known, known[1:])
                         if signature[low] != signature[high] and high - low > 1]
            if not intervals:
                break
            fresh: list[int] = []
            for low, high in intervals[:MAX_REFINED_INTERVALS]:
                step = (high - low) / SEARCH_ARITY
                fresh += sorted({min(high - 1, max(low + 1, round(low + step * index))) for index in range(1, SEARCH_ARITY)})
            before = len(signature)
            probe(fresh)
            if len(signature) == before:
                break
        known = sorted(signature)
        pairs = [(low, high) for low, high in zip(known, known[1:]) if signature[low] != signature[high]]
        executed: set[tuple[str, int]] = set().union(*signature.values()) if signature else set()
        return pairs, executed

    def prepare(self, *sources: Source, artifact: str | None = None) -> dict[str, Any]:
        """Observe the original on the candidate-independent sources before any candidate.

        Raises ExecutionError when the original handles fewer than half of the inputs it was
        observed on (rule 4), so a task whose generated inputs are mostly unusable is a run
        error, not a pass and not every candidate's failure. Inputs the budget did not reach (a
        slow host) are not the original's failure: they are listed as ``not_reached`` with a
        ``warning``, and the share rule counts only the inputs the original attempted.
        """
        if any(isinstance(source, Directed) for source in sources):
            raise ValueError("Directed inputs depend on a candidate; prepare only fixed sources.")
        started = time.monotonic()
        self._deadline = started + self.budget_seconds
        try:
            planned, _ = self.plan(None, sources)
            cases = sorted((case for _, case in planned), key=self._order)
            self._observe_original(cases)
        finally:
            self._deadline = math.inf
        usable = sum(case.name in self._original for case in cases)
        not_reached = [case.name for case in cases if case.name not in self._original and case.name not in self._unusable]
        attempted = len(cases) - len(not_reached)
        # Extended inputs only add refutations: they do not count toward the share rule.
        extended = [case.name for case in cases if case.name in self._extended]
        regular_usable = usable - sum(name in self._original for name in extended)
        regular_attempted = attempted - sum(name not in not_reached for name in extended)
        summary: dict[str, Any] = {
            "phase": self.phase, "seed": self.seed, "case_seed": self.case_seed, "planned": len(cases),
            "usable": usable, "unusable": {name: why for name, why in self._unusable.items()},
            "seed_insensitive_kinds": list(self._seed_insensitive or []),
            "cases": [case.model_dump() for case in cases], "seconds": round(time.monotonic() - started, 3),
        }
        if self.heldout is not None:
            summary["heldout"] = self.heldout_summary()
        if self._uses_extended(sources):
            summary["extended"] = self._extended_summary(extended)
        if not_reached:
            summary["not_reached"] = not_reached
            summary["warning"] = (
                f"The oracle's budget ({self.budget_seconds:g} s) observed the original on only {attempted} of "
                f"{len(cases)} planned behavior inputs ({usable} usable); {len(not_reached)} were not reached "
                "in time (a slow host, not the original's failure) and are observed when a candidate is compared."
            )
        if artifact is not None:
            self.evaluator.store.write(artifact, summary)
        if regular_usable * 2 < regular_attempted:
            raise ExecutionError(
                f"The original handles only {regular_usable} of the {regular_attempted} behavior inputs it was observed on "
                f"({len(cases)} planned); at least half are required (see the oracle's unusable list)."
            )
        return summary

    # -- comparison ----------------------------------------------------------------------------

    def plan(self, candidate_root: Path | None, sources: tuple[Source, ...]) -> tuple[
        list[tuple[str, WorkloadCase]], _DirectedPlan | None,
    ]:
        planned: list[tuple[str, WorkloadCase]] = []
        seen: set[str] = set()
        directed: _DirectedPlan | None = None
        for source in sources:
            if isinstance(source, Declared):
                cases = self.declared_cases()
            elif isinstance(source, Generated):
                cases = self._screen(self.generated_cases(source.count), high=self._cap())
            elif isinstance(source, Directed):
                if candidate_root is None:
                    raise ValueError("Directed inputs are planned from a candidate.")
                directed = self.directed_plan(candidate_root, source.seconds)
                cases = self._screen(directed.cases, high=None)
            elif isinstance(source, Extended):
                cases = self._screen(self.extended_cases(source.count), high=None)
                self._extended.update(case.name for case in cases)
            else:
                cases = list(source.cases)
            for case in cases:
                if case.name not in seen:
                    seen.add(case.name)
                    planned.append((source.name, case))
        return planned, directed

    def _screen(self, cases: list[WorkloadCase], *, high: int | None) -> list[WorkloadCase]:
        """Generated and directed inputs through the reservation (no-op without one).

        A worker failure while screening raises for the referee (its inputs must be reserved)
        and keeps the inputs unscreened elsewhere, recorded under ``heldout.errors``."""
        if self.heldout is None:
            return cases
        try:
            screened = self.heldout.screen(self.executor, self.original_root, cases, role=self.heldout_role,
                                           cache=self._argument_digests, high=high)
        except ExecutionError as exc:
            if self.heldout_role == "referee":
                raise
            self._screened["errors"].append(str(exc)[:300])
            return cases
        self._screened["moved"].update(screened.moved)
        self._screened["dropped"] = sorted(set(self._screened["dropped"]) | set(screened.dropped))
        return screened.cases

    def _uses_extended(self, sources: tuple[Source, ...]) -> bool:
        """An Extended source on a domain with a reference (the evidence then records it)."""
        return (self.domain is not None and self.domain.reference is not None
                and any(isinstance(source, Extended) and source.count for source in sources))

    def _extended_summary(self, planned: list[str], beyond: set[str] | None = None) -> dict[str, Any]:
        premise = self._premise
        reference = (f"held on {self._premise_inputs} inputs" if premise == ""
                     else f"Extended is off: {premise}" if premise else "not checked")
        return {"reference": reference, "planned": len(planned), "beyond_reach": sorted(beyond or ())[:50]}

    def heldout_summary(self) -> dict[str, Any] | None:
        if self.heldout is None:
            return None
        return {"role": self._screened["role"], "moved": len(self._screened["moved"]),
                "dropped": len(self._screened["dropped"]), "errors": list(self._screened["errors"])[:3],
                "moved_cases": dict(list(self._screened["moved"].items())[:50]),
                "dropped_cases": list(self._screened["dropped"])[:50]}

    def compare(
        self, candidate_root: Path, *sources: Source, stop_on_difference: bool = True,
        artifact: str | None = None,
    ) -> BehaviorEvidence:
        """Compare ``candidate_root`` with the original on every input the sources plan."""
        started = time.monotonic()
        self._deadline = started + self.budget_seconds
        try:
            evidence = self._compare(candidate_root, sources, stop_on_difference, started)
        finally:
            self._deadline = math.inf
        if artifact is not None:
            self.evaluator.store.write(artifact, evidence.model_dump())
        return evidence

    def _compare(
        self, candidate_root: Path, sources: tuple[Source, ...], stop_on_difference: bool, started: float,
    ) -> BehaviorEvidence:
        before = (tree_hashes(self.original_root), tree_hashes(candidate_root))
        planned, directed = self.plan(candidate_root, sources)
        source_of = {case.name: name for name, case in planned}
        counts = {source.name: SourceCount() for source in sources}
        for name, _ in planned:
            counts[name] = counts[name].model_copy(update={"planned": counts[name].planned + 1})
        cases = sorted((case for _, case in planned), key=self._order)
        self._observe_original(cases)
        usable = [case for case in cases if case.name in self._original]
        compared: set[str] = set()
        mismatches: list[WorkloadCase] = []
        failed: dict[str, str] = {}
        kinds: dict[str, FailureKind] = {}
        unconfirmed: list[str] = []
        confirmed: list[OracleCounterexample] = []
        # Inputs whose confirmation found the same difference as an earlier counterexample.
        repeated: set[str] = set()
        # Attempts that decided something about the candidate count against MAX_CONFIRMATIONS;
        # attempts that found the original itself unusable count against their own bound, so
        # an original that is nondeterministic on small inputs cannot starve a real difference.
        attempts = unusable_attempts = 0
        # Extended inputs the candidate cannot handle (a failure there leaves them unchecked).
        beyond: set[str] = set()
        todo = list(usable)
        while todo and self._remaining() > 0 and not failed:
            batch, todo = self._take(todo)
            extended = batch[0].name in self._extended
            results: list[dict[str, Any] | None]
            try:
                results = list(self._batch(candidate_root, batch))
            except ExecutionError:
                if extended:
                    # Beyond the candidate's reach (still exponential, too deep): this batch and
                    # the larger extended inputs stay unchecked.
                    beyond.update(case.name for case in batch + todo if case.name in self._extended)
                    todo = [case for case in todo if case.name not in self._extended]
                    continue
                results = self._localize(candidate_root, batch, failed, kinds)
            requeue = []
            for case, item in zip(batch, results):
                if item is None:
                    continue
                if item.get("skipped"):
                    requeue.append(case)
                elif "error" in item and extended:
                    beyond.add(case.name)
                elif "error" in item:
                    failure = Failure.from_item(item) or Failure("adapter", "")
                    failed[case.name], kinds[case.name] = explain("candidate", failure), failure.kind
                elif isinstance(item.get("digest"), str):
                    compared.add(case.name)
                    if item["digest"] != self._original[case.name].digest:
                        mismatches.append(case)
            todo = requeue + todo
            # Rule 2: confirm alone, smallest inputs first, up to the counterexample cap.
            for case in sorted(mismatches, key=self._order):
                if (len(confirmed) >= self.max_counterexamples or attempts >= MAX_CONFIRMATIONS
                        or unusable_attempts >= MAX_UNUSABLE_CONFIRMATIONS or self._remaining() <= 0):
                    break
                if case.name in unconfirmed or case.name in failed or case.name in self._unusable \
                        or case.name in beyond or case.name in repeated \
                        or any(example.case.name == case.name for example in confirmed):
                    continue
                if case.name in self._extended:
                    # A candidate failure confirming an extended mismatch leaves it unchecked.
                    sink: tuple[dict[str, str], dict[str, FailureKind]] = ({}, {})
                    found = self._confirm(candidate_root, case, source_of[case.name], *sink)
                    if sink[0]:
                        beyond.add(case.name)
                        compared.discard(case.name)
                        attempts += 1
                        continue
                else:
                    found = self._confirm(candidate_root, case, source_of[case.name], failed, kinds)
                if found is None:
                    if case.name in self._unusable:
                        compared.discard(case.name)
                        unusable_attempts += 1
                        continue
                    if case.name not in failed:
                        unconfirmed.append(case.name)
                elif any(example.readable == found.readable for example in confirmed):
                    # The same input under another name (e.g. two sizes that build one list).
                    repeated.add(case.name)
                    continue
                else:
                    confirmed.append(found)
                attempts += 1
            if confirmed and stop_on_difference:
                break
        # Rule 2: a mismatch never re-observed alone (attempt caps, the budget, or a stop after
        # the first difference) is unconfirmed, so it can never end in "same".
        settled = {example.case.name for example in confirmed} | repeated | set(unconfirmed) | set(failed)
        unattempted = [case.name for case in mismatches if case.name in compared and case.name not in settled]
        unconfirmed.extend(unattempted)
        skipped = [case.name for case in usable if case.name not in compared and case.name not in failed
                   and case.name not in self._unusable]
        # Rule 4 counts regular inputs only: extended ones can refute, never make a check incomplete.
        regular_planned = sum(case.name not in self._extended for _, case in planned)
        regular_compared = sum(name not in self._extended for name in compared)
        unusable = {case.name: self._unusable[case.name] for case in cases if case.name in self._unusable}
        for name in compared:
            source = source_of[name]
            counts[source] = counts[source].model_copy(update={"compared": counts[source].compared + 1})
        for bucket, key in ((unusable, "unusable"), (skipped, "skipped"), (failed, "failed")):
            for name in bucket:
                source = source_of[name]
                counts[source] = counts[source].model_copy(update={key: getattr(counts[source], key) + 1})
        for example in confirmed:
            counts[example.source] = counts[example.source].model_copy(
                update={"different": counts[example.source].different + 1})
        incomplete: IncompleteKind | None = None
        if before != (tree_hashes(self.original_root), tree_hashes(candidate_root)):
            verdict: Verdict = "incomplete"
            incomplete = "snapshot_changed"
            reason = "Execution modified a project snapshot during the behavior comparison."
        elif confirmed:
            verdict = "different"
            reason = (f"Behavior differs on {len(confirmed)} confirmed input(s) "
                      f"({len(mismatches)} mismatching of {len(compared)} compared): "
                      + ", ".join(item.case.name for item in confirmed) + ".")
        elif failed:
            verdict, incomplete = "incomplete", "failed_execution"
            name, why = next(iter(failed.items()))
            reason = f"The candidate failed on {len(failed)} input(s) the original handles, e.g. {name}: {why}"
        elif regular_compared * 2 < regular_planned or not regular_planned:
            verdict, incomplete = "incomplete", "too_few_usable"
            reason = (f"Only {len(compared)} of {len(planned)} planned inputs were compared "
                      f"({len(unusable)} unusable for the original, {len(skipped)} skipped for time); "
                      "at least half are required.")
        elif unconfirmed:
            verdict, incomplete = "incomplete", "unconfirmed"
            pieces = []
            reobserved = [name for name in unconfirmed if name not in unattempted]
            if reobserved:
                pieces.append(f"{len(reobserved)} mismatch(es) did not reproduce when re-observed alone "
                              f"(e.g. {reobserved[0]}): state carried between calls or nondeterminism")
            if unattempted:
                pieces.append(f"{len(unattempted)} mismatch(es) were not confirmed within the budget or attempt cap "
                              f"(e.g. {unattempted[0]})")
            reason = "; ".join(pieces) + "."
        else:
            verdict = "same"
            reason = f"Same behavior on {len(compared)} of {len(planned)} planned inputs."
        return BehaviorEvidence(
            phase=self.phase, seed=self.seed, verdict=verdict, reason=reason, incomplete_kind=incomplete,
            planned=len(planned), compared=len(compared), unusable=unusable, skipped=skipped, failed=failed,
            failure_kinds=kinds,
            mismatches=[case.name for case in mismatches], unconfirmed=unconfirmed, counterexamples=confirmed,
            changed_lines=directed.changed if directed else {},
            executed_lines=directed.executed if directed else {},
            thresholds=directed.thresholds if directed else [],
            boundaries=directed.boundaries if directed else [],
            by_source=counts,
            seed_insensitive_kinds=list(self._seed_insensitive or []),
            seconds=round(time.monotonic() - started, 3),
            heldout=self.heldout_summary(),
            extended=(self._extended_summary([case.name for _, case in planned if case.name in self._extended], beyond)
                      if self._uses_extended(sources) else None),
        )

    def _localize(
        self, candidate_root: Path, batch: list[WorkloadCase], failed: dict[str, str], kinds: dict[str, FailureKind],
    ) -> list[dict[str, Any] | None]:
        """Rule 3: a failed candidate batch is retried one input at a time, in size order, up to
        the first input that fails alone (the candidate is rejected; one failure suffices)."""
        results: list[dict[str, Any] | None] = []
        for case in batch:
            if failed or self._remaining() <= 0:
                results.append({"name": case.name, "skipped": True} if not failed else None)
                continue
            try:
                (item,) = self._batch(candidate_root, [case], alone=True)
            except ExecutionError as exc:
                failure = Failure.from_error(exc)
                failed[case.name], kinds[case.name] = explain("candidate", failure), failure.kind
                results.append(None)
                continue
            results.append(item)
        # When every input passes alone, those observations stand: a batch can also fail for
        # want of time, and the meter, not the oracle, judges resource use across calls.
        return results

    def confirm(self, candidate_root: Path, case: WorkloadCase) -> Confirmation:
        """Rule 2 for one input (``behavior_io.confirm_difference``) against this oracle's cached
        original: the original alone, then on a padded heap, each agreeing with its batch digest;
        then the candidate alone. An ``OriginalUnusable`` input is cached as unusable."""
        if case.name in self._unusable:
            return OriginalUnusable(self._unusable[case.name])
        if self._remaining() <= 0:
            return Unconfirmed("the oracle's budget ran out before the mismatch was re-observed alone")
        record = self._original.get(case.name)
        originals: dict[int, Sample] = {}

        def sample(side: str, padding: int) -> Sample:
            if side == "candidate":
                return self._sample(candidate_root, case, 0, full=True)
            if record is not None and record.alone_samples > padding:
                originals[padding] = Sample(key=record.digest, observation=record.observation, call=record.call)
            else:
                originals[padding] = self._sample(self.original_root, case, padding, full=padding == 0)
            return originals[padding]

        outcome = confirm_difference(sample, reference=record.digest if record is not None else None)
        if isinstance(outcome, OriginalUnusable):
            self._mark_unusable(case, outcome.why)
        elif len(originals) == 2:
            first = originals[0]
            self._original[case.name] = _Original(digest=str(first.key), observation=first.observation,
                                                  call=first.call, alone_samples=2)
        return outcome

    def _confirm(
        self, candidate_root: Path, case: WorkloadCase, source: str, failed: dict[str, str],
        kinds: dict[str, FailureKind],
    ) -> OracleCounterexample | None:
        """``confirm`` for ``compare``: a counterexample when confirmed; a candidate failure goes
        to ``failed`` (with its kind), an unusable input to the unusable list."""
        outcome = self.confirm(candidate_root, case)
        if isinstance(outcome, CandidateFailure):
            failed[case.name] = outcome.failure.text
            kinds[case.name] = outcome.failure.kind
            return None
        if not isinstance(outcome, Confirmed):
            return None
        expected, actual = outcome.original.observation, outcome.candidate.observation
        call = outcome.original.call
        text = describe(expected, actual, call=call, case=case.name, exception_identity=self.exception_identity)
        detail = counterexample(case, normal_form(expected, self.exception_identity),
                                normal_form(actual, self.exception_identity))
        detail = detail.model_copy(update={"readable": text[:2000]})
        return OracleCounterexample(
            case=case, source=source, readable=text[:2000], detail=detail,
            expected=expected, actual=actual, call=call,
        )
