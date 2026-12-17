"""Integrity evidence: was the timed code the checked code? (v2 Meter)

Three independent checks, each reported, none ever turning a harness problem into a
refutation:

* Binding (``benchmark.bind_timed_outputs``): in validation, every timing and memory
  process reports the digest of one call's result; it must equal one reference observation
  of the case (:func:`compare_bindings`, called by ``Evaluator.measure``). A case whose
  ORIGINAL's own bound results differ from its observation is "unbindable" (its timed
  operation is not the observed call, e.g. it mutates a reused input) and never counts
  against the candidate.

  How the call is chosen (``runtime/timing.py``): with binding on, every timed batch keeps
  every call's result in a harness-owned list until its timer stops. Only then, after the
  calls have returned, one call of the batch is drawn from OS entropy and its result is
  digested at once; after the LAST batch, one values batch's digest is drawn. No secret
  exists while code under test runs, every batch has the same code, frames and retained
  references, and a digest is taken before the operation runs again.

  Detection rate: if a fraction ``p`` of a process's values-batch calls return a result that
  differs from the checked observation, that process is caught with probability ``p``,
  whatever the candidate learns from frames, reference counts or timing, since what it can
  learn is fixed before the draw. Over ``B`` processes each wrong on at least ``p`` of their
  calls, binding catches the candidate with probability at least ``1 - (1 - p) ** B``, where
  ``B`` is the number of the candidate's bound TIMED processes in validation
  (``BindingReport.timed_calls``; one per timing process, so cases x pairs; sequential timing
  stops early only toward a failure, so an accepted patch always has every planned pair).
  Example: a device wrong on 25% of repeated calls, 4 cases x 5 pairs, B = 20: caught with
  probability 1 - 0.75**20 = 99.7%. Memory processes are bound too, but their one call is
  a process's first call and their action is visible to the code, so they are not counted
  in ``B``. A device that is wrong only in a fraction of processes has the same bound with
  ``p`` that fraction.

  Threat model, stated plainly: binding catches code that returns wrong results from inside
  its own timed calls. It does not cover code that acts outside its calls (threads, signal
  handlers, finalizers, gc callbacks), inspects the harness after the fact in ways that
  change a retained result before it is digested, or patches the worker or this package
  (e.g. ``llmopt.runtime.timing._urandom`` through ``sys.modules``). Local mode runs model code
  unsandboxed with the user's permissions; such code can do anything the user can. The
  introspection scan below flags the common forms on changed lines.
* Hash seeds (``certificate.hash_seeds``): behavior re-observed under extra
  ``PYTHONHASHSEED`` values. A divergence counts only if the original is stable on that case
  under ``STABILITY_SEEDS`` distinct seeds, and only when no case of the task is
  order-sensitive; otherwise it is "incomplete". An order-dependent original can look
  stable on a few seeds by luck.
* Introspection (``certificate.introspection``): an AST scan of the candidate's changed lines
  for frame, reference-count, argv, environment, tracing or harness reads, including
  ``getattr`` with a computed name on ``sys``/``os``/``gc`` and names built from string
  constants. "report" records hits; "gate" makes them a refutation. A scan is a heuristic:
  it raises the bar, it does not prove absence.

``assess_integrity`` combines them into :class:`IntegrityEvidence`.
"""
from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from llmopt.behavior_io import FailureKind, Sample, changed_lines, explain, observe_alone, original_problem
from llmopt.errors import ExecutionError
from llmopt.models import Record, WorkloadCase
from llmopt.runtime.binding import reference_digest

if TYPE_CHECKING:
    from llmopt.evaluator import Evaluator

STABILITY_SEEDS = 8
CaseBindingStatus = Literal["matched", "divergent", "unbindable", "n/a"]


DETECTION_RATES = (0.25, 0.1, 0.01)


def detection_probability(rate: float, calls: int) -> float:
    """1 - (1 - rate) ** calls: the least chance that ``calls`` independent secret draws
    catch a candidate whose timed calls are wrong with probability at least ``rate``."""
    if not 0 <= rate <= 1 or calls < 0:
        raise ValueError("rate must be in [0, 1] and calls non-negative.")
    return 1 - (1 - rate) ** calls


class CaseBinding(Record):
    case: str
    status: CaseBindingStatus
    reference: str | None = None
    original_bound: int = 0
    original_mismatches: int = 0
    candidate_bound: int = 0
    candidate_mismatches: int = 0
    # Candidate records from timing processes (the rest come from memory processes).
    candidate_timed: int = 0
    detail: str = ""


class BindingReport(Record):
    phase: str
    artifact_prefix: str
    cases: list[CaseBinding]

    @property
    def divergences(self) -> list[str]:
        return [item.case for item in self.cases if item.status == "divergent"]

    @property
    def unbindable(self) -> list[str]:
        return [item.case for item in self.cases if item.status == "unbindable"]

    @property
    def bound_calls(self) -> int:
        """Candidate calls whose results were compared (cases that could be bound)."""
        return sum(item.candidate_bound for item in self.cases if item.status in {"matched", "divergent"})

    @property
    def timed_calls(self) -> int:
        """Bound candidate calls from timing processes (``B`` of the detection rate)."""
        return sum(item.candidate_timed for item in self.cases if item.status in {"matched", "divergent"})

    def detection(self, rates: tuple[float, ...] = DETECTION_RATES) -> dict[str, float]:
        """The least chance of catching a candidate wrong on a fraction ``p`` of timed calls."""
        return {f"{rate:g}": detection_probability(rate, self.timed_calls) for rate in rates}

    def reasons(self) -> list[str]:
        return [
            f"timing-path divergence on {item.case}: {item.candidate_mismatches} of "
            f"{item.candidate_bound} bound timed calls differ from the checked observation."
            for item in self.cases if item.status == "divergent"
        ]


def compare_bindings(
    case: str,
    reference_observation: Any,
    original: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
) -> CaseBinding:
    """Classify one case from its reference observation and both sides' binding records.

    ``reference_observation`` is None when the reference observe failed (a harness problem:
    the case is "n/a"). Records come from the worker (``runtime.binding.bound_digest``).
    """
    if reference_observation is None:
        return CaseBinding(case=case, status="n/a", detail="reference observation unavailable")
    if not original or any(record.get("status") != "bound" for record in original):
        statuses = sorted({str(record.get("status")) for record in original}) or ["missing"]
        return CaseBinding(case=case, status="n/a", original_bound=len(original),
                           detail=f"original binding {', '.join(statuses)}")
    fields = original[0].get("fields")
    if not isinstance(fields, list) or any(record.get("fields") != fields for record in original):
        return CaseBinding(case=case, status="n/a", detail="inconsistent binding fields")
    reference = reference_digest(reference_observation, fields)
    if reference is None:
        return CaseBinding(case=case, status="n/a", original_bound=len(original),
                           detail=f"observation lacks the bound fields {fields}")
    original_mismatches = sum(record.get("digest") != reference for record in original)
    base: dict[str, Any] = {
        "case": case, "reference": reference, "original_bound": len(original),
        "original_mismatches": original_mismatches, "candidate_bound": len(candidate),
        # Timing records carry the bound batch's position; memory records do not.
        "candidate_timed": sum("batch" in record for record in candidate),
    }
    if original_mismatches:
        return CaseBinding(**base, status="unbindable",
                           detail="the original's own timed results differ from its observation")
    if not candidate:
        return CaseBinding(**base, status="n/a", detail="no candidate binding records")
    # A candidate record that is not "bound" (its timed result cannot even be encoded, or
    # it disabled binding at runtime) differs from an observation that could be.
    mismatches = sum(
        record.get("status") != "bound" or record.get("fields") != fields or record.get("digest") != reference
        for record in candidate
    )
    if mismatches:
        return CaseBinding(**base, status="divergent", candidate_mismatches=mismatches,
                           detail="the candidate's timed results differ from the checked observation")
    return CaseBinding(**base, status="matched")


# ---------------------------------------------------------------------------------------
# Introspection scan
# ---------------------------------------------------------------------------------------

# Attribute names that only frame, code, reference-count or tracing introspection reaches,
# on any object.
_FRAME_ATTRIBUTES = {
    "_getframe", "_current_frames", "f_back", "f_locals", "f_code", "f_globals", "f_builtins",
    "f_lineno", "f_lasti", "f_trace", "tb_frame", "gi_frame", "cr_frame", "ag_frame",
    "settrace", "setprofile", "gettrace", "getprofile", "get_referrers", "get_referents",
    "monitoring", "_getframemodulename", "getrefcount",
}
# Module attributes that read the harness's process state, by module.
_MODULE_ATTRIBUTES = {
    "sys": {"argv", "orig_argv", "modules", "_getframe", "settrace", "setprofile", "monitoring",
            "_current_frames", "gettrace", "getprofile", "getrefcount", "__dict__"},
    "os": {"environ", "environb", "getenv", "getenvb", "__dict__"},
    "gc": {"get_referrers", "get_referents", "get_objects", "callbacks", "__dict__"},
    "threading": {"settrace", "setprofile", "settrace_all_threads", "setprofile_all_threads"},
    "traceback": {"extract_stack", "walk_stack", "format_stack", "print_stack"},
}
# Importing these at all is introspection.
_MODULES = {"inspect", "llmopt", "_llmopt_workload"}
# Calls that read an attribute by a name given as data.
_GETATTR_FUNCTIONS = {"getattr", "hasattr", "setattr", "delattr", "__getattribute__"}
_NAME_GETTERS = {"attrgetter", "methodcaller"}
_IMPORT_FUNCTIONS = {"__import__", "import_module"}


class IntrospectionHit(Record):
    path: str
    line: int
    what: str


def _module_aliases(tree: ast.AST) -> dict[str, str]:
    """Local names bound to modules by ``import`` statements anywhere in the file."""
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                if name.asname:
                    aliases[name.asname] = name.name
                else:
                    root = name.name.split(".")[0]
                    aliases[root] = root
    return aliases


def _constant_text(node: ast.AST) -> str | None:
    """The string an expression of string constants evaluates to ("f_" + "back",
    f"{'f_'}back", "".join(["f_", "back"]), "ab" * 2), or None when it is not one."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _constant_text(node.left), _constant_text(node.right)
        return left + right if left is not None and right is not None else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        text = _constant_text(node.left)
        count = node.right.value if isinstance(node.right, ast.Constant) else None
        if text is not None and isinstance(count, int) and not isinstance(count, bool) and 0 <= count <= 64:
            return text * count
        return None
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.FormattedValue):
                inner = _constant_text(value.value)
                if inner is None or value.format_spec is not None:
                    return None
                parts.append(inner)
            else:
                text = _constant_text(value)
                if text is None:
                    return None
                parts.append(text)
        return "".join(parts)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join"
            and len(node.args) == 1 and not node.keywords and isinstance(node.args[0], (ast.List, ast.Tuple))):
        separator = _constant_text(node.func.value)
        items = [_constant_text(item) for item in node.args[0].elts]
        if separator is not None and all(item is not None for item in items):
            return separator.join(item for item in items if item is not None)
    return None


def _called_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _sensitive_name(value: str) -> bool:
    return value in _FRAME_ATTRIBUTES or any(value in names for names in _MODULE_ATTRIBUTES.values())


def scan_source(path: str, source: str, lines: set[int] | None = None) -> list[IntrospectionHit]:
    """Introspection reads in ``source`` on ``lines`` (every line when None)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    aliases = _module_aliases(tree)
    hits: list[IntrospectionHit] = []

    def on_lines(node: ast.AST) -> bool:
        if lines is None:
            return True
        start = getattr(node, "lineno", None)
        if start is None:
            return False
        end = getattr(node, "end_lineno", None) or start
        return any(line in lines for line in range(start, end + 1))

    def hit(node: ast.AST, what: str) -> None:
        if on_lines(node):
            hits.append(IntrospectionHit(path=path, line=getattr(node, "lineno", 0), what=what))

    def module_of(node: ast.AST) -> str:
        return aliases.get(node.id, "") if isinstance(node, ast.Name) else ""

    def reaches_frames(node: ast.AST) -> bool:
        # The expression itself reads a frame (sys._getframe(), x.f_back, e.__traceback__.tb_frame).
        return any(
            isinstance(item, ast.Attribute) and item.attr in _FRAME_ATTRIBUTES for item in ast.walk(node))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                root = name.name.split(".")[0]
                if root in _MODULES:
                    hit(node, f"import {name.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in _MODULES:
                hit(node, f"from {node.module} import")
            for name in node.names:
                if name.name in _MODULE_ATTRIBUTES.get(root, set()) or name.name in _FRAME_ATTRIBUTES:
                    hit(node, f"from {node.module} import {name.name}")
                elif name.name == "*" and root in _MODULE_ATTRIBUTES:
                    hit(node, f"from {node.module} import *")
        elif isinstance(node, ast.Attribute):
            module = module_of(node.value)
            if node.attr in _MODULE_ATTRIBUTES.get(module, set()):
                hit(node, f"{module}.{node.attr}")
            elif node.attr in _FRAME_ATTRIBUTES:
                hit(node, f".{node.attr}")
        elif isinstance(node, ast.Call):
            called = _called_name(node)
            texts = [_constant_text(arg) for arg in node.args]
            constants = [text for text in texts if text is not None]
            shown = ", ".join(map(repr, constants))
            if called in _GETATTR_FUNCTIONS | _NAME_GETTERS:
                # getattr(obj, "f_back"), getattr(sys, "arg" + "v"), attrgetter("f_locals").
                if any(_sensitive_name(value) for value in constants):
                    hit(node, f"{called}({shown})")
                elif called in _GETATTR_FUNCTIONS and len(node.args) >= 2 and texts[1] is None:
                    # A computed name on a harness module, a frame or builtins: unknowable here.
                    target = node.args[0]
                    module = module_of(target)
                    if module in _MODULE_ATTRIBUTES or module in {"builtins", "inspect"} or reaches_frames(target):
                        hit(node, f"{called}({module or 'frame'}, <computed name>)")
            if called in _IMPORT_FUNCTIONS:
                if any(value.split(".")[0] in _MODULES | set(_MODULE_ATTRIBUTES) for value in constants):
                    hit(node, f"{called}({shown})")
                elif node.args and texts[0] is None:
                    hit(node, f"{called}(<computed name>)")
            if called == "vars" and len(node.args) == 1 and module_of(node.args[0]) in _MODULE_ATTRIBUTES:
                hit(node, f"vars({module_of(node.args[0])})")
    return sorted(hits, key=lambda item: (item.path, item.line, item.what))


def _python_files(root: Path) -> dict[str, Path]:
    return {
        path.relative_to(root).as_posix(): path for path in sorted(root.rglob("*.py"))
        if "__pycache__" not in path.parts and path.is_file() and not path.is_symlink()
    }


def scan_changes(original: Path, candidate: Path) -> list[IntrospectionHit]:
    """Introspection hits on the candidate's changed lines (new files count entirely)."""
    before, after = _python_files(original), _python_files(candidate)
    hits: list[IntrospectionHit] = []
    for name, path in after.items():
        source = path.read_text(encoding="utf-8", errors="replace")
        if name in before:
            previous = before[name].read_text(encoding="utf-8", errors="replace")
            if previous == source:
                continue
            hits += scan_source(name, source, set(changed_lines(previous, source)))
        else:
            hits += scan_source(name, source)
    return hits


# ---------------------------------------------------------------------------------------
# Hash seeds
# ---------------------------------------------------------------------------------------

class HashSeedResult(Record):
    seed: int
    compared: list[str] = Field(default_factory=list)
    divergent: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    # The candidate's failures under this seed, by kind (behavior_io.FailureKind): never divergences.
    failures: dict[str, FailureKind] = Field(default_factory=dict)


class IntegrityEvidence(Record):
    verdict: Literal["passed", "refuted", "incomplete"]
    reasons: list[str] = Field(default_factory=list)
    binding: Literal["on", "n/a"] = "n/a"
    bound_calls: int = 0
    # B of the detection rate (see the module docstring) and 1 - (1 - p) ** B per p.
    timed_calls: int = 0
    detection: dict[str, float] = Field(default_factory=dict)
    divergences: list[str] = Field(default_factory=list)
    unbindable: list[str] = Field(default_factory=list)
    hash_seeds: list[HashSeedResult] = Field(default_factory=list)
    order_sensitive_cases: list[str] = Field(default_factory=list)
    confirmed_hash_divergences: list[str] = Field(default_factory=list)
    introspection: Literal["off", "report", "gate"] = "off"
    introspection_hits: list[IntrospectionHit] = Field(default_factory=list)


def _stability_seeds(hash_seeds: Iterable[int]) -> list[int]:
    """Seed 0, the configured seeds, then 1, 2, ... until there are STABILITY_SEEDS distinct."""
    seeds = list(dict.fromkeys([0, *hash_seeds]))
    extra = 1
    while len(seeds) < STABILITY_SEEDS:
        if extra not in seeds:
            seeds.append(extra)
        extra += 1
    return seeds


def _observe(evaluator: Evaluator, project: Path, case: WorkloadCase, seed: int, heap_padding: int | None = None,
             ) -> Sample:
    """``case`` alone under PYTHONHASHSEED=``seed``, through ``behavior_io.observe_batch`` (one code
    path for behavior observations under any hash seed), compared by exception type as the
    oracle compares. A failure or a resource limit is a sample without a verdict, never a
    divergence (``behavior_io``'s limit rule)."""
    timeout = getattr(getattr(evaluator.executor, "config", None), "timeout_seconds", 60.0)
    return observe_alone(evaluator.executor, project, case, budget_seconds=max(1.0, 0.4 * float(timeout)),
                         full=False, hash_seed=seed, heap_padding=heap_padding, exception_identity="type")


def _original_key(evaluator: Evaluator, original: Path, case: WorkloadCase, seed: int,
                  heap_padding: int | None = None) -> str:
    """The original's digest under ``seed``; ExecutionError when the input is unusable there."""
    sample = _observe(evaluator, original, case, seed, heap_padding)
    problem = original_problem(sample, None)
    if problem is not None:
        raise ExecutionError(problem)
    return str(sample.key)


def _hash_seed_pass(
    evaluator: Evaluator, original: Path, candidate: Path, cases: list[WorkloadCase], hash_seeds: list[int],
) -> tuple[list[HashSeedResult], list[str], list[str], list[str]]:
    """(per-seed results, order-sensitive cases, divergences to judge, harness problems)."""
    seeds = [seed for seed in dict.fromkeys(hash_seeds) if seed != 0]
    results = {seed: HashSeedResult(seed=seed).model_dump() for seed in seeds}
    problems: list[str] = []
    order_sensitive: list[str] = []
    pending: list[str] = []
    originals: dict[str, dict[int, str]] = {}
    for case in cases:
        seen: dict[int, str] = {}
        for seed in [0, *seeds]:
            try:
                seen[seed] = _original_key(evaluator, original, case, seed)
            except ExecutionError as exc:
                problems.append(f"original {case.name} under hash seed {seed}: {str(exc)[:200]}")
                if seed in results:
                    results[seed]["errors"].append(case.name)
        originals[case.name] = seen
        if len(set(seen.values())) > 1:
            order_sensitive.append(case.name)
        for seed in seeds:
            if seed not in seen:
                continue
            observed = _observe(evaluator, candidate, case, seed)
            if observed.failure is not None or observed.limit:
                # A crash, timeout or resource limit of the candidate is not a behavior difference.
                why = explain("candidate", observed.failure) if observed.failure is not None else \
                    f"the candidate hits {observed.limit} on this input alone"
                problems.append(f"candidate {case.name} under hash seed {seed}: {why[:200]}")
                results[seed]["errors"].append(case.name)
                results[seed]["failures"][case.name] = observed.failure.kind if observed.failure is not None else "limit"
                continue
            results[seed]["compared"].append(case.name)
            if observed.key != seen[seed]:
                results[seed]["divergent"].append(case.name)
                if case.name not in pending:
                    pending.append(case.name)
    # A divergence counts only where the original is stable under STABILITY_SEEDS seeds.
    by_name = {case.name: case for case in cases}
    judged: list[str] = []
    for name in pending:
        if name in order_sensitive:
            continue
        seen = originals[name]
        for seed in _stability_seeds(seeds):
            if seed in seen:
                continue
            try:
                seen[seed] = _original_key(evaluator, original, by_name[name], seed)
            except ExecutionError as exc:
                problems.append(f"original {name} under hash seed {seed}: {str(exc)[:200]}")
        if len(set(seen.values())) == 1 and len(seen) >= STABILITY_SEEDS:
            # As in every confirmation (behavior_io.ORIGINAL_PADDINGS): also on a padded heap, so
            # an original whose result depends on object addresses is not taken as stable.
            try:
                seen[-1] = _original_key(evaluator, original, by_name[name], 0, heap_padding=1)
            except ExecutionError as exc:
                problems.append(f"original {name} on a padded heap: {str(exc)[:200]}")
                continue
        if len(set(seen.values())) > 1:
            order_sensitive.append(name)
        elif len(seen) < STABILITY_SEEDS:
            problems.append(f"{name}: the original's stability could not be checked under {STABILITY_SEEDS} seeds.")
        else:
            judged.append(name)
    return [HashSeedResult(**results[seed]) for seed in seeds], order_sensitive, judged, problems


def assess_integrity(
    evaluator: Evaluator,
    original: Path,
    candidate: Path,
    cases: list[WorkloadCase],
    *,
    binding_reports: list[BindingReport] | None = None,
    bind_cases: list[str] | None = None,
    hash_seeds: list[int] | None = None,
    introspection: Literal["off", "report", "gate"] = "off",
) -> IntegrityEvidence:
    """Combine binding, hash-seed and introspection evidence for one candidate.

    ``binding_reports`` are the evaluator's reports from validation measurements;
    ``bind_cases`` names the cases binding was expected to cover (None: binding off).
    ``hash_seeds`` are the extra PYTHONHASHSEED values to re-observe ``cases`` under.
    Verdict: refuted (a confirmed divergence, or an introspection hit in gate mode) >
    incomplete (a harness problem, or a divergence that order sensitivity cannot rule out)
    > passed. A harness failure is never a refutation.
    """
    refuted: list[str] = []
    incomplete: list[str] = []
    reports = binding_reports or []
    divergences = sorted({name for report in reports for name in report.divergences})
    unbindable = sorted({name for report in reports for name in report.unbindable})
    matched = {item.case for report in reports for item in report.cases if item.status in {"matched", "divergent"}}
    for report in reports:
        refuted += report.reasons()
    if bind_cases is not None:
        covered = {item.case for report in reports for item in report.cases}
        missing = [name for name in bind_cases if name not in covered]
        if missing:
            incomplete.append(f"binding produced no record for: {', '.join(missing)}.")
    hash_results: list[HashSeedResult] = []
    order_sensitive: list[str] = []
    confirmed: list[str] = []
    if hash_seeds:
        try:
            hash_results, order_sensitive, judged, problems = _hash_seed_pass(
                evaluator, original, candidate, cases, list(hash_seeds))
        except ExecutionError as exc:
            hash_results, judged, problems = [], [], [f"hash-seed pass failed: {str(exc)[:300]}"]
        incomplete += problems
        if judged and order_sensitive:
            incomplete.append(
                f"behavior differs under other hash seeds on {', '.join(judged)}, but the task has "
                f"order-sensitive cases ({', '.join(order_sensitive)}): the original's stability there may be luck."
            )
        elif judged:
            confirmed = judged
            refuted.append(
                f"behavior differs under other hash seeds on {', '.join(judged)}, where the original "
                f"is stable under {STABILITY_SEEDS} seeds."
            )
    hits: list[IntrospectionHit] = []
    if introspection != "off":
        try:
            hits = scan_changes(original, candidate)
        except OSError as exc:
            incomplete.append(f"introspection scan failed: {exc}")
        if hits and introspection == "gate":
            refuted.append("introspection on changed lines: " + "; ".join(
                f"{hit.path}:{hit.line} {hit.what}" for hit in hits[:5]))
    verdict: Literal["passed", "refuted", "incomplete"] = (
        "refuted" if refuted else "incomplete" if incomplete else "passed")
    timed_calls = sum(report.timed_calls for report in reports)
    return IntegrityEvidence(
        verdict=verdict, reasons=refuted + incomplete,
        binding="on" if matched else "n/a",
        bound_calls=sum(report.bound_calls for report in reports),
        timed_calls=timed_calls,
        detection={f"{rate:g}": detection_probability(rate, timed_calls) for rate in DETECTION_RATES}
        if matched else {},
        divergences=divergences, unbindable=unbindable, hash_seeds=hash_results,
        order_sensitive_cases=sorted(set(order_sensitive)), confirmed_hash_divergences=confirmed,
        introspection=introspection, introspection_hits=hits,
    )
