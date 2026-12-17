"""Non-LLM performance diagnosis of the original, briefed to the model before the first call.

Three cheap sources, joined per line:

- an AST scan of the editable files for known cost patterns (membership tests on lists inside
  loops, nested loops over one sequence, whole-sequence sort/min/max/sum/count/index inside a
  loop, list.remove/insert(0)/pop(0) in loops, string += in loops, slicing copies in loops,
  inner loops that restart from a constant, unmemoized recursion with overlapping calls,
  n x n tables), each with the line, why it costs and a typical fix with its preconditions;
- the cProfile hotspots the run already measured (function level);
- optionally, a line-hit profile of ONE call of the original on a moderate generated input
  (worker action ``line_profile``) and the empirical growth of the original's time over a
  doubling ladder of sizes, ONE call per size (worker action ``growth``).

Everything is advisory: it never gates a candidate, and the timings are never reported numbers.
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llmopt.domain import domain_case
from llmopt.errors import ExecutionError
from llmopt.execution import Executor
from llmopt.models import TaskSpec, WorkloadCase
from llmopt.paths import contained_path

SET_LIKE_CALLS = {"set", "frozenset", "dict", "Counter", "defaultdict", "OrderedDict"}
SCAN_CALLS = {"sorted", "min", "max", "sum", "any", "all", "list", "tuple", "set", "reversed"}
SHIFT_METHODS = {"remove": "list.remove", "index": "list.index", "count": "list.count"}
MAX_FINDINGS = 8

PATTERNS: dict[str, tuple[str, str, str]] = {
    # pattern: (title, why it costs, typical fix)
    "membership_scan": (
        "membership test on a sequence inside a loop",
        "`x in seq` scans seq element by element (O(len(seq))) on every iteration.",
        "Build a set (or dict of counts) once before the loop and test membership there. Precondition: "
        "elements must be hashable; equal int/float values (1 == 1.0) hash alike, so semantics match, "
        "but unhashable elements (lists) raise TypeError in a set and need a fallback scan.",
    ),
    "pair_enumeration": (
        "nested loops over the same sequence (all pairs)",
        "Every pair of positions is visited: O(n^2) comparisons (O(n^3) for triples).",
        "Use sorting with two pointers, a hash set/dict of seen values, prefix counts, or a merge-sort "
        "style count. Keep what the original returns on ties and early exits (which pair is found first).",
    ),
    "equality_join": (
        "nested loops comparing elements of two sequences",
        "Every element of one sequence is compared with every element of the other: O(n*m).",
        "Index one side in a set/dict once (a hash join) and look the other side up. Preconditions: "
        "hashable elements (unhashable ones such as lists need a fallback), the same early exit, and the "
        "same element kept when equal values differ in type (1 and 1.0).",
    ),
    "loop_invariant": (
        "loop-invariant work recomputed on every iteration",
        "The expression does not depend on the loop variable, so every iteration repeats identical work.",
        "Compute it once before the loop (keep the final value the original returns, including for an "
        "empty loop).",
    ),
    "scan_in_loop": (
        "whole-sequence scan or sort inside a loop",
        "sorted/min/max/sum/count/index over a whole sequence costs O(n) or O(n log n) per iteration.",
        "Compute it once outside the loop, maintain it incrementally, or use a heap / sorted order. "
        "min/max/index return the FIRST of equal elements: keep that choice.",
    ),
    "shift_in_loop": (
        "element removal or front insertion inside a loop",
        "list.remove/insert(0, x)/pop(0)/del seq[0] shift every later element: O(n) per call.",
        "Build a new list in one pass, use collections.deque for front operations, or mark and filter. "
        "If the original mutates its argument, the rewrite must leave the argument in the same final state.",
    ),
    "string_concat": (
        "string built with += inside a loop",
        "Each += may copy the whole string: O(n^2) characters copied.",
        "Collect the parts in a list and ''.join them once.",
    ),
    "slice_copy": (
        "slicing inside a loop",
        "seq[a:b] copies b - a elements on every iteration.",
        "Compare or iterate by index, use str.startswith/find with offsets, or precompute.",
    ),
    "restarting_inner_loop": (
        "inner loop restarts from a constant on every outer iteration",
        "The inner loop recomputes a running value (sum, product, primality, divisors) from scratch: "
        "O(n^2) total work for what one running value or a sieve gives in O(n) or O(n log log n).",
        "Carry the running value across outer iterations, or precompute with a sieve / prefix table.",
    ),
    "unmemoized_recursion": (
        "recursion with overlapping subproblems and no memoization",
        "The function calls itself more than once per call on overlapping arguments: exponential time.",
        "Memoize (functools.lru_cache on a helper) or compute bottom-up iteratively. Keep the results for "
        "small and edge arguments (0, 1, negative) exactly as the original returns them.",
    ),
    "square_table": (
        "n x n table",
        "A table of n*n entries costs O(n^2) time and memory to allocate even where few cells are used.",
        "Keep only the previous row/diagonal (rolling arrays) when the recurrence allows it.",
    ),
}


@dataclass
class Finding:
    pattern: str
    file: str
    line: int
    function: str
    code: str
    detail: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        title, why, fix = PATTERNS[self.pattern]
        item: dict[str, Any] = {
            "pattern": title, "file": self.file, "line": self.line, "function": self.function,
            "code": self.code, "why": why + (f" {self.detail}" if self.detail else ""), "typical_fix": fix,
        }
        if self.evidence:
            item["evidence"] = self.evidence
        return item


def _sequence_name(node: ast.expr) -> str | None:
    """The sequence a loop iterates over: x, enumerate(x), range(len(x)), range(a, len(x)), x[a:]."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Subscript):
        return _sequence_name(node.value)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in {"enumerate", "reversed", "iter"} and node.args:
            return _sequence_name(node.args[0])
        if node.func.id == "range" and node.args:
            bound = node.args[1] if len(node.args) >= 2 else node.args[0]
            return _bound_name(bound)
    return None


def _bound_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len" and node.args:
        return _sequence_name(node.args[0])
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.BinOp):
        return _bound_name(node.left) or _bound_name(node.right)
    return None


def _names(node: ast.AST) -> set[str]:
    return {item.id for item in ast.walk(node) if isinstance(item, ast.Name)}


def _stored(loop: ast.AST) -> set[str]:
    """Names assigned anywhere inside a loop: they may change per iteration."""
    return {item.id for item in ast.walk(loop) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)}


def _starts_constant(node: ast.expr) -> bool:
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range"):
        return False
    if len(node.args) == 1:
        return True
    return isinstance(node.args[0], ast.Constant)


class _Scanner(ast.NodeVisitor):
    def __init__(self, path: str, lines: list[str]) -> None:
        self.path, self.lines = path, lines
        self.findings: list[Finding] = []
        self.loops: list[ast.AST] = []
        self.function = "<module>"
        self.set_like: set[str] = set()
        self.strings: set[str] = set()

    def add(self, pattern: str, node: ast.AST, detail: str = "") -> None:
        line = getattr(node, "lineno", 0)
        if any(item.pattern == pattern and item.line == line for item in self.findings):
            return
        code = self.lines[line - 1].strip() if 0 < line <= len(self.lines) else ""
        self.findings.append(Finding(pattern, self.path, line, self.function, code[:160], detail))

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        saved = (self.function, self.loops, self.set_like, self.strings)
        self.function, self.loops = node.name, []
        self.set_like, self.strings = set(), set()
        for item in ast.walk(node):
            if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
                value, target = item.value, item.targets[0].id
                if isinstance(value, (ast.Set, ast.Dict, ast.SetComp, ast.DictComp)) or (
                    isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in SET_LIKE_CALLS
                ):
                    self.set_like.add(target)
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    self.strings.add(target)
        self._recursion(node)
        self._square_table(node)
        self.generic_visit(node)
        self.function, self.loops, self.set_like, self.strings = saved

    visit_AsyncFunctionDef = visit_FunctionDef

    def _recursion(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        decorators = set().union(*(_names(item) for item in node.decorator_list)) | {
            item.attr for decorator in node.decorator_list for item in ast.walk(decorator)
            if isinstance(item, ast.Attribute)
        }
        if decorators & {"lru_cache", "cache"}:
            return
        calls = [item for item in ast.walk(node) if isinstance(item, ast.Call)
                 and isinstance(item.func, ast.Name) and item.func.id == node.name]
        if len(calls) >= 2:
            self.add("unmemoized_recursion", calls[0], f"{node.name} calls itself {len(calls)} times per call.")

    def _square_table(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for item in ast.walk(node):
            if isinstance(item, ast.ListComp) and isinstance(item.elt, ast.ListComp):
                self.add("square_table", item)

    def _loop(self, node: ast.For | ast.While | ast.comprehension, sequence: str | None) -> None:
        outer = [loop for loop in self.loops if isinstance(loop, ast.For)]
        if isinstance(node, ast.For) and sequence is not None:
            for parent in outer:
                assert isinstance(parent, ast.For)
                if _sequence_name(parent.iter) == sequence:
                    depth = 1 + sum(1 for loop in outer if isinstance(loop, ast.For)
                                    and _sequence_name(loop.iter) == sequence)
                    self.add("pair_enumeration", node, f"Here {depth} nested loops run over {sequence}: "
                             f"O(n^{depth}).")
                    break
        if isinstance(node, ast.For) and sequence is not None and outer:
            parent_sequences = {_sequence_name(loop.iter) for loop in outer if isinstance(loop, ast.For)}
            if sequence not in parent_sequences and None not in parent_sequences and any(
                isinstance(item, ast.Compare) and any(isinstance(op, ast.Eq) for op in item.ops)
                for item in ast.walk(node)
            ):
                self.add("equality_join", node)
        if isinstance(node, ast.For) and outer and _starts_constant(node.iter):
            targets = set().union(*(_names(loop.target) for loop in outer if isinstance(loop, ast.For)))
            if _names(node.iter) & targets:
                self.add("restarting_inner_loop", node)

    def visit_For(self, node: ast.For) -> None:
        self.visit(node.iter)
        self._loop(node, _sequence_name(node.iter))
        self.loops.append(node)
        for item in node.body + node.orelse:
            self.visit(item)
        self.loops.pop()

    def visit_While(self, node: ast.While) -> None:
        self.loops.append(node)
        self.generic_visit(node)
        self.loops.pop()

    def _comprehension(self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp) -> None:
        for generator in node.generators:
            self.visit(generator.iter)
            if self.loops and _starts_constant(generator.iter):
                targets = set().union(*(_names(loop.target) for loop in self.loops if isinstance(loop, ast.For)))
                if _names(generator.iter) & targets:
                    self.add("restarting_inner_loop", node)
        outer_targets = set().union(*(_names(loop.target) | _stored(loop) for loop in self.loops
                                      if isinstance(loop, ast.For)))
        outer_targets |= set().union(*(_stored(loop) for loop in self.loops if isinstance(loop, ast.While)))
        own_targets = set().union(*(_names(generator.target) for generator in node.generators))
        if outer_targets and not ((_names(node) - own_targets) & outer_targets):
            self.add("loop_invariant", node)
        self.loops.append(node)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        for generator in node.generators:
            for condition in generator.ifs:
                self.visit(condition)
        self.loops.pop()

    visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _comprehension

    def visit_Compare(self, node: ast.Compare) -> None:
        if self.loops:
            for operator, right in zip(node.ops, node.comparators, strict=True):
                if isinstance(operator, (ast.In, ast.NotIn)) and isinstance(right, (ast.Name, ast.Attribute, ast.Subscript)):
                    name = right.id if isinstance(right, ast.Name) else None
                    if name not in self.set_like and name not in self.strings:
                        self.add("membership_scan", node)
                elif isinstance(operator, (ast.In, ast.NotIn)) and isinstance(right, (ast.List, ast.ListComp)):
                    self.add("membership_scan", node)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if self.loops:
            func = node.func
            if isinstance(func, ast.Name) and func.id in SCAN_CALLS and len(node.args) == 1 and isinstance(
                node.args[0], (ast.Name, ast.Subscript, ast.Attribute)
            ) and func.id not in {"list", "tuple", "set", "reversed"}:
                self.add("scan_in_loop", node, f"Here: {func.id}() over a whole sequence.")
            if isinstance(func, ast.Attribute):
                if func.attr == "sort":
                    self.add("scan_in_loop", node, "Here: .sort() inside the loop.")
                elif func.attr in {"index", "count"} and node.args:
                    self.add("scan_in_loop", node, f"Here: .{func.attr}() scans the sequence.")
                elif func.attr == "remove":
                    self.add("shift_in_loop", node, "Here: .remove() searches and shifts.")
                elif func.attr == "insert" and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0:
                    self.add("shift_in_loop", node, "Here: .insert(0, ...).")
                elif func.attr == "pop" and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == 0:
                    self.add("shift_in_loop", node, "Here: .pop(0).")
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        if self.loops and any(isinstance(target, ast.Subscript) for target in node.targets):
            self.add("shift_in_loop", node, "Here: del seq[i].")
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if self.loops and isinstance(node.op, ast.Add) and isinstance(node.target, ast.Name) and (
            node.target.id in self.strings
        ):
            self.add("string_concat", node)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self.loops and isinstance(node.slice, ast.Slice) and isinstance(node.ctx, ast.Load):
            self.add("slice_copy", node)
        self.generic_visit(node)


def scan_source(path: str, source: str) -> list[Finding]:
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError:
        return []
    scanner = _Scanner(path, source.splitlines())
    scanner.visit(tree)
    return scanner.findings


def _function_spans(source: str) -> list[tuple[str, int, int]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    return [
        (node.name, min([node.lineno] + [item.lineno for item in node.decorator_list]), node.end_lineno or node.lineno)
        for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def diagnose(
    task: TaskSpec, original: Path, profile: dict[str, Any] | None = None,
    line_profile: dict[str, Any] | None = None,
) -> list[Finding]:
    """AST findings in the editable files, ranked by measured cost when a profile is available."""
    findings: list[Finding] = []
    hotspots = (profile or {}).get("hotspots", []) if isinstance(profile, dict) else []
    hits = {(item["file"], item["line"]): item["hits"] for item in (line_profile or {}).get("lines", [])}
    total_hits = max(1, int((line_profile or {}).get("events") or sum(hits.values()) or 1))
    for name in task.project.editable:
        path = contained_path(original, name, must_exist=True)
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        spans = _function_spans(source)
        top = max((item.get("cumulative_seconds", 0.0) for item in hotspots if item.get("file") == name), default=0.0)
        for finding in scan_source(name, source):
            for function, start, end in spans:
                if start <= finding.line <= end and function == finding.function:
                    entry = next((item for item in hotspots if item.get("file") == name
                                  and start <= item.get("line", -1) <= end), None)
                    if entry is not None and top > 0:
                        finding.evidence["function_share_of_profile"] = round(entry["cumulative_seconds"] / top, 3)
            line_hits = hits.get((name, finding.line))
            if line_hits:
                finding.evidence["line_hits"] = line_hits
                finding.evidence["share_of_line_events"] = round(line_hits / total_hits, 3)
            findings.append(finding)
    findings.sort(key=lambda item: (-item.evidence.get("line_hits", 0),
                                    -item.evidence.get("function_share_of_profile", 0), item.line))
    return findings


# ---------------------------------------------------------------- growth and line profile

def growth_cases(task: TaskSpec, *, start: int = 16) -> list[WorkloadCase]:
    """The typical kind on a size ladder: doubling for wide domains, evenly spaced for narrow ones."""
    domain = task.workload.domain
    if domain is None:
        return []
    low = max(domain.min_size, 1)
    if domain.max_size <= 64:  # exponential-cost domains (fib(n)): small integer steps
        step = max(1, (domain.max_size - low) // 8)
        sizes = list(range(low, domain.max_size + 1, step))
    else:
        sizes, size = [], max(low, start)
        while size <= domain.max_size:
            sizes.append(size)
            size *= 2
    return [domain_case(domain, size=size, kind=domain.kinds[0], seed=0) for size in sizes]


def fit_growth(points: list[dict[str, Any]], size_key: str, *, min_seconds: float = 2e-4) -> dict[str, Any] | None:
    usable = [(float(item["params"][size_key]), float(item["seconds"])) for item in points
              if item.get("seconds", 0) >= min_seconds and float(item["params"].get(size_key, 0)) > 0]
    usable = usable[-4:]
    if len(usable) < 3:
        return None
    xs = [math.log(size) for size, _ in usable]
    ys = [math.log(seconds) for _, seconds in usable]
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator <= 0:
        return None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denominator
    sizes = [size for size, _ in usable]
    result: dict[str, Any] = {"exponent": round(slope, 2), "sizes": [int(size) for size in sizes],
                              "seconds": [round(seconds, 6) for _, seconds in usable]}
    steps = [b - a for a, b in zip(sizes, sizes[1:], strict=False)]
    if steps and max(steps) <= 16:  # integer-step ladder: also report the per-step factor
        ratio = math.exp((ys[-1] - ys[0]) / (sizes[-1] - sizes[0]))
        result["factor_per_unit"] = round(ratio, 3)
    return result


def growth_summary(fit: dict[str, Any] | None, size_key: str, *, subject: str = "the original") -> str | None:
    if fit is None:
        return None
    points = ", ".join(f"{size_key}={size}: {seconds:.3g} s" for size, seconds in zip(fit["sizes"], fit["seconds"],
                                                                                      strict=True))
    text = f"one call of {subject}: {points} -> time grows ~{size_key}^{fit['exponent']:.1f}"
    if "factor_per_unit" in fit and fit["factor_per_unit"] > 1.2:
        text += f" (x{fit['factor_per_unit']:.2f} per +1 of {size_key}: exponential)"
    return text + " (one timing per size on a shared host; advisory)."


def _profile_case(task: TaskSpec, points: list[dict[str, Any]], *, target_seconds: float) -> WorkloadCase | None:
    domain = task.workload.domain
    if domain is None:
        return None
    fitting = [item for item in points if item.get("seconds", 0) <= target_seconds]
    chosen = fitting[-1] if fitting else (points[0] if points else None)
    if chosen is None:
        return None
    return WorkloadCase(name=chosen["case"], params=chosen["params"])


def advise(
    executor: Executor, original: Path, task: TaskSpec, profile: dict[str, Any] | None, *,
    budget_seconds: float = 6.0, line_profile: bool = True, contract: Any = None, heldout: Any = None,
) -> dict[str, Any]:
    """Growth + line profile (one cheap worker call each) + AST diagnosis. Worker failures leave
    the advice partial, never the run broken. ``heldout`` (heldout.py): the growth ladder avoids
    the referee's reserved inputs."""
    notes: list[str] = []
    domain = task.workload.domain
    points: list[dict[str, Any]] = []
    fit = None
    cases = growth_cases(task)
    if heldout is not None and cases:
        try:
            cases = heldout.screen(executor, original, cases, role="avoid").cases
        except ExecutionError as exc:
            notes.append(f"held-out screen unavailable: {str(exc)[:200]}")
    if cases and domain is not None:
        try:
            response = executor.run(original, "growth", {
                "cases": [case.model_dump() for case in cases], "budget_seconds": budget_seconds / 2,
                "stop_after_seconds": min(0.25, budget_seconds / 8),
            }, timeout=budget_seconds + 15)
            points = list(response.get("points", []))
            fit = fit_growth(points, domain.size)
        except ExecutionError as exc:
            notes.append(f"growth unavailable: {str(exc)[:200]}")
    lines: dict[str, Any] | None = None
    if line_profile:
        case = _profile_case(task, points, target_seconds=0.02) if domain is not None else task.workload.search[0]
        if case is not None:
            try:
                lines = executor.run(original, "line_profile", {
                    "case": case.model_dump(), "files": list(task.project.editable), "max_events": 3_000_000,
                }, timeout=budget_seconds + 15)
                lines = {"case": case.name, "params": case.params, "lines": lines.get("lines", []),
                         "events": lines.get("events", 0), "truncated": bool(lines.get("truncated"))}
            except ExecutionError as exc:
                notes.append(f"line profile unavailable: {str(exc)[:200]}")
    findings = diagnose(task, original, profile, lines)
    advice = {
        "findings": [item.as_dict() for item in findings[:MAX_FINDINGS]],
        "growth": fit, "growth_summary": growth_summary(fit, domain.size) if domain is not None else None,
        "growth_points": points, "line_profile": lines, "notes": notes,
    }
    if contract is not None:
        advice["contract_notes"] = contract_notes(findings, contract)
    return advice


def contract_notes(findings: list[Finding], contract: Any) -> list[str]:
    """Join a finding's typical fix with contract facts that constrain it."""
    notes = []
    patterns = {item.pattern for item in findings}
    facts = list(getattr(contract, "facts", []))
    unhashable = [fact for fact in facts if fact.kind == "input" and fact.check.get("unhashable")]
    mixed = [fact for fact in facts if fact.kind == "input" and fact.check.get("mixed")]
    unstable = [fact for fact in facts if fact.kind == "ties" and fact.check.get("claim") == "not_stable"]
    mutation = [fact for fact in facts if fact.kind == "mutation" and fact.check.get("claim") == "sometimes"]
    if patterns & {"membership_scan", "pair_enumeration"} and unhashable:
        notes.append(f"A set/dict rewrite must handle unhashable elements ({unhashable[0].id}).")
    if patterns & {"membership_scan", "pair_enumeration", "scan_in_loop"} and mixed:
        notes.append(f"Inputs mix equal int and float values ({mixed[0].id}): keep which element is returned "
                     "and its type.")
    if unstable:
        notes.append(f"Do not replace the sort with sorted()/list.sort() blindly: the original's tie order is not "
                     f"stable ({unstable[0].id}).")
    if mutation and patterns & {"shift_in_loop", "scan_in_loop", "membership_scan"}:
        notes.append(f"The original modifies its argument ({mutation[0].id}): the rewrite must leave it in the same "
                     "final state.")
    return notes


def to_context(advice: dict[str, Any], original: Path | None = None, task: TaskSpec | None = None,
               *, max_findings: int = MAX_FINDINGS) -> dict[str, Any]:
    """What the model sees: findings with evidence, the growth summary and contract notes."""
    result: dict[str, Any] = {
        "about": ("Non-LLM diagnosis of the ORIGINAL: static cost patterns joined with its measured profile. "
                  "Hints, not requirements: check each fix's preconditions against behavior_contract."),
        "findings": advice.get("findings", [])[:max_findings],
    }
    if advice.get("growth_summary"):
        result["growth"] = advice["growth_summary"]
    if advice.get("contract_notes"):
        result["contract_notes"] = advice["contract_notes"]
    return result


def line_profile_context(
    advice: dict[str, Any], original: Path, task: TaskSpec, *, limit: int = 8, subject: str = "the original",
) -> dict[str, Any] | None:
    profile = advice.get("line_profile")
    if not profile or not profile.get("lines"):
        return None
    sources: dict[str, list[str]] = {}
    for name in task.project.editable:
        try:
            sources[name] = contained_path(original, name, must_exist=True).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            sources[name] = []
    total = max(1, int(profile.get("events") or 1))
    lines = []
    for item in profile["lines"][:limit]:
        text = sources.get(item["file"], [])
        code = text[item["line"] - 1].strip() if 0 < item["line"] <= len(text) else ""
        lines.append({"file": item["file"], "line": item["line"], "hits": item["hits"],
                      "share": round(item["hits"] / total, 3), "code": code[:160]})
    params = {key: value for key, value in profile.get("params", {}).items() if key != "seed"}
    return {
        "about": f"Executed-line counts of ONE call of {subject} (line hits, not seconds).",
        "input": params, "lines": lines, "truncated": profile.get("truncated", False),
    }


PARENT_HOTSPOTS = 5


def parent_profile(
    advice: dict[str, Any], root: Path, task: TaskSpec, *, original_growth: dict[str, Any] | None = None,
    hotspots: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """What a refine call sees about the candidate it refines (v2 ``parent_profile``): ``advise``
    run on the candidate's own code (``root``), so the growth, the hot lines and the static
    findings describe where its time goes now, not where the original's went."""
    subject = "best_so_far"
    profile: dict[str, Any] = {
        "about": ("Non-LLM measurement of best_so_far (the candidate to refine), not of the original: how its "
                  "cost grows, its executed lines and its hotspots. Its per-case timings are in previous_attempts."),
    }
    domain = task.workload.domain
    growth = growth_summary(advice.get("growth"), domain.size, subject=subject) if domain is not None else None
    if growth is not None:
        if original_growth is not None and domain is not None:
            growth += f" The original grows ~{domain.size}^{original_growth['exponent']:.1f}."
        profile["growth"] = growth
    if advice.get("findings"):
        profile["findings"] = advice["findings"][:3]
    if advice.get("contract_notes"):
        profile["contract_notes"] = advice["contract_notes"]
    lines = line_profile_context(advice, root, task, subject=subject)
    if lines is not None:
        profile["line_profile"] = lines
    if hotspots:
        profile["hotspots"] = [{key: item[key] for key in ("function", "file", "line", "calls", "cumulative_seconds")
                                if key in item} for item in hotspots[:PARENT_HOTSPOTS]]
    return profile
