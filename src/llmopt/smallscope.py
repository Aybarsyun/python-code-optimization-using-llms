"""Small-scope completeness: a bounded proof of equal behavior for comparison-only code.

If code only compares elements with each other, its behavior on an input depends only on the
input's shape and the weak order (ordered set partition) of its elements, not on the values.
Running both versions on every weak order of every shape up to size k, with rank proxies in
place of the elements, then proves equal behavior on every input up to size k whose elements
are totally preordered (Bernardy, Jansson & Claessen, ESOP 2010; Wolper, POPL 1986; the 0-1
principle). Python is untyped, so the premise is checked, not assumed:

- statically (``static_gate``): a conservative AST allowlist of what comparison-only code may
  contain, on both versions;
- dynamically (``llmopt.runtime.proxies``): proxies record every operation and raise on
  anything but a comparison; a second pass in a fresh process and another order compares
  digest by digest (state carried across calls). Hashing an element is not a comparison and no
  finite set of hash functions stands for every real one (tuple keys, computed keys, set
  iteration order), so any input that hashes an element caps the tier at L2.

Tiers: L3 (proof up to k), L2 (bounded lattice evidence: every assignment of a small value
lattice up to a size), L1 (none).
A difference counts only after it is confirmed with real values in fresh worker processes, on an
input whose element types at each element path match an input the domain generates (no float
where the domain emits only ints), so neither a harness error nor an illegal input becomes a
refutation. Claims are relative to the domain: shapes it generates up to size k, element types it
emits per path. Threat model: plausible rewrites, not code written
to attack the checker.
"""
from __future__ import annotations

import ast
import itertools
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from llmopt.behavior_io import (
    CandidateFailure, Confirmation, Confirmed, Failure, OriginalUnusable, Sample, confirm_difference, normal_form,
    resource_limit,
)
from llmopt.errors import ExecutionError
from llmopt.models import Record, TaskSpec
from llmopt.paths import tree_hashes

Tier = Literal["L3", "L2", "L1"]
Source = Literal["enumeration", "second-pass", "lattice", "beyond-k", "provenance", "domain"]
SUPPORTED_FAMILIES = ("number", "list")
HASH_REASON = ("an element is hashed (set, dict, lookup): a hash is not a comparison and no finite set of hash "
               "functions stands for every real one, so this is evidence, not proof")


class SmallScopeSettings(Record):
    # Proxy inputs per version and pass. k is the largest domain size whose cumulative input
    # count fits; an explicit k is clamped to it, never enumerated beyond.
    max_inputs: int = 60_000
    k: int | None = None
    lattice_inputs: int = 20_000
    lattice_max_size: int = 8
    beyond_inputs: int = 2_000
    beyond_max_size: int = 40
    # Generator samples mined for equal-but-distinct element values (1, 1.0, True, -0.0).
    value_samples: int = 1_000
    skeleton_seeds: int = 32
    chunk: int = 256
    seed: int = 0
    worker_timeout_seconds: float = 900.0
    max_seconds: float = 3_600.0
    max_drilldowns: int = 6
    max_confirmations: int = 8
    stop_on_refutation: bool = True
    # Off only in tests that show a dynamic layer catches what the static gate also bans.
    static_gate: bool = True


class SmallScopeCounterexample(Record):
    source: Source
    call: str
    arguments: str
    field: str
    expected: str
    actual: str
    size: int | None = None


class SmallScopeEvidence(Record):
    tier: Tier
    # The tier the premise checks alone reached; tier is L1 when refuted.
    premise_tier: Tier
    k: int | None
    inputs: int
    ops: list[str]
    premise_violation: str | None
    refuted: bool
    counterexample: SmallScopeCounterexample | None
    complete: bool
    provenance: dict[str, Any]
    lattice: dict[str, Any]
    beyond_k: dict[str, Any]
    gate: dict[str, list[str]]
    reasons: list[str]
    soundness_alarm: bool
    seconds: float
    errors: list[str]


# ---------------------------------------------------------------------------------------
# Static gate
# ---------------------------------------------------------------------------------------

ALLOWED_IMPORTS: dict[str, frozenset[str] | None] = {
    # Comparisons, getters and integer arithmetic. Not is_/is_not (proxies cannot model
    # identity), truediv/pow (float), mod/imod ('' % x), length_hint (swallows TypeError),
    # methodcaller/call (calls by name).
    "operator": frozenset({
        "lt", "le", "gt", "ge", "eq", "ne", "itemgetter", "attrgetter", "add", "sub", "mul",
        "floordiv", "neg", "pos", "abs", "index", "and_", "or_", "xor", "invert", "lshift",
        "rshift", "not_", "truth", "contains", "countOf", "indexOf", "getitem", "concat", "iadd",
        "isub", "imul", "ifloordiv", "iconcat", "iand", "ior", "ixor", "ilshift", "irshift",
    }),
    "functools": frozenset({"reduce", "partial", "cmp_to_key"}),
    "heapq": frozenset({
        "heappush", "heappop", "heapify", "heapreplace", "heappushpop", "nlargest", "nsmallest", "merge",
    }),
    "bisect": frozenset({"bisect", "bisect_left", "bisect_right", "insort", "insort_left", "insort_right"}),
    "itertools": frozenset({
        "accumulate", "batched", "chain", "combinations", "combinations_with_replacement", "compress",
        "count", "cycle", "dropwhile", "filterfalse", "groupby", "islice", "pairwise", "permutations",
        "product", "repeat", "starmap", "takewhile", "tee", "zip_longest",
    }),
    "collections": frozenset({"deque", "Counter", "defaultdict", "OrderedDict"}),
    # Any typing name, but only inside annotations (typing.Mapping.register(...) is code).
    "typing": None,
    "__future__": frozenset({"annotations"}),
}
BANNED_NAMES = frozenset({
    "id", "type", "isinstance", "issubclass", "getattr", "setattr", "delattr", "hasattr", "vars",
    "dir", "globals", "locals", "eval", "exec", "compile", "__import__", "hash", "open", "input",
    "breakpoint", "memoryview", "super", "object", "classmethod", "staticmethod", "property",
    "callable", "exit", "quit", "help", "sys", "inspect", "gc", "copy", "pickle", "weakref",
    "importlib", "builtins",
})
FLOAT_NAMES = frozenset({"float", "round", "pow", "complex"})
# Builtins that make strings. str and bytes hashes depend on PYTHONHASHSEED (fixed in every
# worker), so a set or dict of strings can iterate differently in production: strings may
# appear only as exception messages and constant return values.
STRING_NAMES = frozenset({"str", "repr", "format", "ascii", "chr", "bin", "hex", "oct", "bytes"})
ALLOWED_BUILTINS = frozenset({
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "frozenset", "int",
    "iter", "len", "list", "map", "max", "min", "next", "print", "range", "reversed", "set",
    "slice", "sorted", "str", "sum", "tuple", "zip", "chr", "ord", "bin", "hex", "oct", "repr",
    "format", "ascii", "bytes", "Exception", "ValueError", "IndexError", "KeyError", "TypeError",
    "StopIteration", "ZeroDivisionError", "ArithmeticError", "LookupError", "RuntimeError",
    "NotImplementedError", "AssertionError", "OverflowError", "True", "False", "None", "__name__",
})
FRAME_ATTRIBUTE = re.compile(r"^(gi|cr|ag|f|tb|co)_[a-z]+$")
SPECIAL_NAME = re.compile(r"__\w+__")
FORBIDDEN_STATEMENTS = (
    ast.ClassDef, ast.Try, ast.With, ast.AsyncWith, ast.AsyncFunctionDef, ast.AsyncFor, ast.Await,
    ast.Global, ast.Nonlocal, ast.Match,
) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())


@dataclass
class GateReport:
    reasons: list[str] = field(default_factory=list)
    stateful: list[str] = field(default_factory=list)
    max_constant: int = 0

    def add(self, reason: str) -> None:
        if reason not in self.reasons and len(self.reasons) < 40:
            self.reasons.append(reason)


def _frozen_literal(node: ast.expr | None) -> bool:
    """Immutable all the way down: ([],) is state, (1, 'a', None) is not."""
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float)
    if isinstance(node, ast.Tuple):
        return all(_frozen_literal(item) for item in node.elts)
    return False


def _simple_annotation(node: ast.expr) -> bool:
    for item in ast.walk(node):
        if isinstance(item, ast.Constant) and not (item.value is None or isinstance(item.value, str)):
            return False
        if not isinstance(item, (
            ast.Name, ast.Attribute, ast.Subscript, ast.Constant, ast.Tuple, ast.List, ast.BinOp,
            ast.BitOr, ast.Load, ast.Slice,
        )):
            return False
        if isinstance(item, ast.BinOp) and not isinstance(item.op, ast.BitOr):
            return False
    return True


def _constant_value(node: ast.expr, names: dict[str, int] | None = None) -> int | None:
    """Fold small integer constant expressions (1 << 4, 2 * 5, BLOCK * 2 with BLOCK = 4 bound
    only to constants) to find size thresholds."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name) and names and node.id in names:
        return names[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _constant_value(node.operand, names)
        return None if value is None else (-value if isinstance(node.op, ast.USub) else value)
    if isinstance(node, ast.BinOp):
        left, right = _constant_value(node.left, names), _constant_value(node.right, names)
        if left is None or right is None or abs(left) > 10**9 or abs(right) > 10**9:
            return None
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Mod):
                return left % right
            if isinstance(node.op, ast.LShift) and 0 <= right <= 64:
                return left << right
            if isinstance(node.op, ast.Pow) and 0 <= right <= 64:
                return int(left**right)
        except ZeroDivisionError:
            return None
    return None


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


def _scope_names(node: ast.AST) -> set[str]:
    """Names a module or function binds itself (not inside nested functions or classes).
    Comprehension targets count as bound in the enclosing scope, a harmless over-approximation."""
    names: set[str] = set()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        arguments = node.args
        for argument in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                         *[item for item in (arguments.vararg, arguments.kwarg) if item is not None]]:
            names.add(argument.arg)
        body: list[ast.AST] = [node.body] if isinstance(node, ast.Lambda) else list(node.body)
    else:
        body = list(getattr(node, "body", []))
    stack = list(body)
    while stack:
        item = stack.pop()
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(item.name)
            # Decorators, defaults and annotations run in this scope; the body does not.
            stack.extend(item.decorator_list)
            if not isinstance(item, ast.ClassDef):
                stack.extend([*item.args.defaults, *[d for d in item.args.kw_defaults if d is not None]])
            continue
        if isinstance(item, ast.Lambda):
            stack.extend([*item.args.defaults, *[d for d in item.args.kw_defaults if d is not None]])
            continue
        if isinstance(item, ast.Name) and not isinstance(item.ctx, ast.Load):
            names.add(item.id)
        elif isinstance(item, ast.alias):
            names.add((item.asname or item.name).split(".")[0])
        elif isinstance(item, ast.ExceptHandler) and item.name:
            names.add(item.name)
        elif isinstance(item, ast.MatchAs | ast.MatchStar) and item.name:
            names.add(item.name)
        stack.extend(ast.iter_child_nodes(item))
    return names


def _callables(tree: ast.Module) -> dict[str, list[ast.AST]]:
    """Names (matched by name, any scope) that may hold a user function, with the code that runs
    or is stored under them: every def, and every name assigned a value that contains a lambda
    or loads another such name (``g = lambda ...``, ``h = step``, ``d = defaultdict(step)``)."""
    found: dict[str, list[ast.AST]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found.setdefault(node.name, []).append(node)
    assignments: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for item in ast.walk(target):
                    if isinstance(item, ast.Name):
                        assignments.append((item.id, node.value))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            # fs.append(step), d.setdefault(k, step): a function stored by mutation.
            root: ast.expr = node.func.value
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if isinstance(root, ast.Name):
                assignments.append((root.id, ast.Tuple(elts=[*node.args, *[item.value for item in node.keywords]],
                                                       ctx=ast.Load())))
    changed = True
    while changed:
        changed = False
        for name, value in assignments:
            if any(value is item for item in found.get(name, [])):
                continue
            if any(isinstance(item, ast.Lambda) or isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)
                   and item.id in found for item in ast.walk(value)):
                found.setdefault(name, []).append(value)
                changed = True
    return found


def _recursion(tree: ast.Module, callables: dict[str, list[ast.AST]]) -> list[str] | None:
    """A cycle among the module's callables (by name, conservatively): f -> g -> f, a lambda
    that names itself, a function stored under a name its own body reads."""
    edges: dict[str, set[str]] = {}
    for name, nodes in callables.items():
        for node in nodes:
            used = {item.id for item in ast.walk(node) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)}
            edges.setdefault(name, set()).update(used & set(callables))
    state: dict[str, int] = {}
    path: list[str] = []

    def visit(name: str) -> list[str] | None:
        state[name] = 1
        path.append(name)
        for target in sorted(edges.get(name, ())):
            if state.get(target) == 1:
                return path[path.index(target):] + [target]
            if target not in state:
                found = visit(target)
                if found:
                    return found
        path.pop()
        state[name] = 2
        return None

    for name in sorted(edges):
        if name not in state:
            found = visit(name)
            if found:
                return found
    return None


def _parameters(arguments: ast.arguments) -> set[str]:
    return {item.arg for item in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                                   *[extra for extra in (arguments.vararg, arguments.kwarg) if extra is not None]]}


def _constant_names(tree: ast.Module) -> dict[str, int]:
    """Names (in any scope, matched by name) whose every binding is ``name = <integer constant
    expression>``, with the largest absolute value each is bound to. A loop target, an augmented
    assignment, a parameter or any other binding of the name disqualifies it."""
    values: dict[str, int] = {}
    constant_stores: dict[str, int] = {}
    stores: dict[str, int] = {}
    parameters: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            stores[node.id] = stores.get(node.id, 0) + 1
        elif isinstance(node, ast.arg):
            parameters.add(node.arg)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = _constant_value(node.value)
            if value is None:
                continue
            for target in targets:
                if isinstance(target, ast.Name):
                    constant_stores[target.id] = constant_stores.get(target.id, 0) + 1
                    values[target.id] = max(values.get(target.id, 0), abs(value))
    return {name: value for name, value in values.items()
            if stores.get(name) == constant_stores[name] and name not in parameters}


class _Gate(ast.NodeVisitor):
    def __init__(self, report: GateReport, label: str) -> None:
        self.report = report
        self.label = label
        self.depth = 0  # function bodies entered
        self.annotation = 0
        self.docstrings: set[int] = set()
        self.modules: dict[str, str] = {}  # local name -> module
        self.typing_members: set[str] = set()
        self.module_functions: set[str] = set()
        # Names bound at module level, and per enclosing function scope (innermost last): a
        # name bound in one function does not hide a builtin used in another.
        self.bound: set[str] = set()
        self.scopes: list[set[str]] = []
        self.attribute_values: set[int] = set()
        self.constants: dict[str, int] = {}
        self.string_ok = 0  # inside a raise statement or an assert message
        self.function_names: set[str] = set()
        self.returned: set[int] = set()  # string constants returned as they are
        self.callables: set[str] = set()
        self.parameters: list[set[str]] = []  # per enclosing def or lambda

    def reason(self, node: ast.AST, text: str) -> None:
        self.report.add(f"{self.label}:{getattr(node, 'lineno', 0)}: {text}")

    # -- module structure --
    def check_module(self, tree: ast.Module) -> None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                body = node.body
                if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                        and isinstance(body[0].value.value, str):
                    self.docstrings.add(id(body[0].value))
            if isinstance(node, ast.Attribute):
                self.attribute_values.add(id(node.value))
        self.bound = _scope_names(tree)
        self.constants = _constant_names(tree)
        self.function_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.callables = set(_callables(tree))
        cycle = _recursion(tree, _callables(tree))
        if cycle:
            # The recursion limit is a size threshold no small input reaches.
            self.reason(tree, f"recursion ({' -> '.join(cycle)}): the recursion limit is a hidden size threshold")
        for index, statement in enumerate(tree.body):
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(statement, ast.FunctionDef):
                self.module_functions.add(statement.name)
                continue
            if index == 0 and isinstance(statement, ast.Expr) and id(statement.value) in self.docstrings:
                continue
            if isinstance(statement, ast.Assign) and all(isinstance(target, ast.Name) for target in statement.targets) \
                    and _frozen_literal(statement.value):
                continue
            if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) \
                    and _frozen_literal(statement.value):
                continue
            # Every other statement at module level runs at import and can create state
            # (if True: x = [], for x in [[]]: pass, (x := []), Mapping.register(...)).
            self.reason(statement, f"module-level {type(statement).__name__} statement")
            for item in ast.walk(statement):
                if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
                    self.report.stateful.append(item.id)
        self.visit(tree)

    # -- generic --
    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, FORBIDDEN_STATEMENTS):
            self.reason(node, f"{type(node).__name__} is not allowed")
        super().generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.decorator_list:
            self.reason(node, "decorators are not allowed")
        self.check_arguments(node.args, node)
        if node.returns is not None:
            self.visit_annotation(node.returns)
        for item in node.decorator_list:
            self.visit(item)
        self.depth += 1
        self.scopes.append(_scope_names(node))
        self.parameters.append(_parameters(node.args))
        for statement in node.body:
            self.visit(statement)
        self.parameters.pop()
        self.scopes.pop()
        self.depth -= 1

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.check_arguments(node.args, node)
        self.depth += 1
        self.scopes.append(_scope_names(node))
        self.parameters.append(_parameters(node.args))
        self.visit(node.body)
        self.parameters.pop()
        self.scopes.pop()
        self.depth -= 1

    def is_bound(self, name: str) -> bool:
        return name in self.bound or any(name in scope for scope in self.scopes)

    def check_arguments(self, arguments: ast.arguments, node: ast.AST) -> None:
        for default in [*arguments.defaults, *[item for item in arguments.kw_defaults if item is not None]]:
            if not _frozen_literal(default):
                self.reason(node, "default argument values must be immutable literals")
            self.visit(default)
        for argument in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                         *[item for item in (arguments.vararg, arguments.kwarg) if item is not None]]:
            if SPECIAL_NAME.fullmatch(argument.arg):
                self.reason(node, f"special name {argument.arg}")
            if argument.annotation is not None:
                self.visit_annotation(argument.annotation)

    def visit_annotation(self, node: ast.expr) -> None:
        if not _simple_annotation(node):
            self.reason(node, "annotations may only name types")
        self.annotation += 1
        self.visit(node)
        self.annotation -= 1

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        self.visit_annotation(node.annotation)
        if node.value is not None:
            self.visit(node.value)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name not in ALLOWED_IMPORTS or alias.name == "__future__":
                self.reason(node, f"import of {alias.name}")
                continue
            self.modules[alias.asname or alias.name] = alias.name

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        if node.level or module not in ALLOWED_IMPORTS:
            self.reason(node, f"import from {'.' * node.level}{module}")
            return
        allowed = ALLOWED_IMPORTS[module]
        for alias in node.names:
            if alias.name == "*":
                self.reason(node, "star import")
            elif allowed is not None and alias.name not in allowed:
                self.reason(node, f"{module}.{alias.name} is not allowed")
            elif module == "typing":
                self.typing_members.add(alias.asname or alias.name)

    def visit_Name(self, node: ast.Name) -> None:
        name = node.id
        if name in BANNED_NAMES:
            self.reason(node, f"{name} is not allowed")
        elif SPECIAL_NAME.fullmatch(name) and name != "__name__":
            self.reason(node, f"special name {name}")
        elif name in FLOAT_NAMES and not self.is_bound(name):
            if self.annotation == 0:
                self.reason(node, f"float arithmetic ({name})")
        elif name in STRING_NAMES and not self.is_bound(name) and not self.string_ok:
            if self.annotation == 0:
                self.reason(node, f"{name} makes strings (str hashes depend on PYTHONHASHSEED)")
        elif name in self.modules and id(node) not in self.attribute_values and isinstance(node.ctx, ast.Load):
            self.reason(node, f"module object {name} used as a value")
        elif name in self.typing_members and self.annotation == 0:
            self.reason(node, f"typing name {name} outside an annotation")
        elif isinstance(node.ctx, ast.Load) and not self.is_bound(name) and name not in ALLOWED_BUILTINS:
            if self.annotation == 0:
                self.reason(node, f"unknown or disallowed name {name}")
        if not isinstance(node.ctx, ast.Load) and self.depth == 0 and name in self.module_functions:
            self.reason(node, f"rebinding function {name}")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attribute = node.attr
        if SPECIAL_NAME.fullmatch(attribute) and attribute != "__name__":
            self.reason(node, f"special attribute {attribute}")
        if FRAME_ATTRIBUTE.match(attribute):
            self.reason(node, f"frame or code attribute {attribute}")
        if not isinstance(node.ctx, ast.Load):
            self.reason(node, f"attribute assignment .{attribute}")
        if isinstance(node.value, ast.Name):
            base = node.value.id
            if base in self.modules:
                module = self.modules[base]
                allowed = ALLOWED_IMPORTS[module]
                if module == "typing":
                    if self.annotation == 0:
                        self.reason(node, f"typing.{attribute} outside an annotation")
                elif allowed is not None and attribute not in allowed:
                    self.reason(node, f"{module}.{attribute} is not allowed")
            elif base in self.module_functions:
                self.reason(node, f"attribute of function {base}")
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        operands = [node.left, *node.comparators]
        for index, op in enumerate(node.ops):
            if isinstance(op, (ast.Is, ast.IsNot)):
                left, right = operands[index], operands[index + 1]
                if not any(isinstance(side, ast.Constant) and side.value is None for side in (left, right)):
                    self.reason(node, "'is' is allowed only with None")
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self.check_operator(node, node.op, node.left, node.right)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.check_operator(node, node.op, None, node.value)
        self.generic_visit(node)

    def check_operator(self, node: ast.AST, op: ast.operator, left: ast.expr | None, right: ast.expr) -> None:
        if isinstance(op, ast.Div):
            self.reason(node, "float arithmetic (true division)")
        if isinstance(op, ast.Pow):
            if not (isinstance(right, ast.Constant) and type(right.value) is int and right.value >= 0):
                self.reason(node, "float arithmetic (** without a non-negative integer literal exponent)")
        if isinstance(op, ast.Mod) and left is not None and (
            isinstance(left, ast.JoinedStr)
            or isinstance(left, ast.Constant) and isinstance(left.value, (str, bytes))
        ):
            self.reason(node, "string formatting with %")

    # -- hashing objects whose hash is their address (functions, builtins, bound methods) --
    def address_hashed(self, node: ast.expr) -> bool:
        if isinstance(node, (ast.Lambda, ast.Attribute)):
            return True
        if isinstance(node, ast.Name):
            local = any(node.id in scope for scope in self.scopes)
            return node.id in self.function_names or (
                not local and node.id in ALLOWED_BUILTINS and node.id not in ("True", "False", "None", "__name__")
            )
        if isinstance(node, ast.Starred):
            return self.address_hashed(node.value)
        return False

    def check_hashed(self, node: ast.AST, items: list[ast.expr]) -> None:
        if any(self.address_hashed(item) for item in items):
            self.reason(node, "a set or dict key holds a function (its hash is its address)")

    def visit_Set(self, node: ast.Set) -> None:
        self.check_hashed(node, node.elts)
        self.generic_visit(node)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self.check_hashed(node, [node.elt])
        self.generic_visit(node)

    def visit_Dict(self, node: ast.Dict) -> None:
        self.check_hashed(node, [key for key in node.keys if key is not None])
        self.generic_visit(node)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self.check_hashed(node, [node.key])
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        self.string_ok += 1
        self.generic_visit(node)
        self.string_ok -= 1

    def visit_Assert(self, node: ast.Assert) -> None:
        self.visit(node.test)
        if node.msg is not None:
            self.string_ok += 1
            self.visit(node.msg)
            self.string_ok -= 1

    def visit_Return(self, node: ast.Return) -> None:
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, (str, bytes)):
            self.returned.add(id(node.value))
        self.generic_visit(node)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        if not self.string_ok and not self.annotation:
            self.reason(node, "f-string (str hashes depend on PYTHONHASHSEED)")
        self.string_ok += 1
        self.generic_visit(node)
        self.string_ok -= 1

    def visit_Constant(self, node: ast.Constant) -> None:
        if id(node) in self.docstrings or self.annotation:
            return
        value = node.value
        if type(value) in (float, complex):
            self.reason(node, f"float arithmetic (literal {value!r})")
        if isinstance(value, (str, bytes)):
            if not self.string_ok and id(node) not in self.returned:
                self.reason(node, "string constant outside a raise or a constant return (str hashes depend on PYTHONHASHSEED)")
            text = value if isinstance(value, str) else value.decode("latin-1")
            for match in SPECIAL_NAME.findall(text):
                if match != "__name__":
                    self.reason(node, f"special name {match} inside a string")
        if type(value) is int:
            self.report.max_constant = max(self.report.max_constant, abs(value))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        value = _constant_value(node, self.constants)
        if value is not None and self.annotation == 0:
            self.report.max_constant = max(self.report.max_constant, abs(value))
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        if self.depth == 0:
            self.reason(node, "assignment expression outside a function body")
            if isinstance(node.target, ast.Name):
                self.report.stateful.append(node.target.id)
        self.generic_visit(node)

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg is not None and SPECIAL_NAME.fullmatch(node.arg):
            self.reason(node, f"special keyword {node.arg}")
        self.generic_visit(node)

    # -- recursion the name graph cannot see: a function reaching itself through a value --
    def holds_function(self, node: ast.AST) -> bool:
        """A function VALUE in the expression: a lambda or a callable's name not being called."""
        called = {id(item.func) for item in ast.walk(node) if isinstance(item, ast.Call)}
        return any(isinstance(item, ast.Lambda) or isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)
                   and item.id in self.callables and id(item) not in called for item in ast.walk(node))

    def check_indirect(self, node: ast.Call) -> None:
        callee = node.func
        if isinstance(callee, ast.Name):
            if any(callee.id in names for names in self.parameters):
                self.reason(node, f"call through the parameter {callee.id} (possible recursion: the recursion "
                            "limit is a hidden size threshold)")
        elif not isinstance(callee, (ast.Attribute, ast.Lambda)):
            self.reason(node, f"call through a {type(callee).__name__} (possible recursion)")
        arguments: list[ast.expr] = [*node.args, *[item.value for item in node.keywords]]
        holding = [item for item in arguments if self.holds_function(item)]
        if holding and isinstance(callee, ast.Name) and callee.id in self.callables:
            self.reason(node, f"a function passed to the user function {callee.id} (possible recursion)")
        elif len(holding) >= 2:
            self.reason(node, "two function values in one call (self-application, possible recursion)")

    def visit_Call(self, node: ast.Call) -> None:
        self.check_indirect(node)
        name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr \
            if isinstance(node.func, ast.Attribute) else ""
        if name in ("set", "frozenset", "dict", "fromkeys", "Counter", "OrderedDict", "defaultdict"):
            for argument in node.args:
                if isinstance(argument, (ast.List, ast.Tuple, ast.Set)):
                    self.check_hashed(node, argument.elts)
        for item in ast.walk(node):
            if isinstance(item, ast.BinOp) and self.annotation == 0:
                value = _constant_value(item, self.constants)
                if value is not None:
                    self.report.max_constant = max(self.report.max_constant, abs(value))
        self.generic_visit(node)


def static_gate(sources: dict[str, str]) -> GateReport:
    """Reasons a version is not certainly comparison-only (empty: the gate passes)."""
    report = GateReport()
    if not sources:
        report.add("no Python source to check")
    for label, text in sorted(sources.items()):
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            report.add(f"{label}: syntax error {exc.msg}")
            continue
        gate = _Gate(report, label)
        gate.check_module(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp):
                value = _constant_value(node, gate.constants)
                if value is not None:
                    report.max_constant = max(report.max_constant, abs(value))
    return report


def editable_sources(task: TaskSpec, root: Path) -> dict[str, str]:
    sources: dict[str, str] = {}
    for entry in task.project.editable:
        path = root / entry
        files = [path] if path.is_file() else sorted(path.rglob("*.py")) if path.is_dir() else []
        for item in files:
            if item.suffix == ".py":
                sources[item.relative_to(root).as_posix()] = item.read_text(encoding="utf-8")
    return sources


# ---------------------------------------------------------------------------------------
# Enumeration helpers
# ---------------------------------------------------------------------------------------

def ordered_bell(size: int) -> int:
    values = [1]
    for n in range(1, size + 1):
        values.append(sum(math.comb(n, i) * values[n - i] for i in range(1, n + 1)))
    return values[size]


def _fill(skeleton: Any, values: list[Any]) -> list[Any]:
    """Encoded arguments: the skeleton's holes replaced by encoded values, in order."""
    iterator = iter(values)

    def walk(node: Any) -> Any:
        if node == ["hole"]:
            return next(iterator)
        if node[0] in ("list", "tuple"):
            return [node[0], [walk(item) for item in node[1]]]
        return node

    return list(walk(skeleton)[1])


def _hole_paths(skeleton: Any, paths: list[str]) -> list[int]:
    """The element path index of each hole, in fill order (holes are filled path by path)."""
    arguments = [int(path.split("[", 1)[0]) for path in paths]
    result: list[int] = []

    def count(node: Any) -> int:
        if node == ["hole"]:
            return 1
        if node[0] in ("list", "tuple"):
            return sum(count(item) for item in node[1])
        return 0

    # The builder fills holes walking the arguments in order, whatever the order of the paths.
    path_of = {index: number for number, index in enumerate(arguments)}
    for index, node in enumerate(skeleton[1]):
        if index in path_of:
            result.extend([path_of[index]] * count(node))
    return result


def _type_name(encoded: Any) -> str:
    return str({"int-hex": "int", "none": "NoneType"}.get(encoded[0], encoded[0]))


def _allowed_types(mined: dict[str, Any]) -> dict[int, set[str]] | None:
    signatures = mined.get("signatures")
    if signatures is None:
        return None
    allowed: dict[int, set[str]] = {}
    for signature in signatures:
        for number, types in enumerate(signature):
            allowed.setdefault(number, set()).update(types)
    return allowed


def _decode(value: Any) -> Any:
    from llmopt.runtime.proxies import decode

    return decode(value)


def _literal(value: Any) -> str:
    try:
        return repr(_decode(value))
    except (ValueError, KeyError, TypeError, IndexError):
        return json.dumps(value)[:400]


FIELDS = ("exception", "result", "args_after", "result_is_argument", "stdout", "stderr", "kwargs_after", "unsupported")


def _difference(expected: dict[str, Any], actual: dict[str, Any]) -> tuple[str, str, str]:
    for key in FIELDS:
        left, right = expected.get(key), actual.get(key)
        if json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True):
            continue
        if key == "exception":
            def describe(item: Any) -> str:
                return "no exception" if item is None else f"{item['type']}: {item['message']}"
            return "exception", describe(left), describe(right)
        if key == "args_after" and left and right and left[0] == right[0] == "tuple":
            for index, (first, second) in enumerate(zip(left[1], right[1])):
                if first != second:
                    return f"argument {index} after the call", _literal(first), _literal(second)
        if key == "result_is_argument":
            def alias(item: Any) -> str:
                return f"returns argument {item[0]} itself" if item else "returns a new object"
            return "result identity", alias(left), alias(right)
        if key in ("result", "kwargs_after"):
            return key, _literal(left) if left is not None else "missing", _literal(right) if right is not None else "missing"
        return key, json.dumps(left)[:400], json.dumps(right)[:400]
    return "none", "", ""


@dataclass
class _Plan:
    groups: list[dict[str, Any]]
    sizes: list[int]
    counts: list[int]


@dataclass
class _Run:
    """Results the controller accumulates while it works."""

    reasons: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    ops: set[str] = field(default_factory=set)
    premise_violation: str | None = None
    counterexample: SmallScopeCounterexample | None = None
    soundness_alarm: bool = False
    confirmations: int = 0

    def reason(self, text: str) -> None:
        if text not in self.reasons:
            self.reasons.append(text)


class _Controller:
    def __init__(
        self, evaluator: Any, original: Path, candidate: Path, settings: SmallScopeSettings,
        cache: dict[str, Any] | None,
    ) -> None:
        self.executor = evaluator.executor
        self.task: TaskSpec = evaluator.task
        self.original, self.candidate = original, candidate
        self.settings = settings
        self.cache = cache if cache is not None else {}
        self.start = time.monotonic()
        self.run = _Run()
        domain = self.task.workload.domain
        assert domain is not None and domain.element_paths
        self.domain = domain
        self.same = original.resolve() == candidate.resolve() or tree_hashes(original) == tree_hashes(candidate)
        self.original_key = json.dumps([sorted(tree_hashes(original).items()), settings.model_dump()], sort_keys=True)

    # -- worker calls --
    def worker(self, root: Path, spec: dict[str, Any], heap_padding: int = 0) -> dict[str, Any]:
        remaining = self.settings.max_seconds - (time.monotonic() - self.start)
        if remaining <= 5:
            raise ExecutionError("small-scope time budget exhausted")
        payload: dict[str, Any] = {"small_scope": spec}
        if heap_padding:
            payload["heap_padding"] = heap_padding
        result: dict[str, Any] = self.executor.run(
            root, "small_scope", payload, timeout=min(self.settings.worker_timeout_seconds, remaining),
        )
        return result

    def cached(self, key: str, root: Path, spec: dict[str, Any]) -> dict[str, Any]:
        """Original-side results are reused across candidates (sweeps, repeated certificates)."""
        if root is self.original or self.same and root is self.candidate:
            full = f"{self.original_key}|{key}|{json.dumps(spec, sort_keys=True)}"
            if full not in self.cache:
                self.cache[full] = self.worker(self.original, spec)
            return dict(self.cache[full])
        return self.worker(root, spec)

    def both(self, key: str, spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        first = self.cached(key, self.original, spec)
        second = first if self.same else self.worker(self.candidate, spec)
        return first, second

    # -- mining and planning --
    mined: dict[str, Any] | None = None

    def mine(self) -> dict[str, Any]:
        domain = self.domain
        top = min(domain.max_size, max(self.settings.beyond_max_size, self.settings.lattice_max_size))
        sizes = list(range(domain.min_size, top + 1))
        ladder = sorted({size for size in (1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233)
                         if domain.min_size <= size <= domain.max_size} or {domain.min_size})
        value_seeds = max(1, math.ceil(self.settings.value_samples / (len(ladder) * len(domain.kinds))))
        spec = {
            "mode": "mine", "element_paths": domain.element_paths, "kinds": domain.kinds,
            "size": domain.size, "fixed": domain.fixed, "sizes": sizes, "small_limit": 12,
            "seeds_small": self.settings.skeleton_seeds, "seeds_large": 3,
            "value_sizes": ladder, "value_seeds": value_seeds,
        }
        key = json.dumps(["mine", spec, sorted(tree_hashes(self.original).items())], sort_keys=True)
        if key not in self.cache:
            self.cache[key] = self.worker(self.original, spec)
        self.mined = dict(self.cache[key])
        return self.mined

    def plan(self, mined: dict[str, Any], sizes: list[int], families: tuple[str, ...] | None) -> _Plan:
        groups, plan_sizes, counts = [], [], []
        for size in sizes:
            for group in mined["skeletons"].get(str(size), []):
                if families is not None and group["family"] not in families + ("none",):
                    continue
                groups.append({**group, "size": size})
                plan_sizes.append(size)
                counts.append(ordered_bell(group["m"]))
        return _Plan(groups, plan_sizes, counts)

    def choose_k(self, mined: dict[str, Any]) -> int | None:
        total, chosen = 0, None
        limit = self.settings.k
        for size in range(self.domain.min_size, self.domain.max_size + 1):
            groups = [group for group in mined["skeletons"].get(str(size), [])
                      if group["family"] in SUPPORTED_FAMILIES + ("none",)]
            if str(size) not in mined["skeletons"]:
                break
            total += sum(ordered_bell(group["m"]) for group in groups)
            if total > self.settings.max_inputs or (limit is not None and size > limit):
                break
            chosen = size
        return chosen

    # -- values for confirmation --
    def rank_values(self, mined: dict[str, Any], family: str, blocks: int) -> list[Any] | None:
        classes = mined["value_classes"].get(family, [])
        if blocks == 0:
            return []
        if len(classes) < blocks:
            return None
        if blocks == 1:
            return [classes[len(classes) // 2][0]]
        return [classes[round(index * (len(classes) - 1) / (blocks - 1))][0] for index in range(blocks)]

    def concrete(self, mined: dict[str, Any], group: dict[str, Any], ranks: list[int]) -> list[Any] | None:
        """Real values in place of the ranks, each in an encoding the domain emits at that
        element path (1 rather than 1.0 where it only emits ints)."""
        blocks = max(ranks, default=-1) + 1
        classes = mined["value_classes"].get(group["family"], [])
        values = self.rank_values(mined, group["family"], blocks)
        if values is None:
            return None
        chosen = []
        holes = _hole_paths(group["skeleton"], self.domain.element_paths or [])
        allowed = _allowed_types(mined)
        for rank, path in zip(ranks, holes):
            value = values[rank]
            encodings = next((item for item in classes if value in item), [value])
            fitting = [item for item in encodings if allowed is None or _type_name(item) in allowed.get(path, set())]
            chosen.append((fitting or encodings)[0])
        return _fill(group["skeleton"], chosen)

    def legal(self, mined: dict[str, Any], arguments: list[Any]) -> bool:
        from llmopt.runtime.proxies import element_types, legal

        decoded = [_decode(item) for item in arguments]
        return legal(element_types(decoded, self.domain.element_paths or []), mined.get("signatures"))

    # -- confirmation with real values --
    def confirm(
        self, arguments: list[Any], source: Source, size: int | None, entry: str, *, generated: bool = False,
    ) -> bool:
        """A difference counts only when real values show it, on an input the domain could
        generate, each side alone in a fresh process, with the original observed twice to rule
        out its own nondeterminism."""
        if self.run.confirmations >= self.settings.max_confirmations:
            return False
        if not generated and self.mined is not None and not self.legal(self.mined, arguments):
            self.run.reason(f"a {source} difference was on an input outside the domain's element types (not used)")
            return False
        self.run.confirmations += 1
        try:
            outcome = self.confirmation(arguments)
        except (ExecutionError, KeyError, IndexError, TypeError) as exc:
            self.run.errors.append(f"confirmation failed: {str(exc)[-300:]}")
            return False
        if isinstance(outcome, OriginalUnusable):
            self.run.reason(f"{outcome.why} (a small input, not used)")
            return False
        if isinstance(outcome, CandidateFailure):
            self.run.errors.append(f"confirmation: {outcome.failure.text}")
            return False
        if not isinstance(outcome, Confirmed) or "unsupported" in outcome.original.observation:
            return False
        first, actual = outcome.original.observation, outcome.candidate.observation
        decoded = ", ".join(_literal(item) for item in arguments)
        where, expected, got = _difference(first, actual)
        self.run.counterexample = SmallScopeCounterexample(
            source=source, call=f"{entry}({decoded})"[:2000], arguments=f"[{decoded}]"[:2000], field=where,
            expected=expected[:2000], actual=got[:2000], size=size,
        )
        return True

    def confirmation(self, arguments: list[Any]) -> Confirmation:
        """``behavior_io.confirm_difference`` on one input with real values: each side alone in
        a fresh process, the original twice (once on a padded heap), rank details compared by
        their normal form (exceptions by type). A harness error raises (the caller records it)."""
        spec = {"mode": "run", "source": {"kind": "explicit", "groups": [arguments]}, "output": "detail",
                "indices": [0]}

        def sample(side: str, padding: int) -> Sample:
            root = self.original if side == "original" else self.candidate
            try:
                rank = self.worker(root, spec, heap_padding=padding)["details"][0]["rank"]
            except ExecutionError as exc:
                if exc.kind is None:
                    raise
                return Sample(failure=Failure.from_error(exc))
            key = json.dumps(normal_form(rank, "type"), sort_keys=True)
            return Sample(key=key, observation=rank, limit=resource_limit(rank))

        return confirm_difference(sample)

    def drill(
        self, source: dict[str, Any], total: int, chunks: list[int], mined: dict[str, Any], label: Source,
        entry: str, *, real: bool = False,
    ) -> bool:
        """Find inputs in differing chunks where neither side violated the premise and confirm."""
        chunk = self.settings.chunk
        for number in chunks[: self.settings.max_drilldowns]:
            indices = list(range(number * chunk, min((number + 1) * chunk, total)))
            spec = {"mode": "run", "source": source, "output": "detail", "indices": indices}
            try:
                left = self.worker(self.original, spec)["details"]
                right = self.worker(self.candidate, spec)["details"]
            except ExecutionError as exc:
                self.run.errors.append(f"{label} detail failed: {str(exc)[-300:]}")
                return False
            for first, second in zip(left, right):
                if first["violations"] or second["violations"]:
                    continue
                if json.dumps(first["rank"], sort_keys=True) == json.dumps(second["rank"], sort_keys=True):
                    continue
                group = source["groups"][first["group"]]
                arguments: list[Any] | None
                if real:
                    arguments = self.lattice_arguments(source, group, first["choice"])
                else:
                    arguments = self.concrete(mined, group, first["choice"])
                if arguments is not None and self.confirm(arguments, label, group.get("size"), entry):
                    return True
                if self.run.confirmations >= self.settings.max_confirmations:
                    return False
        return False

    def lattice_arguments(self, source: dict[str, Any], group: dict[str, Any], choice: list[int]) -> list[Any]:
        values = source["values"].get(group["family"], [])
        return _fill(group["skeleton"], [values[item] for item in choice])

    def elapsed(self) -> float:
        return time.monotonic() - self.start


def _lattice_values(mined: dict[str, Any]) -> dict[str, list[Any]]:
    """{-2..2} within the domain's range, plus the special values the domain emits."""
    from llmopt.runtime.observations import encode

    values: dict[str, list[Any]] = {}
    for family, classes in mined["value_classes"].items():
        if not classes:
            continue
        if family == "number":
            decoded = [[_decode(item) for item in group] for group in classes]
            low, high = decoded[0][0], decoded[-1][0]
            types = {type(item) for group in decoded for item in group}
            base: list[Any] = [value for value in (-2, -1, 0, 1, 2) if low <= value <= high]
            if len(base) < 3:
                base = [group[0] for group in decoded[:5]]
            if int not in types and float in types:
                base = sorted({float(value) for value in base} | {value for value in (-0.5, 0.5) if low <= value <= high})
            twins = mined.get("twins", [])
            twin_types = {tuple(sorted({_decode(item).__class__.__name__ for item in group})) for group in twins}
            special: list[Any] = []
            for value in base:
                if any("float" in pattern and "int" in pattern for pattern in twin_types) and type(value) is int:
                    special.append(float(value))
                if any("bool" in pattern for pattern in twin_types) and value in (0, 1) and type(value) is int:
                    special.append(bool(value))
            negative_zero = any(_decode(item) == 0 and str(_decode(item)) == "-0.0" for group in twins for item in group)
            if negative_zero and low <= 0 <= high:
                special += [0.0, -0.0]
            seen: dict[str, Any] = {}
            for value in base + special:
                seen.setdefault(json.dumps(encode(value)), encode(value))
            values[family] = list(seen.values())
        else:
            count = min(5, len(classes))
            picks = [classes[round(index * (len(classes) - 1) / max(1, count - 1))] for index in range(count)]
            seen = {}
            for group in picks:
                for item in group[:2]:
                    seen.setdefault(json.dumps(item), item)
            values[family] = list(seen.values())
    return values


def _evidence(
    controller: _Controller | None, *, tier: Tier, premise_tier: Tier, k: int | None, inputs: int,
    refuted: bool, provenance: dict[str, Any], lattice: dict[str, Any], beyond: dict[str, Any],
    gate: dict[str, list[str]], run: _Run, start: float,
) -> SmallScopeEvidence:
    return SmallScopeEvidence(
        tier="L1" if refuted else tier, premise_tier=premise_tier, k=k, inputs=inputs,
        ops=sorted(run.ops), premise_violation=run.premise_violation, refuted=refuted,
        counterexample=run.counterexample, complete=not refuted and tier == "L3",
        provenance=provenance, lattice=lattice, beyond_k=beyond, gate=gate, reasons=run.reasons,
        soundness_alarm=run.soundness_alarm, seconds=round(time.monotonic() - start, 3), errors=run.errors,
    )


def small_scope_evidence(
    evaluator: Any, original_root: Path, candidate_root: Path, settings: SmallScopeSettings | None = None,
    *, cache: dict[str, Any] | None = None,
) -> SmallScopeEvidence:
    """Small-scope evidence that ``candidate_root`` behaves like ``original_root``.

    ``evaluator`` supplies the task (its ``[workload.domain] element_paths``) and the worker
    executor. ``cache`` (any dict) reuses the original's mining and passes across calls.
    Never raises for a harness problem: errors are listed and lower the tier instead.
    """
    settings = settings or SmallScopeSettings()
    start = time.monotonic()
    run = _Run()
    task: TaskSpec = evaluator.task
    domain = task.workload.domain
    empty: dict[str, Any] = {}
    gate: dict[str, list[str]] = {"original": [], "candidate": []}
    if domain is None or not domain.element_paths:
        run.reason("the task declares no element paths")
        return _evidence(None, tier="L1", premise_tier="L1", k=None, inputs=0, refuted=False, provenance=empty,
                         lattice=empty, beyond=empty, gate=gate, run=run, start=start)
    controller = _Controller(evaluator, original_root, candidate_root, settings, cache)
    controller.run = run
    gates = {}
    for label, root in (("original", original_root), ("candidate", candidate_root)):
        gates[label] = static_gate(editable_sources(task, root))
        gate[label] = list(gates[label].reasons)
    try:
        mined = controller.mine()
    except ExecutionError as exc:
        run.errors.append(f"mining the domain failed: {str(exc)[-500:]}")
        run.reason("the domain could not be mined")
        return _evidence(controller, tier="L1", premise_tier="L1", k=None, inputs=0, refuted=False,
                         provenance=empty, lattice=empty, beyond=empty, gate=gate, run=run, start=start)
    return _prove(controller, mined, gates, gate)


def _prove(
    controller: _Controller, mined: dict[str, Any], gates: dict[str, GateReport], gate: dict[str, list[str]],
) -> SmallScopeEvidence:
    settings, run, start = controller.settings, controller.run, controller.start
    entry = mined.get("entry", "entry")
    k = controller.choose_k(mined)
    refuted = False
    l3_possible = True
    if settings.static_gate:
        for label, report in gates.items():
            if report.reasons:
                l3_possible = False
                run.reason(f"static gate ({label}): {report.reasons[0]}")
            if k is not None and report.max_constant >= k:
                l3_possible = False
                run.reason(f"{label} has the numeric constant {report.max_constant} >= k={k}")
    families_seen = {group["family"] for groups in mined["skeletons"].values() for group in groups}
    unsupported = sorted(families_seen - set(SUPPORTED_FAMILIES) - {"none"})
    if unsupported:
        l3_possible = False
        run.reason(f"no faithful proxy for element family {', '.join(unsupported)}")
    if mined.get("nonfinite"):
        l3_possible = False
        run.reason("the domain emits elements that are not totally preordered (NaN, infinity, mixed types)")
    if k is None or k < 1:
        l3_possible = False
        run.reason("not even the smallest legal size fits max_inputs")
    elif not all(mined["saturated"].get(str(size), False) for size in range(controller.domain.min_size, k + 1)):
        l3_possible = False
        run.reason("input shapes at some size <= k were still appearing when mining stopped")
    twins = mined.get("twins", [])
    provenance: dict[str, Any] = {"twins": twins[:8], "twin_groups": len(twins), "status": "not-needed"}
    lattice: dict[str, Any] = {}
    beyond: dict[str, Any] = {}
    inputs = 0
    premise_holds = {"original": False, "candidate": False}
    hash_used = False

    def finish(tier: Tier, premise_tier: Tier) -> SmallScopeEvidence:
        return _evidence(controller, tier=tier, premise_tier=premise_tier, k=k, inputs=inputs, refuted=refuted,
                         provenance=provenance, lattice=lattice, beyond=beyond, gate=gate, run=run, start=start)

    # ---- L3 pass 1: every weak order of every shape up to k, ascending ----
    plan = controller.plan(mined, list(range(controller.domain.min_size, (k or -1) + 1)), SUPPORTED_FAMILIES)
    source = {"kind": "weak_orders", "groups": plan.groups}
    first_pass: dict[str, dict[str, Any]] = {}
    if plan.groups:
        try:
            spec = {"mode": "run", "source": source, "order": "ascending", "chunk": settings.chunk}
            first_pass["original"] = controller.cached("pass1", controller.original, spec)
            inputs = first_pass["original"]["total"]
            if first_pass["original"]["violation_count"] == inputs:
                first_pass["candidate"] = {}
            else:
                first_pass["candidate"] = (
                    first_pass["original"] if controller.same else controller.worker(controller.candidate, spec)
                )
        except ExecutionError as exc:
            run.errors.append(f"enumeration failed: {str(exc)[-500:]}")
            run.reason("the enumeration did not finish")
            l3_possible = False
    for label, result in first_pass.items():
        if not result:
            run.reason(f"{label}: not run, the original violates the premise on every input")
            continue
        run.ops.update(result["ops"])
        premise_holds[label] = result["violation_count"] == 0
        if not premise_holds[label]:
            if run.premise_violation is None:
                example = result["first_violations"][0]
                group = plan.groups[example["group"]]
                arguments = controller.concrete(mined, group, example["choice"])
                shown = ", ".join(_literal(item) for item in arguments) if arguments is not None else "?"
                run.premise_violation = (
                    f"{label}: {', '.join(sorted(set(example['violations'])))} on {entry}({shown}) "
                    f"({result['violation_count']} of {result['total']} inputs)"
                )
            run.reason(f"{label} does more than compare elements: {', '.join(sorted(result['violation_ops']))}")
        if "hash" in result["ops"]:
            hash_used = True
    if not all(premise_holds.values()):
        l3_possible = False
    if hash_used:
        l3_possible = False
        run.reason(HASH_REASON)
    if first_pass.get("candidate"):
        left, right = first_pass["original"], first_pass["candidate"]
        mismatched = [index for index, (a, b) in enumerate(zip(left["rank_chunks"], right["rank_chunks"])) if a != b]
        if mismatched:
            l3_possible = False
            run.reason(f"rank observations differ in {len(mismatched)} chunk(s) of the enumeration")
            if controller.drill(source, inputs, mismatched, mined, "enumeration", entry):
                refuted = True
                if settings.stop_on_refutation:
                    return finish("L1", "L1")
        if right["violation_count"] and not left["violation_count"]:
            # Where only the candidate leaves the premise (a TypeError from '' % x, an attribute
            # read), real values may well show a difference: try its first such inputs.
            for example in right["first_violations"][:2]:
                group = plan.groups[example["group"]]
                arguments = controller.concrete(mined, group, example["choice"])
                if arguments is not None and controller.confirm(arguments, "enumeration", group["size"], entry):
                    refuted = True
                    if settings.stop_on_refutation:
                        return finish("L1", "L1")
                    break
        position_mismatch = [
            index for index, (a, b) in enumerate(zip(left["position_chunks"], right["position_chunks"])) if a != b
        ]
        if position_mismatch and not mismatched:
            provenance = _provenance(controller, mined, source, plan, position_mismatch, entry, provenance)
            if provenance["status"] == "refuted":
                refuted = True
                if settings.stop_on_refutation:
                    return finish("L1", "L1")
            elif provenance["status"] != "equal" and provenance["status"] != "not-needed":
                l3_possible = False
                run.reason(f"provenance {provenance['status']}")

    # ---- lattice: real values, every assignment of a small value lattice ----
    lattice, lattice_refuted, lattice_size = _lattice(controller, mined, entry)
    if lattice_refuted:
        refuted = True
        if l3_possible and k is not None and lattice_size is not None and lattice_size <= k:
            run.soundness_alarm = True
            run.reason("SOUNDNESS ALARM: the lattice found a difference the enumeration missed")
        if settings.stop_on_refutation:
            return finish("L1", "L1")
    elif lattice.get("differing_chunks"):
        # Real values differed in a batch but not alone: state across calls or nondeterminism,
        # either of which the enumeration's premise does not cover.
        l3_possible = False

    # ---- pass 2: fresh processes, a non-empty mid-size input first, then descending ----
    if l3_possible and plan.groups:
        target = max(1, (k or 1) // 2)
        offset, first_index = 0, None
        for group, count in zip(plan.groups, plan.counts):
            if group["size"] >= target and group["m"] > 0:
                first_index = offset + count - 1  # all-distinct ranks come last for a group
                break
            offset += count
        spec = {"mode": "run", "source": source, "order": "descending", "first": first_index,
                "chunk": settings.chunk}
        try:
            second = controller.both("pass2", spec)
        except ExecutionError as exc:
            run.errors.append(f"second pass failed: {str(exc)[-500:]}")
            second = None
            l3_possible = False
            run.reason("the second pass did not finish")
        if second is not None:
            for label, again in zip(("original", "candidate"), second):
                run.ops.update(again["ops"])
                before = first_pass[label]
                if again["rank_chunks"] != before["rank_chunks"] or again["position_chunks"] != before["position_chunks"] \
                        or again["violation_count"]:
                    l3_possible = False
                    run.reason(f"{label} behaves differently in a fresh process or another order (state across calls)")
                    if label == "candidate" and first_index is not None:
                        group_index, offset = 0, 0
                        for number, count in enumerate(plan.counts):
                            if first_index < offset + count:
                                group_index = number
                                break
                            offset += count
                        group = plan.groups[group_index]
                        from llmopt.runtime.proxies import weak_orders

                        ranks = list(weak_orders(group["m"])[first_index - offset])
                        arguments = controller.concrete(mined, group, ranks)
                        if arguments is not None and controller.confirm(arguments, "second-pass", group["size"], entry):
                            refuted = True
                            if settings.stop_on_refutation:
                                return finish("L1", "L1")

    # ---- beyond k: random weak orders on larger shapes (evidence, can refute) ----
    if k is not None and all(premise_holds.values()) and controller.elapsed() < settings.max_seconds:
        beyond, beyond_refuted = _beyond(controller, mined, k, entry)
        if beyond_refuted:
            refuted = True
            if settings.stop_on_refutation:
                return finish("L1", "L1")
        if beyond.get("differing") and not beyond_refuted:
            l3_possible = False
            run.reason("beyond-k observations differ but no difference was confirmed alone")
        violations = beyond.get("violations", {})
        if any(violations.values()):
            # Comparison-only up to k but not beyond: the premise is false on the domain, so
            # behavior beyond k may hinge on values the enumeration abstracted away.
            l3_possible = False
            run.reason(f"the premise fails beyond k (sampled violations: {violations})")

    if "hash" in run.ops:
        # Also when only the second pass or beyond-k inputs hashed an element.
        l3_possible = False
        run.reason(HASH_REASON)
    if l3_possible:
        tier: Tier = "L3"
    elif lattice.get("inputs", 0) > 0:
        tier = "L2"
    else:
        tier = "L1"
    return finish(tier, tier)


def _provenance(
    controller: _Controller, mined: dict[str, Any], source: dict[str, Any], plan: _Plan, chunks: list[int],
    entry: str, provenance: dict[str, Any],
) -> dict[str, Any]:
    """Rank-equal results built from different element positions: harmless unless the domain
    emits equal values that the oracle can tell apart (1 and 1.0). Then try real twins: an input
    counts as tested only when ``_twin_inputs`` gives every two positions of a tied block distinct
    representations in some legal input; otherwise the status is "unresolved" (no L3)."""
    provenance = dict(provenance, position_chunks=len(chunks))
    if not mined.get("twins"):
        provenance["status"] = "not-needed"
        return provenance
    chunk = controller.settings.chunk
    tested, differing = 0, 0
    for number in chunks[: controller.settings.max_drilldowns]:
        stop = min((number + 1) * chunk, sum(plan.counts))
        spec = {"mode": "run", "source": source, "output": "detail", "indices": list(range(number * chunk, stop))}
        try:
            left = controller.worker(controller.original, spec)["details"]
            right = controller.worker(controller.candidate, spec)["details"]
        except ExecutionError as exc:
            controller.run.errors.append(f"provenance detail failed: {str(exc)[-300:]}")
            provenance["status"] = "unresolved"
            return provenance
        for first, second in zip(left, right):
            if json.dumps(first["position"], sort_keys=True) == json.dumps(second["position"], sort_keys=True):
                continue
            differing += 1
            group = source["groups"][first["group"]]
            explicit = _twin_inputs(controller, mined, group, first["choice"])
            if not explicit:
                continue
            spec2 = {"mode": "run", "source": {"kind": "explicit", "groups": explicit}, "order": "ascending",
                     "output": "digests"}
            try:
                left_real = controller.worker(controller.original, spec2)["rank"]
                right_real = controller.worker(controller.candidate, spec2)["rank"]
            except ExecutionError as exc:
                controller.run.errors.append(f"provenance check failed: {str(exc)[-300:]}")
                continue
            tested += 1
            for arguments, a, b in zip(explicit, left_real, right_real):
                if a != b and controller.confirm(arguments, "provenance", group.get("size"), entry):
                    provenance.update(status="refuted", tested=tested, differing=differing)
                    return provenance
            if tested >= 20:
                break
    complete = len(chunks) <= controller.settings.max_drilldowns and tested == differing
    provenance.update(status="equal" if complete else "unresolved", tested=tested, differing=differing)
    return provenance


def _representations(mined: dict[str, Any], value_class: list[Any]) -> list[Any]:
    """Distinct encodings of one class of equal values: those the domain emits, plus the float
    twin of an int when the domain emits int/float twins at all."""
    from llmopt.runtime.observations import encode

    found = {json.dumps(item, sort_keys=True): item for item in value_class}
    int_float = any({type(_decode(item)) for item in twin} >= {int, float} for twin in mined.get("twins", []))
    for item in value_class:
        value = _decode(item)
        if int_float and type(value) is int:
            twin = encode(float(value))
            found.setdefault(json.dumps(twin, sort_keys=True), twin)
    return list(found.values())


def _twin_inputs(
    controller: _Controller, mined: dict[str, Any], group: dict[str, Any], ranks: list[int],
) -> list[list[Any]]:
    """Real legal inputs with the weak order ``ranks`` in which every two positions of a tied
    block (a rank used at >= 2 positions) hold distinct representations of their equal value in
    at least one input, so a version that returns one position where the other returns another
    is visible to the oracle. Blocks get value classes in order (rank r below rank r+1), tied
    blocks only classes with >= 2 representations. Two positions are exempt only when the domain
    emits nothing but ints at both paths (equal ints are indistinguishable). Empty when no such
    set exists (the caller then counts the input as not tested)."""
    classes = mined["value_classes"].get(group["family"], [])
    blocks = max(ranks, default=-1) + 1
    tied = {rank for rank in set(ranks) if ranks.count(rank) >= 2}
    options: list[list[Any]] = []
    index = -1
    for rank in range(blocks):
        index += 1
        while index < len(classes) and rank in tied and len(_representations(mined, classes[index])) < 2:
            index += 1
        if index >= len(classes):
            return []
        options.append(_representations(mined, classes[index]))
    holes = _hole_paths(group["skeleton"], controller.domain.element_paths or [])
    allowed = _allowed_types(mined)

    def fits(item: Any, position: int) -> bool:
        return allowed is None or _type_name(item) in allowed.get(holes[position], set())

    # Untied positions: one representation (legal at the path if possible); tied: every one.
    choices = [options[rank] if rank in tied else
               [next((item for item in options[rank] if fits(item, position)), options[rank][0])]
               for position, rank in enumerate(ranks)]
    explicit: list[list[Any]] = []
    for pick in itertools.islice(itertools.product(*choices), 4_096):
        arguments = _fill(group["skeleton"], list(pick))
        if controller.legal(mined, arguments):
            explicit.append(arguments)
            if len(explicit) >= 128:
                break
    picks = [[json.dumps(item, sort_keys=True) for item in _holes(group["skeleton"], arguments)]
             for arguments in explicit]
    for rank in tied:
        positions = [position for position, value in enumerate(ranks) if value == rank]
        for first, second in itertools.combinations(positions, 2):
            if allowed is not None and allowed.get(holes[first], set()) | allowed.get(holes[second], set()) <= {"int"}:
                continue
            if not any(pick[first] != pick[second] for pick in picks):
                return []
    return explicit


def _holes(skeleton: Any, arguments: list[Any]) -> list[Any]:
    """The encoded values at the skeleton's holes, in fill order (the inverse of ``_fill``)."""
    found: list[Any] = []

    def walk(node: Any, value: Any) -> None:
        if node == ["hole"]:
            found.append(value)
        elif node[0] in ("list", "tuple"):
            for child, item in zip(node[1], value[1]):
                walk(child, item)

    for child, item in zip(skeleton[1], arguments):
        walk(child, item)
    return found


def _lattice(controller: _Controller, mined: dict[str, Any], entry: str) -> tuple[dict[str, Any], bool, int | None]:
    settings = controller.settings
    values = _lattice_values(mined)
    sizes = list(range(controller.domain.min_size, min(controller.domain.max_size, settings.lattice_max_size) + 1))
    groups = []
    budget = settings.lattice_inputs
    exhaustive_up_to = None
    sampled = False
    for size in sizes:
        size_groups = [group for group in mined["skeletons"].get(str(size), [])
                       if group["m"] == 0 or values.get(group["family"])]
        cost = sum(len(values.get(group["family"], [])) ** group["m"] for group in size_groups)
        if not sampled and cost <= budget:
            groups += [{**group, "size": size} for group in size_groups]
            budget -= cost
            exhaustive_up_to = size
            continue
        sampled = True
        share = budget // max(1, len(sizes) - sizes.index(size)) // max(1, len(size_groups))
        if share <= 0:
            break
        for group in size_groups:
            groups.append({**group, "size": size, "count": share})
            budget -= share
    source = {"kind": "lattice", "groups": groups, "values": values, "seed": settings.seed}
    if mined.get("signatures") is not None:
        source.update(signatures=mined["signatures"], paths=controller.domain.element_paths)
    report: dict[str, Any] = {
        "values": {family: [_literal(item) for item in items] for family, items in values.items()},
        "exhaustive_up_to": exhaustive_up_to, "inputs": 0,
    }
    if not groups:
        return report, False, None
    spec = {"mode": "run", "source": source, "order": "ascending", "chunk": settings.chunk}
    try:
        left, right = controller.both("lattice", spec)
    except ExecutionError as exc:
        controller.run.errors.append(f"lattice failed: {str(exc)[-500:]}")
        return report, False, None
    report["inputs"] = left["total"]
    report["max_size"] = max(group["size"] for group in groups)
    mismatched = [index for index, (a, b) in enumerate(zip(left["rank_chunks"], right["rank_chunks"])) if a != b]
    report["differing_chunks"] = len(mismatched)
    if not mismatched:
        return report, False, None
    before = controller.run.counterexample
    if controller.drill(source, left["total"], mismatched, mined, "lattice", entry, real=True):
        found = controller.run.counterexample
        return report, True, found.size if found is not None and found is not before else None
    controller.run.reason("lattice observations differ but no difference was confirmed alone")
    return report, False, None


def _beyond(controller: _Controller, mined: dict[str, Any], k: int, entry: str) -> tuple[dict[str, Any], bool]:
    settings = controller.settings
    top = min(controller.domain.max_size, settings.beyond_max_size)
    sizes = [size for size in range(k + 1, top + 1) if mined["skeletons"].get(str(size))]
    report: dict[str, Any] = {"inputs": 0, "max_size": None}
    if not sizes:
        return report, False
    groups = []
    per_size = max(1, settings.beyond_inputs // len(sizes))
    for size in sizes:
        size_groups = [group for group in mined["skeletons"][str(size)] if group["family"] in SUPPORTED_FAMILIES]
        for group in size_groups:
            groups.append({**group, "size": size, "count": max(1, per_size // max(1, len(size_groups)))})
    if not groups:
        return report, False
    source = {"kind": "random_orders", "groups": groups, "seed": settings.seed + 7}
    spec = {"mode": "run", "source": source, "order": "ascending", "output": "digests"}
    try:
        left, right = controller.both("beyond", spec)
    except ExecutionError as exc:
        controller.run.errors.append(f"beyond-k sampling failed: {str(exc)[-500:]}")
        return report, False
    controller.run.ops.update(left["ops"])
    controller.run.ops.update(right["ops"])
    report.update(inputs=left["total"], max_size=max(group["size"] for group in groups),
                  violations={"original": left["violation_count"], "candidate": right["violation_count"]})
    violated = set(left["violated"]) | set(right["violated"])
    differing = [index for index, (a, b) in enumerate(zip(left["rank"], right["rank"])) if a != b and index not in violated]
    report["differing"] = len(differing)
    # Where only the candidate leaves the premise, real values may show a difference too.
    candidate_only = sorted(set(right["violated"]) - set(left["violated"]))
    if not differing and not candidate_only:
        return report, False
    from llmopt.runtime.proxies import _inputs

    items = _inputs(source)
    for index in differing[: settings.max_confirmations] + candidate_only[:2]:
        number, ranks = items[index]
        group = groups[number]
        arguments = controller.concrete(mined, group, list(ranks))
        if arguments is not None and controller.confirm(arguments, "beyond-k", group["size"], entry):
            return report, True
    return report, False


class DomainCheck(Record):
    """Real-value comparison on generated domain inputs (no premise, no proof)."""

    inputs: int
    differing: int
    refuted: bool
    counterexample: SmallScopeCounterexample | None
    errors: list[str]
    seconds: float


def domain_check(
    evaluator: Any, original_root: Path, candidate_root: Path, settings: SmallScopeSettings | None = None, *,
    sizes: list[int] | None = None, seeds: int = 10, cache: dict[str, Any] | None = None,
) -> DomainCheck:
    """Compare both versions on real generated inputs (every kind, ``seeds`` seeds per size;
    default sizes: every legal size up to 40, then 60 and 100). A difference counts only after
    ``confirm`` (fresh processes, original twice). Used by the soundness sweep to decide whether
    a program is known to be wrong; harness errors are listed, never a refutation."""
    settings = settings or SmallScopeSettings()
    start = time.monotonic()
    controller = _Controller(evaluator, original_root, candidate_root, settings, cache)
    domain = controller.domain
    if sizes is None:
        sizes = list(range(domain.min_size, min(domain.max_size, 40) + 1))
        sizes += [size for size in (60, 100) if domain.min_size <= size <= domain.max_size]
    cases = [[size, kind, seed] for size in sizes for kind in domain.kinds for seed in range(seeds)]
    source = {"kind": "generated", "cases": cases, "size": domain.size, "fixed": domain.fixed}
    spec = {"mode": "run", "source": source, "order": "ascending", "output": "digests"}
    errors = controller.run.errors
    differing: list[int] = []
    refuted = False
    try:
        entry = controller.mine().get("entry", "entry")
        left, right = controller.both("domain", spec)
        differing = [index for index, (a, b) in enumerate(zip(left["rank"], right["rank"])) if a != b]
        for index in differing[: settings.max_confirmations]:
            detail = controller.worker(
                controller.original, {"mode": "run", "source": source, "output": "detail", "indices": [index]},
            )["details"][0]
            if controller.confirm(detail["arguments"], "domain", cases[index][0], entry, generated=True):
                refuted = True
                break
    except (ExecutionError, KeyError, IndexError) as exc:
        errors.append(f"domain check failed: {str(exc)[-500:]}")
    return DomainCheck(
        inputs=len(cases), differing=len(differing), refuted=refuted,
        counterexample=controller.run.counterexample if refuted else None, errors=errors,
        seconds=round(time.monotonic() - start, 3),
    )
