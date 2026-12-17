"""Small, tested examples retrieved by syntax, never executed against user code.

Matching suggests an idea to investigate. It does not establish the example's
preconditions for the supplied program or bypass candidate validation.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from typing import Any, Iterator


LIBRARY_VERSION = 1
_MAX_SOURCE_CHARS = 200_000
_SCOPE_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


@dataclass(frozen=True)
class _Example:
    id: str
    version: int
    title: str
    mechanism: str
    preconditions: tuple[str, ...]
    pitfalls: tuple[str, ...]
    before: str
    after: str
    likely_help: str
    likely_hurt: str
    verification_scope: str = (
        "Before/after examples are compared by unit tests over their declared narrow domain. "
        "This is not a proof of equivalence for retrieved user code. Apply normal correctness, "
        "memory, search-workload, and hidden-validation checks to every proposed change. "
        "No measured speedup is claimed by this card."
    )


_EXAMPLES = (
    _Example(
        id="single_pass_counts",
        version=1,
        title="Count groups in one pass",
        mechanism="Replace one full scan per distinct value with dictionary accumulation.",
        preconditions=(
            "Input is a plain list containing only exact built-in int and str values, not subclasses.",
            "The input remains unchanged during the call; counting has no observable side effects.",
            "The required output is (value, count) pairs in first-appearance order.",
            "The extra dictionary memory is allowed by the task's memory constraint.",
        ),
        pitfalls=(
            "Unhashable values work with equality scans but fail as dictionary keys.",
            "Custom equality/hash methods, NaNs, iterators, and mutable records are outside this domain.",
            "Do not apply this counting example to arbitrary aggregates or change parsing/exception order.",
        ),
        before=(
            "def optimize(values):\n"
            "    keys = []\n"
            "    for value in values:\n"
            "        if value not in keys:\n"
            "            keys.append(value)\n"
            "    return [(key, sum(1 for value in values if value == key)) for key in keys]\n"
        ),
        after=(
            "def optimize(values):\n"
            "    counts = {}\n"
            "    for value in values:\n"
            "        counts[value] = counts.get(value, 0) + 1\n"
            "    return list(counts.items())\n"
        ),
        likely_help="Many input values and many distinct groups, where repeated scans dominate.",
        likely_hurt="Very small inputs or tight memory limits; dictionary overhead can outweigh saved scans.",
    ),
    _Example(
        id="ordered_dedup_set",
        version=1,
        title="Keep first occurrences with a membership set",
        mechanism="Keep output order in a list while using a separate set for membership checks.",
        preconditions=(
            "Input is a plain list containing only exact built-in int and str values, not subclasses.",
            "The input remains unchanged during the call and first-appearance order must be preserved.",
            "The extra set memory is allowed by the task's memory constraint.",
        ),
        pitfalls=(
            "Returning list(set(values)) can change order; removing only adjacent duplicates is incorrect.",
            "Unhashable values, custom equality/hash methods, NaNs, and observable comparison side effects are outside this domain.",
            "A type annotation alone does not establish the runtime input domain.",
        ),
        before=(
            "def optimize(values):\n"
            "    result = []\n"
            "    for value in values:\n"
            "        if value not in result:\n"
            "            result.append(value)\n"
            "    return result\n"
        ),
        after=(
            "def optimize(values):\n"
            "    seen = set()\n"
            "    result = []\n"
            "    for value in values:\n"
            "        if value not in seen:\n"
            "            seen.add(value)\n"
            "            result.append(value)\n"
            "    return result\n"
        ),
        likely_help="Long lists with many distinct values, where scanning the growing result dominates.",
        likely_hurt="Tiny lists, few distinct values, or tight memory limits; set allocation has a cost.",
    ),
    _Example(
        id="reuse_membership_set",
        version=1,
        title="Build a membership set once for repeated lookups",
        mechanism="Move construction of a lookup set outside a filtering loop.",
        preconditions=(
            "Both inputs are plain lists containing only exact built-in int and str values, not subclasses.",
            "The allowed list is unchanged throughout filtering and has no observable comparison side effects.",
            "Output must preserve the order, duplicate occurrences, and values of matching input entries.",
            "The extra set memory is allowed by the task's memory constraint.",
        ),
        pitfalls=(
            "Do not rebuild the set inside the loop; count its construction in the end-to-end measurement.",
            "Consuming an iterator in advance, hashing unhashable values, or freezing a changing collection changes behavior.",
            "Custom equality/hash methods and NaNs are outside this domain; an existing set may need no conversion.",
        ),
        before=(
            "def optimize(values, allowed):\n"
            "    return [value for value in values if value in allowed]\n"
        ),
        after=(
            "def optimize(values, allowed):\n"
            "    allowed_set = set(allowed)\n"
            "    return [value for value in values if value in allowed_set]\n"
        ),
        likely_help="Many lookups against a sizable, stable list of allowed values.",
        likely_hurt="Few lookups, short allowed lists, or an already efficient lookup collection; building the set may cost more.",
    ),
)


def _local_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """Traverse one scope without borrowing facts from nested functions/classes."""
    pending = [scope]
    while pending:
        node = pending.pop()
        yield node
        pending.extend(
            child for child in ast.iter_child_nodes(node)
            if not isinstance(child, _SCOPE_NODES)
        )


def _name(node: ast.AST, value: str) -> bool:
    return isinstance(node, ast.Name) and node.id == value


def _dedup_loops(nodes: list[ast.AST]) -> list[tuple[ast.For, str, str]]:
    initialized: dict[str, int] = {}
    for node in nodes:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if isinstance(node.value, ast.List) and not node.value.elts:
                for target in targets:
                    if isinstance(target, ast.Name):
                        initialized[target.id] = min(initialized.get(target.id, node.lineno), node.lineno)
    matches = []
    for node in nodes:
        if not isinstance(node, ast.For) or not isinstance(node.target, ast.Name):
            continue
        if not isinstance(node.iter, ast.Name):
            continue
        for statement in node.body:
            if not isinstance(statement, ast.If) or not isinstance(statement.test, ast.Compare):
                continue
            test = statement.test
            if not (
                _name(test.left, node.target.id) and len(test.ops) == 1
                and isinstance(test.ops[0], ast.NotIn) and isinstance(test.comparators[0], ast.Name)
            ):
                continue
            output = test.comparators[0].id
            if initialized.get(output, node.lineno) >= node.lineno:
                continue
            for body in statement.body:
                call = body.value if isinstance(body, ast.Expr) else None
                if (
                    isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and _name(call.func.value, output) and call.func.attr == "append"
                    and len(call.args) == 1 and _name(call.args[0], node.target.id)
                    and not call.keywords
                ):
                    matches.append((node, output, node.iter.id))
                    break
    return matches


def _membership_lines(nodes: list[ast.AST]) -> set[int]:
    lines = set()
    for node in nodes:
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            bindings = [node.target.id]
            checks = [part for statement in node.body if not isinstance(statement, _SCOPE_NODES)
                      for part in _local_nodes(statement)]
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            bindings = [part.target.id for part in node.generators if isinstance(part.target, ast.Name)]
            checks = [part for generator in node.generators for condition in generator.ifs
                      if not isinstance(condition, _SCOPE_NODES) for part in _local_nodes(condition)]
        else:
            continue
        for check in checks:
            if not (
                isinstance(check, ast.Compare) and isinstance(check.left, ast.Name)
                and check.left.id in bindings and len(check.ops) == 1
                and isinstance(check.ops[0], (ast.In, ast.NotIn))
                and isinstance(check.comparators[0], ast.Name)
            ):
                continue
            lookup = check.comparators[0].id
            if lookup in bindings:
                continue
            # Avoid the common changing-output-list case and explicit mutation.
            changed = any(
                isinstance(part, ast.Name) and part.id == lookup and isinstance(part.ctx, ast.Store)
                or isinstance(part, ast.Attribute) and _name(part.value, lookup)
                or isinstance(part, ast.Subscript) and _name(part.value, lookup)
                and isinstance(part.ctx, (ast.Store, ast.Del))
                for part in _local_nodes(node)
            )
            if not changed:
                lines.add(check.lineno)
    return lines


def _group_count_lines(nodes: list[ast.AST], dedup: list[tuple[ast.For, str, str]]) -> set[int]:
    lines = set()
    for node in nodes:
        if not isinstance(node, (ast.ListComp, ast.DictComp, ast.For)):
            continue
        loops = node.generators if isinstance(node, (ast.ListComp, ast.DictComp)) else [node]
        for outer in loops:
            if not isinstance(outer.target, ast.Name) or not isinstance(outer.iter, ast.Name):
                continue
            sources = {source for _, output, source in dedup if output == outer.iter.id}
            for call in _local_nodes(node):
                if not (
                    isinstance(call, ast.Call) and _name(call.func, "sum")
                    and len(call.args) == 1 and isinstance(call.args[0], ast.GeneratorExp)
                ):
                    continue
                expression = call.args[0]
                if not (isinstance(expression.elt, ast.Constant) and expression.elt.value == 1
                        and len(expression.generators) == 1):
                    continue
                inner = expression.generators[0]
                if not (isinstance(inner.target, ast.Name) and isinstance(inner.iter, ast.Name)
                        and inner.iter.id in sources and len(inner.ifs) == 1):
                    continue
                comparison = inner.ifs[0]
                if (isinstance(comparison, ast.Compare) and len(comparison.ops) == 1
                        and isinstance(comparison.ops[0], ast.Eq)
                        and isinstance(comparison.left, ast.Name)
                        and isinstance(comparison.comparators[0], ast.Name)
                        and {comparison.left.id, comparison.comparators[0].id}
                        == {inner.target.id, outer.target.id}):
                    lines.add(call.lineno)
    return lines


def retrieve_examples(context: dict[str, Any], limit: int = 2) -> list[dict[str, Any]]:
    """Return at most two bounded cards, in stable mechanism-priority order.

    Only editable source syntax can trigger a card. Task prose, comments,
    annotations, filenames, and profiler text cannot establish applicability.
    """
    if not isinstance(limit, int) or limit <= 0:
        return []
    files = context.get("files")
    if not isinstance(files, list):
        return []
    matches: dict[str, set[tuple[str, int]]] = {card.id: set() for card in _EXAMPLES}
    for file in files:
        if not isinstance(file, dict) or file.get("editable") is not True:
            continue
        source, path = file.get("source"), file.get("path")
        if not isinstance(source, str) or not isinstance(path, str) or len(path) > 512:
            continue
        if len(source) > _MAX_SOURCE_CHARS:
            continue
        try:
            tree = ast.parse(source)
            scopes = [tree, *(node for node in ast.walk(tree)
                             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))]
            for scope in scopes:
                nodes = list(_local_nodes(scope))
                dedup = _dedup_loops(nodes)
                matches["ordered_dedup_set"].update((path, node.lineno) for node, _, _ in dedup)
                matches["reuse_membership_set"].update((path, line) for line in _membership_lines(nodes))
                matches["single_pass_counts"].update((path, line) for line in _group_count_lines(nodes, dedup))
        except (SyntaxError, ValueError, RecursionError):
            continue
    result = []
    for card in _EXAMPLES:
        if not matches[card.id]:
            continue
        serialized = asdict(card)
        serialized["library_version"] = LIBRARY_VERSION
        serialized["matched_locations"] = [
            {"path": path, "line": line} for path, line in sorted(matches[card.id])[:3]
        ]
        serialized["match_scope"] = "Syntax match only; runtime types and preconditions are unverified."
        result.append(serialized)
        if len(result) >= min(limit, 2):
            break
    return result
