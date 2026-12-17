"""Static caller/callee discovery for hotspots, over the files already in the model context.

This is deliberately conservative and best effort. A call is reported only when its target can
be resolved by name to a function or method defined in the supplied sources: same-file names,
``self.method()``, ``Class()`` (resolved to ``__init__``), and ``from``/``import`` statements
(including relative imports and one-hop re-exports through ``__init__.py``). Dynamic dispatch,
inheritance, aliasing, callbacks, and anything defined outside the supplied files are not
resolved; they are only counted in ``unresolved_calls``.

``CallGraphContext`` extends ``HotspotContext`` and only adds a ``call_neighborhood`` key.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from llmopt.hotspot_context import HotspotContext, _find_file

if TYPE_CHECKING:
    from llmopt.models import TaskSpec

MAX_RESOLVE_DEPTH = 3  # follows re-exports (``from .x import y`` chains) this many hops
NOTE = (
    "Static, best-effort name resolution over the supplied files only; dynamic dispatch, "
    "inheritance, callbacks, ambiguous bindings, and code outside these files are not resolved."
)


@dataclass(frozen=True)
class Definition:
    file: str
    qualname: str
    start: int  # first decorator line, matching how cProfile reports a function's line
    end: int
    kind: str  # "function" or "class"


@dataclass(frozen=True)
class _Receiver:
    owner: str


@dataclass
class _Scope:
    parent: _Scope | None = None
    bindings: dict[str, Definition | _Receiver | tuple[str, str | None] | None] = field(
        default_factory=dict
    )
    wildcard_import: bool = False

    def bind(
        self, name: str, target: Definition | _Receiver | tuple[str, str | None] | None = None,
    ) -> None:
        # Multiple bindings require flow analysis. Keep the name unresolved instead.
        self.bindings[name] = None if name in self.bindings else target

    def lookup(self, name: str) -> Definition | _Receiver | tuple[str, str | None] | None:
        if self.wildcard_import:
            return None
        if name in self.bindings:
            return self.bindings[name]
        return self.parent.lookup(name) if self.parent is not None else None


@dataclass
class _FileInfo:
    path: str
    module: str | None
    is_package: bool
    editable: bool
    tree: ast.Module
    defs: dict[str, Definition] = field(default_factory=dict)
    nodes: dict[str, ast.AST] = field(default_factory=dict)
    scope: _Scope = field(default_factory=_Scope)
    class_scopes: dict[str, _Scope] = field(default_factory=dict)


def _module_name(path: str, import_roots: list[str]) -> tuple[str | None, bool]:
    """Dotted module name for a project-relative path, using the most specific import root."""
    file_path = PurePosixPath(path)
    if file_path.suffix != ".py":
        return None, False
    best: PurePosixPath | None = None
    for root in import_roots:
        candidate = PurePosixPath(root)
        try:
            file_path.relative_to(candidate)
        except ValueError:
            continue
        if best is None or len(candidate.parts) > len(best.parts):
            best = candidate
    if best is None:
        return None, False
    parts = list(file_path.relative_to(best).with_suffix("").parts)
    is_package = bool(parts) and parts[-1] == "__init__"
    if is_package:
        parts.pop()
    return (".".join(parts) if parts else None), is_package


def _collect_defs(info: _FileInfo, body: list[ast.stmt], prefix: str) -> None:
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.end_lineno is None:
                continue
            qualname = f"{prefix}{node.name}"
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            info.defs[qualname] = Definition(info.path, qualname, start, node.end_lineno, kind)
            info.nodes[qualname] = node
            if isinstance(node, ast.ClassDef):  # methods; functions nested in functions are not split out
                _collect_defs(info, node.body, f"{qualname}.")


def _absolute_module(info: _FileInfo, node: ast.ImportFrom) -> str | None:
    if node.level == 0:
        return node.module
    if info.module is None:
        return None
    package = info.module.split(".")
    if not info.is_package:
        package = package[:-1]
    up = node.level - 1
    if up >= len(package):
        return None
    base = package[: len(package) - up]
    if node.module:
        base = base + node.module.split(".")
    return ".".join(base) or None


class _Bindings(ast.NodeVisitor):
    """Collect one lexical scope without leaking imports from child scopes."""

    def __init__(
        self, info: _FileInfo, scope: _Scope, *, module: bool = False, prefix: str = "",
    ) -> None:
        self.info, self.scope, self.module = info, scope, module
        self.prefix = prefix

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.scope.bind(node.id)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            name = alias.asname or alias.name.split(".")[0]
            module = alias.name if alias.asname else name
            self.scope.bind(name, (module, None))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = _absolute_module(self.info, node)
        for alias in node.names:
            if alias.name == "*":
                # Exports can replace any existing name; resolving them needs
                # information beyond the explicit bindings collected here.
                self.scope.wildcard_import = True
            else:
                target = (module, alias.name) if module is not None else None
                self.scope.bind(alias.asname or alias.name, target)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        target = self.info.defs.get(self.prefix + node.name) if self.module else None
        self.scope.bind(node.name, target)
        for expression in [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults]:
            if expression is not None:
                self.visit(expression)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        target = self.info.defs.get(self.prefix + node.name) if self.module else None
        self.scope.bind(node.name, target)
        for expression in [*node.decorator_list, *node.bases, *node.keywords]:
            self.visit(expression)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expression in [*node.args.defaults, *node.args.kw_defaults]:
            if expression is not None:
                self.visit(expression)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        # Loop targets belong to the comprehension, but walrus assignments in its
        # expressions belong to the enclosing function and must still be collected.
        self.visit(node.iter)
        for condition in node.ifs:
            self.visit(condition)

    def visit_Global(self, node: ast.Global | ast.Nonlocal) -> None:
        # Writes through global/nonlocal declarations need flow analysis too.
        for name in node.names:
            self.scope.bind(name)

    visit_Nonlocal = visit_Global

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name is not None:
            self.scope.bind(node.name)
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs | ast.MatchStar) -> None:
        if node.name is not None:
            self.scope.bind(node.name)
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest is not None:
            self.scope.bind(node.rest)
        self.generic_visit(node)


def _function_scope(
    info: _FileInfo, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    parent: _Scope, owner: str | None = None,
) -> _Scope:
    scope = _Scope(parent)
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    parameters = [*positional, *args.kwonlyargs]
    parameters += [arg for arg in (args.vararg, args.kwarg) if arg is not None]
    for arg in parameters:
        scope.bind(arg.arg)
    if owner and positional and positional[0].arg in {"self", "cls"}:
        if not any(isinstance(d, ast.Name) and d.id == "staticmethod"
                   for d in getattr(node, "decorator_list", [])):
            scope.bindings[positional[0].arg] = _Receiver(owner)
    collector = _Bindings(info, scope)
    for statement in [node.body] if isinstance(node, ast.Lambda) else node.body:
        collector.visit(statement)
    return scope


def _dotted(node: ast.expr) -> list[str] | None:
    """``a.b.c`` -> ["a", "b", "c"]; None for anything that is not a plain name chain."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return parts[::-1]


class _Project:
    def __init__(self, files: list[dict[str, Any]], import_roots: list[str]) -> None:
        self.infos: dict[str, _FileInfo] = {}
        self.modules: dict[str, _FileInfo | None] = {}
        for entry in files:
            source = entry.get("source")
            if source is None:
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            module, is_package = _module_name(entry["path"], import_roots)
            info = _FileInfo(entry["path"], module, is_package, bool(entry.get("editable")), tree)
            _collect_defs(info, tree.body, "")
            self.infos[info.path] = info
            if module is not None:
                # Context-file order does not establish Python's import target.
                # Keep collisions unresolved rather than selecting the first file.
                self.modules[module] = None if module in self.modules else info
        for info in self.infos.values():
            _Bindings(info, info.scope, module=True).visit(info.tree)
            for qualname, node in info.nodes.items():
                if isinstance(node, ast.ClassDef):
                    scope = _Scope()
                    collector = _Bindings(info, scope, module=True, prefix=qualname + ".")
                    for statement in node.body:
                        collector.visit(statement)
                    info.class_scopes[qualname] = scope

    @staticmethod
    def _member(info: _FileInfo, definition: Definition, parts: list[str]) -> Definition | None:
        for part in parts:
            if definition.kind != "class":
                return None
            scope = info.class_scopes.get(definition.qualname)
            binding = scope.lookup(part) if scope is not None else None
            if not isinstance(binding, Definition):
                return None
            definition = binding
        return definition

    def resolve_symbol(self, module: str, qualname: str, depth: int = 0) -> Definition | None:
        """Find ``qualname`` in ``module``, following re-exports through its own imports."""
        info = self.modules.get(module)
        if info is None or depth > MAX_RESOLVE_DEPTH:
            return None
        head, _, rest = qualname.partition(".")
        binding = info.scope.lookup(head)
        if isinstance(binding, Definition):
            definition = self._member(info, binding, rest.split(".") if rest else [])
            return self._class_to_init(info, definition) if definition is not None else None
        if isinstance(binding, tuple):
            target_module, attribute = binding
            if attribute is None:
                return None
            joined = f"{attribute}.{rest}" if rest else attribute
            return self.resolve_symbol(target_module, joined, depth + 1)
        return None

    @staticmethod
    def _class_to_init(info: _FileInfo, definition: Definition) -> Definition | None:
        if definition.kind == "class":
            scope = info.class_scopes.get(definition.qualname)
            if scope is not None and "__init__" in scope.bindings:
                binding = scope.lookup("__init__")
                return binding if isinstance(binding, Definition) and binding.kind == "function" else None
        return definition

    def resolve_call(self, info: _FileInfo, scope: _Scope, parts: list[str]) -> Definition | None:
        binding = scope.lookup(parts[0])
        if isinstance(binding, Definition):
            if len(parts) == 1:
                return self._class_to_init(info, binding)
            if binding.kind == "class":
                found = self._member(info, binding, parts[1:])
                return self._class_to_init(info, found) if found is not None else None
            return None
        if isinstance(binding, _Receiver) and len(parts) == 2:
            owner = info.defs.get(binding.owner)
            found = self._member(info, owner, parts[1:]) if owner is not None else None
            return found if found is not None and found.kind == "function" else None
        if isinstance(binding, tuple):
            module, attribute = binding
            if len(parts) == 1:
                return None if attribute is None else self.resolve_symbol(module, attribute)
            if attribute is None:  # ``import pkg.sub as alias`` / ``import pkg``
                return self.resolve_symbol(".".join([module, *parts[1:-1]]), parts[-1])
            submodule = f"{module}.{attribute}"
            if submodule in self.modules:  # ``from pkg import helpers`` then ``helpers.f()``
                return self.resolve_symbol(".".join([submodule, *parts[1:-1]]), parts[-1])
            return self.resolve_symbol(module, ".".join([attribute, *parts[1:]]))  # imported class
        return None


@dataclass
class _Edges:
    calls: dict[tuple[str, str], int] = field(default_factory=dict)  # target key -> call sites
    unresolved: int = 0


class _Calls(ast.NodeVisitor):
    """Retain each call's scope, including nested functions grouped with their parent."""

    def __init__(self, info: _FileInfo, scope: _Scope) -> None:
        self.info, self.scope = info, scope
        self.calls: list[tuple[ast.Call, _Scope]] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append((node, self.scope))
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for expression in [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults]:
            if expression is not None:
                self.visit(expression)
        nested = _Calls(self.info, _function_scope(self.info, node, self.scope))
        for statement in node.body:
            nested.visit(statement)
        self.calls.extend(nested.calls)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expression in [*node.args.defaults, *node.args.kw_defaults]:
            if expression is not None:
                self.visit(expression)
        nested = _Calls(self.info, _function_scope(self.info, node, self.scope))
        nested.visit(node.body)
        self.calls.extend(nested.calls)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        # Nested class bodies have different lookup rules; do not claim resolved targets.
        unknown = _Scope()
        self.calls.extend((call, unknown) for call in ast.walk(node) if isinstance(call, ast.Call))

    def visit_ListComp(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
    ) -> None:
        # The first iterable is evaluated outside the comprehension's local scope.
        self.visit(node.generators[0].iter)
        scope = _Scope(self.scope)
        for generator in node.generators:
            for target in ast.walk(generator.target):
                if isinstance(target, ast.Name):
                    scope.bind(target.id)
        nested = _Calls(self.info, scope)
        for index, generator in enumerate(node.generators):
            if index:
                nested.visit(generator.iter)
            for condition in generator.ifs:
                nested.visit(condition)
        expressions = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        for expression in expressions:
            nested.visit(expression)
        self.calls.extend(nested.calls)

    visit_SetComp = visit_ListComp
    visit_DictComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp


def _build_edges(project: _Project) -> dict[tuple[str, str], _Edges]:
    graph: dict[tuple[str, str], _Edges] = {}
    for info in project.infos.values():
        for qualname, definition in info.defs.items():
            if definition.kind != "function":
                continue
            node = info.nodes[qualname]
            assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            owner = qualname.rpartition(".")[0] or None
            scope = _function_scope(info, node, info.scope, owner)
            visitor = _Calls(info, scope)
            for statement in node.body:
                visitor.visit(statement)
            edges = _Edges()
            for call, call_scope in visitor.calls:
                parts = _dotted(call.func)
                target = project.resolve_call(info, call_scope, parts) if parts else None
                if target is None:
                    edges.unresolved += 1
                    continue
                key = (target.file, target.qualname)
                edges.calls[key] = edges.calls.get(key, 0) + 1
            graph[(info.path, qualname)] = edges
    return graph


def _containing_function(info: _FileInfo, line: int) -> Definition | None:
    best: Definition | None = None
    for definition in info.defs.values():
        if definition.kind != "function" or not definition.start <= line <= definition.end:
            continue
        if best is None or definition.end - definition.start < best.end - best.start:
            best = definition
    return best


def _neighbor(project: _Project, key: tuple[str, str], sites: int) -> dict[str, Any]:
    info = project.infos[key[0]]
    return {
        "symbol": key[1], "file": key[0], "line": info.defs[key[1]].start,
        "in_editable_file": info.editable, "call_sites": sites,
    }


def _ranked(
    project: _Project, counts: dict[tuple[str, str], int], limit: int
) -> tuple[list[dict[str, Any]], int]:
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [_neighbor(project, key, sites) for key, sites in ordered[:limit]], max(
        0, len(ordered) - limit
    )


def summarize_call_neighborhood(
    hotspot_summary: dict[str, Any],
    files: list[dict[str, Any]],
    import_roots: list[str],
    max_neighbors: int = 8,
) -> dict[str, Any]:
    project = _Project(files, import_roots)
    graph = _build_edges(project)
    callers_of: dict[tuple[str, str], dict[tuple[str, str], int]] = {}
    for caller, edges in graph.items():
        for target, sites in edges.calls.items():
            callers_of.setdefault(target, {})[caller] = sites

    # Several profile rows can sit in one function (e.g. a <genexpr> inside summarize); emit
    # each function once and list every hotspot rank that maps to it.
    ranks: dict[tuple[str, str], list[int]] = {}
    for hot in hotspot_summary.get("user_code", []):
        entry = _find_file(files, hot["file"])
        info = project.infos.get(entry["path"]) if entry is not None else None
        definition = _containing_function(info, hot["line"]) if info is not None else None
        if definition is not None:
            ranks.setdefault((definition.file, definition.qualname), []).append(hot["rank"])

    hotspots: list[dict[str, Any]] = []
    for key, hotspot_ranks in ranks.items():
        callers, callers_omitted = _ranked(project, callers_of.get(key, {}), max_neighbors)
        callees, callees_omitted = _ranked(project, graph[key].calls, max_neighbors)
        hotspots.append({
            "ranks": hotspot_ranks, "symbol": key[1], "file": key[0],
            "callers": callers, "callers_omitted": callers_omitted,
            "callees": callees, "callees_omitted": callees_omitted,
            "unresolved_calls": graph[key].unresolved,
        })
    return {"method": "static-ast", "note": NOTE, "hotspots": hotspots}


class CallGraphContext(HotspotContext):
    def __init__(self, max_chars: int, top_n: int = 5, max_neighbors: int = 8) -> None:
        if type(max_neighbors) is not int or max_neighbors < 0:
            raise ValueError("max_neighbors must be a non-negative integer (0 omits neighbor lists).")
        super().__init__(max_chars, top_n)
        self.max_neighbors = max_neighbors

    def build(self, task: "TaskSpec", original: Path, profile: dict[str, Any]) -> dict[str, Any]:
        context = super().build(task, original, profile)
        context["call_neighborhood"] = summarize_call_neighborhood(
            context["hotspot_summary"], context["files"], task.project.import_roots,
            self.max_neighbors,
        )
        self._validate_size(context)
        return context
