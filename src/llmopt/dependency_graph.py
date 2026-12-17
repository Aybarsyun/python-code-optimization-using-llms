"""Repository import graph, without importing or executing target source.

Edges point from importer to imported file. These are potential dependencies,
including conditional and function-local imports, not a function call graph.
No edit permissions are granted and no optimizer behavior is changed.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tokenize
from typing import Any


EXCLUDED = {'.git', '.hg', '.svn', '.venv', 'venv', '__pycache__',
            '.pytest_cache', '.mypy_cache', '.ruff_cache', 'node_modules',
            'build', 'dist', 'runs'}


@dataclass
class DependencyGraph:
    root: str
    import_roots: list[str]
    modules: dict[str, str | None]  # file path -> importable module name
    edges: list[dict[str, Any]]
    diagnostics: list[dict[str, Any]]

    def affected(self, changed: str) -> list[str]:
        """All direct/indirect importers; exclude the changed file even in cycles."""
        if changed not in self.modules:
            raise ValueError(f'Unknown Python file: {changed}')
        reverse: dict[str, set[str]] = defaultdict(set)
        for edge in self.edges:
            reverse[edge['target']].add(edge['source'])
        visited = {changed}
        pending = [changed]
        while pending:
            for source in reverse[pending.pop()]:
                if source not in visited:
                    visited.add(source)
                    pending.append(source)
        return sorted(visited - {changed})

    def as_dict(self) -> dict[str, Any]:
        return {'schema_version': 1, 'root': self.root,
                'import_roots': self.import_roots,
                'edge_direction': 'importer -> imported module',
                'nodes': [{'path': p, 'module': m} for p, m in sorted(self.modules.items())],
                'edges': self.edges, 'diagnostics': self.diagnostics}


def scan_repository(root: Path, import_roots: list[str] | None = None) -> DependencyGraph:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Repository root must be a directory')
    # Common defaults, not universal layout inference. Custom roots are explicit.
    names = import_roots if import_roots is not None else (
        ['.', 'src'] if (root / 'src').is_dir() and not (root / 'src').is_symlink() else ['.'])
    if not names:
        raise ValueError('At least one import root is required')
    roots = []
    for name in names:
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Import root must stay inside repository: {name}')
        path = root
        for part in relative.parts:
            path /= part
            if path.is_symlink():
                raise ValueError(f'Symlink import root is not supported: {name}')
        if not path.is_dir():
            raise ValueError(f'Import root is not a directory: {name}')
        roots.append(path)
    roots = sorted(set(roots), key=lambda p: (-len(p.parts), str(p)))
    modules: dict[str, str | None] = {}
    index: dict[str, list[str]] = defaultdict(list)
    diagnostics: list[dict[str, Any]] = []
    trees: dict[str, ast.Module] = {}
    packages: set[str] = set()

    def note(path: str, kind: str, **details: Any) -> None:
        diagnostics.append({'path': path, 'kind': kind, **details})

    for folder, directories, files in os.walk(root, followlinks=False):
        directories[:] = sorted(d for d in directories if d not in EXCLUDED
                                 and not d.endswith('.egg-info')
                                 and not (Path(folder) / d).is_symlink())
        for filename in sorted(files):
            path = Path(folder) / filename
            if path.suffix != '.py':
                continue
            key = path.relative_to(root).as_posix()
            if path.is_symlink():
                note(key, 'skipped_symlink')
                continue
            module = None
            for import_root in roots:
                if path.is_relative_to(import_root):
                    parts = list(path.relative_to(import_root).with_suffix('').parts)
                    if parts[-1] == '__init__':
                        parts.pop()
                        packages.add(key)
                    if parts and all(part.isidentifier() for part in parts):
                        module = '.'.join(parts)
                    break
            modules[key] = module
            if module:
                index[module].append(key)
            else:
                note(key, 'unmapped_module')
            try:
                with tokenize.open(path) as handle:
                    trees[key] = ast.parse(handle.read(), filename=key)
            except (OSError, SyntaxError, UnicodeError, LookupError) as exc:
                note(key, 'parse_error', message=str(exc))

    namespaces = {'.'.join(name.split('.')[:i])
                  for name in index for i in range(1, len(name.split('.')))}
    for name, paths in sorted(index.items()):
        if len(paths) > 1:
            diagnostics.append({'kind': 'ambiguous_module', 'module': name, 'paths': sorted(paths)})
    edges: list[dict[str, Any]] = []
    seen = set()

    def resolve(source: str, name: str, line: int) -> bool:
        candidates = index.get(name, [])
        if len(candidates) > 1:
            note(source, 'ambiguous_import', module=name, line=line)
            return False
        if candidates:
            target = candidates[0]
            identity = (source, target, line)
            if source != target and identity not in seen:
                edges.append({'source': source, 'target': target, 'line': line})
                seen.add(identity)
            return True
        if name in namespaces:
            return True  # Namespace package has no __init__.py file.
        note(source, 'unresolved_import', module=name, line=line)
        return False

    for source, tree in sorted(trees.items()):
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    resolve(source, alias.name, node.lineno)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ''
                if node.level:
                    module = modules[source]
                    parts = module.split('.') if module else []
                    if source not in packages:
                        parts = parts[:-1]
                    if node.level > len(parts):
                        note(source, 'invalid_relative_import', line=node.lineno)
                        continue
                    base = '.'.join(parts[:len(parts) - node.level + 1] + ([base] if base else []))
                resolve(source, base, node.lineno)
                for alias in node.names:
                    child = f'{base}.{alias.name}'
                    # from pkg import name may import a symbol or a submodule.
                    # Record a submodule edge only when that module is present.
                    if alias.name != '*' and (child in index or child in namespaces):
                        resolve(source, child, node.lineno)
                    if alias.name == '*':
                        note(source, 'wildcard_import', module=base, line=node.lineno)
            elif isinstance(node, ast.Call):
                if (isinstance(node.func, ast.Name) and node.func.id == '__import__'
                    or isinstance(node.func, ast.Attribute) and node.func.attr == 'import_module'):
                    note(source, 'possible_dynamic_import', line=node.lineno)

    return DependencyGraph(str(root), [p.relative_to(root).as_posix() for p in roots],
                           modules, sorted(edges, key=lambda e: (e['source'], e['target'], e['line'])),
                           diagnostics)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('--import-root', action='append', dest='import_roots')
    parser.add_argument('--changed', help='Repository-relative Python file to analyze')
    parser.add_argument('--output', type=Path, help='Optional JSON report path')
    args = parser.parse_args()
    try:
        graph = scan_repository(args.repository, args.import_roots)
        report = graph.as_dict()
        if args.changed:
            report['impact'] = {'changed': args.changed, 'potentially_affected': graph.affected(args.changed)}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding='utf-8')
        print(f'Saved {len(graph.modules)} Python files and {len(graph.edges)} import edges to {args.output}')
    else:
        print(rendered, end='')


if __name__ == '__main__':
    main()
