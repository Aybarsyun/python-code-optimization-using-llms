from __future__ import annotations

import ast
import difflib
import hashlib
import os
import re
import stat
import sys
from collections.abc import Sequence
from pathlib import Path

from llmopt.errors import PatchError
from llmopt.models import Constraints, PatchMetrics, Proposal
from llmopt.paths import contained_path, copy_snapshot, file_hash


def import_roots(tree: ast.AST) -> set[str]:
    result: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            result.add(node.module.split(".")[0])
    return result


def public_signatures(tree: ast.Module) -> dict[str, str]:
    signatures: dict[str, list[str]] = {}

    def record(name: str, value: str) -> None:
        # Keep overloads, conditional definitions, and property accessors separately.
        signatures.setdefault(name, []).append(value)

    def visit(nodes: list[ast.stmt], prefix: str = "") -> None:
        for node in nodes:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_") and not node.name.startswith("__"):
                    continue
                value = (
                    type(node).__name__, ast.dump(node.args),
                    ast.dump(node.returns) if node.returns else None,
                    tuple(ast.dump(item) for item in node.decorator_list),
                )
                record(prefix + node.name, repr(value))
            elif isinstance(node, ast.ClassDef):
                if node.name.startswith("_"):
                    continue
                record(prefix + node.name, repr((
                    [ast.dump(item) for item in node.bases],
                    [ast.dump(item) for item in node.keywords],
                    [ast.dump(item) for item in node.decorator_list],
                )))
                visit(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(item, ast.Name) and item.id == "__all__" for item in targets):
                    record(prefix + "__all__", ast.dump(node))
            else:
                # Control-flow blocks keep the surrounding public scope. Function
                # bodies are deliberately not visited, so their locals stay private.
                visit_blocks(node, prefix)

    def visit_blocks(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                visit([child], prefix)
            else:
                visit_blocks(child, prefix)

    visit(tree.body)
    return {name: repr(values) for name, values in signatures.items()}


def _local_roots(original: Path, import_paths: Sequence[str]) -> set[str]:
    roots: set[str] = set()
    for relative in import_paths:
        directory = original if relative == "." else contained_path(original, relative)
        if directory.is_dir():
            roots.update(path.stem for path in directory.glob("*.py"))
            roots.update(path.name for path in directory.iterdir() if path.is_dir())
    return roots


def _lines(text: str) -> list[str]:
    """Lines split on newline characters only, endings kept.

    str.splitlines also splits on form feeds and other Unicode separators that Python
    allows inside a line, which would put "No newline" markers mid-hunk and break the patch.
    """
    return re.findall(r"[^\n]*\n|[^\n]+\Z", text)


def apply_proposal(
    proposal: Proposal,
    original: Path,
    destination: Path,
    editable: list[str],
    constraints: Constraints,
    *,
    import_paths: Sequence[str] | None = None,
) -> tuple[PatchMetrics, str]:
    if len(proposal.edits) > constraints.max_files:
        raise PatchError("Patch exceeds max_files.")
    seen: set[str] = set()
    additions = deletions = 0
    added_imports: set[str] = set()
    diffs: list[str] = []
    contents: dict[str, str] = {}
    allowed_imports = set(sys.stdlib_module_names) | _local_roots(
        original, import_paths if import_paths is not None else (".", "src"),
    )
    for existing in original.rglob("*.py"):
        try:
            allowed_imports.update(import_roots(ast.parse(existing.read_text(encoding="utf-8"))))
        except (SyntaxError, UnicodeError):
            continue
    for edit in sorted(proposal.edits, key=lambda item: item.path):
        if edit.path in seen:
            raise PatchError(f"Duplicate edit: {edit.path}")
        seen.add(edit.path)
        if edit.path not in editable:
            raise PatchError(f"File is not editable: {edit.path}")
        try:
            source = contained_path(original, edit.path, must_exist=True)
            before = source.read_bytes().decode("utf-8")
            if file_hash(source) != edit.original_sha256:
                raise PatchError(f"Stale original_sha256 for {edit.path}")
            after = edit.content
            # Keep the file's own conventions: the model sees LF text (the context reads files
            # in text mode), so CRLF files get their line endings back, and a final newline is
            # added only where the original had one, so returning the file unchanged is a no-op.
            if before.endswith("\n") and not after.endswith("\n"):
                after += "\n"
            if "\r\n" in before and "\r" not in after:
                after = after.replace("\n", "\r\n")
            if len(after.encode("utf-8")) > constraints.max_file_bytes:
                raise PatchError(f"File exceeds max_file_bytes: {edit.path}")
            old_tree = ast.parse(before, filename=edit.path)
            new_tree = ast.parse(after, filename=edit.path)
            compile(new_tree, edit.path, "exec")
        except (OSError, ValueError, SyntaxError, RecursionError, MemoryError) as exc:
            # Deeply nested model output exhausts the parser's recursion: one bad candidate.
            raise PatchError(f"Invalid Python edit for {edit.path}: {type(exc).__name__}: {exc}") from exc
        if before == after:
            continue
        try:
            if constraints.preserve_signatures:
                old_api, new_api = public_signatures(old_tree), public_signatures(new_tree)
                changed = [name for name, value in old_api.items() if new_api.get(name) != value]
                if changed:
                    raise PatchError(f"Public signature changed in {edit.path}: {', '.join(changed)}")
            imports = import_roots(new_tree) - import_roots(old_tree)
        except RecursionError as exc:
            raise PatchError(f"Edit for {edit.path} is nested too deeply to analyze.") from exc
        external = imports - allowed_imports
        if external and not constraints.allow_new_third_party_imports:
            raise PatchError(f"New third-party import roots: {', '.join(sorted(external))}")
        added_imports.update(imports)
        old_lines, new_lines = _lines(before), _lines(after)
        for tag, left0, left1, right0, right1 in difflib.SequenceMatcher(
            a=old_lines, b=new_lines, autojunk=False,
        ).get_opcodes():
            if tag in {"delete", "replace"}:
                deletions += left1 - left0
            if tag in {"insert", "replace"}:
                additions += right1 - right0
        for line in difflib.unified_diff(
            old_lines, new_lines, fromfile=f"a/{edit.path}", tofile=f"b/{edit.path}",
        ):
            diffs.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
        contents[edit.path] = after
    if not contents:
        raise PatchError("Proposal makes no source changes.")
    if additions + deletions > constraints.max_changed_lines:
        raise PatchError("Patch exceeds max_changed_lines (additions + deletions).")
    copy_snapshot(original, destination)
    for name, content in contents.items():
        target = contained_path(destination, name, must_exist=True)
        mode = stat.S_IMODE(target.stat().st_mode)
        os.chmod(target, 0o644)
        target.write_text(content, encoding="utf-8", newline="")
        os.chmod(target, 0o444 | (mode & 0o111))
    diff = "".join(diffs)
    metrics = PatchMetrics(
        changed_files=len(contents), added_lines=additions, removed_lines=deletions,
        added_imports=sorted(added_imports), sha256=hashlib.sha256(diff.encode()).hexdigest(),
    )
    return metrics, diff
