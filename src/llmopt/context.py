from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Protocol

from llmopt.errors import ConfigurationError
from llmopt.models import TaskSpec
from llmopt.paths import contained_path, file_hash
from llmopt.storage import canonical_json


class ContextBuilder(Protocol):
    def build(self, task: TaskSpec, original: Path, profile: dict[str, Any]) -> dict[str, Any]: ...


class SourceContext:
    def __init__(self, max_chars: int) -> None:
        self.max_chars = max_chars

    def build(self, task: TaskSpec, original: Path, profile: dict[str, Any]) -> dict[str, Any]:
        files = []
        for name in dict.fromkeys(task.project.editable + task.project.context):
            path = contained_path(original, name, must_exist=True)
            try:
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=name)
            except (OSError, UnicodeError, SyntaxError, ValueError) as exc:
                raise ConfigurationError(f"Cannot read Python context from {name}: {exc}") from exc
            symbols = [
                {"name": node.name, "line": node.lineno, "end_line": node.end_lineno}
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            ]
            files.append({
                "path": name, "editable": name in task.project.editable,
                "original_sha256": file_hash(path), "source": source, "symbols": symbols,
            })
        context = {
            "task": task.name, "description": task.description,
            "constraints": task.constraints.model_dump(),
            "workloads": [case.model_dump() for case in task.workload.search],
            "profile": profile, "files": files,
        }
        self._validate_size(context)
        return context

    def _validate_size(self, context: dict[str, Any]) -> None:
        if len(canonical_json(context)) > self.max_chars:
            raise ConfigurationError("Context exceeds max_context_chars; narrow editable/context files.")
