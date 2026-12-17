"""Hotspot-aware context: adds a ranked, source-mapped hotspot summary.

HotspotContext wraps SourceContext. It never renames or removes existing context keys;
it only adds ``hotspot_summary`` so other modules keep working unchanged.
"""
from __future__ import annotations

import ast
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from llmopt.context import SourceContext

if TYPE_CHECKING:
    from llmopt.models import TaskSpec

BUILTIN_FILE = "~"  # cProfile reports C-level builtins (list.append, the profiler itself) under "~"


def _find_file(files: list[dict[str, Any]], profile_file: str) -> dict[str, Any] | None:
    """Prefer exact project-relative paths; accept only unambiguous absolute suffixes."""
    profile_path = PurePosixPath(profile_file)
    for entry in files:
        if PurePosixPath(entry["path"]) == profile_path:
            return entry
    if not profile_path.is_absolute():
        return None
    matches = [
        entry for entry in files
        if profile_path.as_posix().endswith("/" + PurePosixPath(entry["path"]).as_posix())
    ]
    return matches[0] if len(matches) == 1 else None


def _symbol_spans(entry: dict[str, Any]) -> list[tuple[str, int, int]]:
    """(name, start_line, end_line) per symbol, with start including decorator lines.

    cProfile reports a function's first line (the first decorator, if any), while
    ast ``lineno`` is the ``def`` line, so the span has to start at the decorator.
    Falls back to the entry's own ``symbols`` when the source is unavailable.
    """
    source = entry.get("source")
    if source is not None:
        try:
            tree = ast.parse(source)
        except SyntaxError:
            tree = None
        if tree is not None:
            spans = []
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and node.end_lineno is not None
                ):
                    start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                    spans.append((node.name, start, node.end_lineno))
            return spans
    return [(s["name"], s["line"], s["end_line"]) for s in entry.get("symbols", [])]


def _find_symbol(entry: dict[str, Any], line: int) -> str | None:
    """Return the innermost symbol containing ``line`` within the matched file."""
    best: tuple[int, str] | None = None
    for name, start, end in _symbol_spans(entry):
        if start <= line <= end:
            span = end - start
            if best is None or span < best[0]:
                best = (span, name)
    return None if best is None else best[1]


def summarize_hotspots(
    profile: dict[str, Any], files: list[dict[str, Any]], top_n: int = 5
) -> dict[str, Any]:
    """Summarize supplied entries; self-time shares exclude any upstream omissions."""
    entries = profile.get("hotspots", [])
    total_self = sum(e.get("self_seconds", 0.0) for e in entries)
    user_code = [e for e in entries if e.get("file") != BUILTIN_FILE]
    user_code.sort(key=lambda e: e.get("cumulative_seconds", 0.0), reverse=True)

    ranked = []
    for rank, e in enumerate(user_code[:top_n], start=1):
        entry = _find_file(files, e["file"])
        self_s = e.get("self_seconds", 0.0)
        ranked.append({
            "rank": rank,
            "function": e["function"],
            "file": e["file"],
            "line": e["line"],
            "symbol": _find_symbol(entry, e["line"]) if entry is not None else None,
            "in_editable_file": entry["editable"] if entry is not None else None,
            "calls": e.get("calls"),
            "self_seconds": self_s,
            "cumulative_seconds": e.get("cumulative_seconds", 0.0),
            "share_of_self_time": round(self_s / total_self, 4) if total_self else None,
        })
    return {
        "total_self_seconds": total_self,
        "user_code": ranked,
        "builtin_entries_omitted": len(entries) - len(user_code),
    }


class HotspotContext(SourceContext):
    def __init__(self, max_chars: int, top_n: int = 5) -> None:
        if type(top_n) is not int or top_n < 0:
            raise ValueError("top_n must be a non-negative integer (0 omits ranked hotspots).")
        super().__init__(max_chars)
        self.top_n = top_n

    def build(self, task: "TaskSpec", original: Path, profile: dict[str, Any]) -> dict[str, Any]:
        context = super().build(task, original, profile)
        context["hotspot_summary"] = summarize_hotspots(
            context["profile"], context["files"], self.top_n
        )
        self._validate_size(context)
        return context
