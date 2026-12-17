"""Which of a set of target lines one call executes (for the oracle's directed size search).

On Python 3.12+ this uses ``sys.monitoring`` LINE events. Each location returns ``DISABLE``
after its first event, so a hot loop costs one callback per line, not one per iteration;
``restart_events()`` re-enables them before the next recorded call. Older Pythons fall back to
``sys.settrace`` with a local tracer installed only in frames of the target files.

Line numbers are the ones the interpreter reports for statements: a continuation line of a
multi-line statement never fires on its own.
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from types import CodeType, FrameType
from typing import Any

_TOOL_NAME = "llmopt-coverage"


def _monitoring_available() -> bool:
    return hasattr(sys, "monitoring")


def record_lines(
    targets: Mapping[str, set[int]], function: Callable[[], Any], *, use_monitoring: bool | None = None,
) -> tuple[dict[str, set[int]], Any]:
    """Call ``function()`` and return ({filename: executed target lines}, its return value).

    ``targets`` maps absolute, resolved filenames to the line numbers of interest. Exceptions
    from ``function`` propagate after recording stops.
    """
    hits: dict[str, set[int]] = {name: set() for name in targets}
    monitoring = _monitoring_available() if use_monitoring is None else use_monitoring
    if monitoring:
        return hits, _with_monitoring(targets, hits, function)
    return hits, _with_settrace(targets, hits, function)


def _with_monitoring(targets: Mapping[str, set[int]], hits: dict[str, set[int]], function: Callable[[], Any]) -> Any:
    monitoring: Any = sys.monitoring  # type: ignore[attr-defined,unused-ignore]
    tool = None
    for candidate in (monitoring.COVERAGE_ID, 4, 5):
        if monitoring.get_tool(candidate) is None:
            tool = candidate
            break
    if tool is None:
        raise RuntimeError("No free sys.monitoring tool id for line coverage.")
    disable = monitoring.DISABLE

    def on_line(code: CodeType, line: int) -> Any:
        wanted = targets.get(code.co_filename)
        if wanted is not None and line in wanted:
            hits[code.co_filename].add(line)
        return disable

    monitoring.use_tool_id(tool, _TOOL_NAME)
    try:
        monitoring.register_callback(tool, monitoring.events.LINE, on_line)
        monitoring.set_events(tool, monitoring.events.LINE)
        # Locations disabled by an earlier recorded call fire again for this one.
        monitoring.restart_events()
        try:
            return function()
        finally:
            monitoring.set_events(tool, 0)
            monitoring.register_callback(tool, monitoring.events.LINE, None)
    finally:
        monitoring.free_tool_id(tool)


def _with_settrace(targets: Mapping[str, set[int]], hits: dict[str, set[int]], function: Callable[[], Any]) -> Any:
    def local(frame: FrameType, event: str, arg: Any) -> Any:
        if event == "line":
            filename = frame.f_code.co_filename
            if frame.f_lineno in targets[filename]:
                hits[filename].add(frame.f_lineno)
        return local

    def global_trace(frame: FrameType, event: str, arg: Any) -> Any:
        return local if frame.f_code.co_filename in targets else None

    previous = sys.gettrace()
    sys.settrace(global_trace)
    try:
        return function()
    finally:
        sys.settrace(previous)
