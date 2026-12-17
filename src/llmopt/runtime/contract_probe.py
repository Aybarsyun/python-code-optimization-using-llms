"""Worker side of the behavior contract: observe the ORIGINAL with the facts a rewrite must keep.

Three worker actions, all cheap and all run on the original before the first model call:

- ``contract``: every case goes through the adapter's own ``observe``. ``capture_call`` is
  wrapped for the duration, so the adapter and its inputs stay exactly as declared, and the
  wrapper also records what ``observe`` cannot: each argument before the call, whether the
  result IS an argument, whether output elements keep the type (and identity, for mutable
  elements) of the equal input elements, and how equal values of different types are ordered.
- ``growth``: time ONE call per size on a doubling ladder (advisory; never a reported number).
- ``line_profile``: count executed lines of the project's files during one call.

Values are compacted per argument (a digest above ``compact_over`` bytes), so equality stays
exact while the worker output stays small.
"""
from __future__ import annotations

import inspect
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llmopt.runtime import observations
from llmopt.runtime.common import load_adapter

CONTRACT_COMPACT = 4000
NUMBER_TYPES = (int, float)


def _type_name(value: Any) -> str:
    kind = type(value)
    return kind.__qualname__ if kind.__module__ == "builtins" else f"{kind.__module__}.{kind.__qualname__}"


def _encoded(value: Any, limit: int) -> Any:
    try:
        return observations.compact(observations.encode(value), limit)
    except (observations.UnsupportedObservation, RecursionError, ValueError) as exc:
        return ["unsupported", f"{type(exc).__name__}: {str(exc)[:200]}"]


def _elements(value: Any) -> list[Any] | None:
    if type(value) in (list, tuple):
        return list(value)
    if type(value) in (set, frozenset):
        return list(value)
    if type(value) is dict:
        return list(value.keys()) + list(value.values())
    return None


def _hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _is_number(value: Any) -> bool:
    return type(value) in NUMBER_TYPES


def _argument_profile(value: Any) -> dict[str, Any]:
    """What an argument looks like: container type, element types, hashability, int/float ties."""
    profile: dict[str, Any] = {"type": _type_name(value)}
    if hasattr(value, "__len__"):
        try:
            profile["length"] = len(value)
        except TypeError:
            pass
    items = _elements(value)
    if items is None:
        return profile
    profile["element_types"] = sorted({_type_name(item) for item in items})[:8]
    profile["unhashable_elements"] = sum(1 for item in items if not _hashable(item))
    by_value: dict[Any, set[type]] = {}
    for item in items:
        if _is_number(item) and not (type(item) is float and math.isnan(item)):
            by_value.setdefault(item, set()).add(type(item))
    profile["equal_int_float"] = sum(1 for types in by_value.values() if len(types) > 1)
    return profile


def _number_pool(arguments: list[Any]) -> dict[Any, set[type]]:
    pool: dict[Any, set[type]] = {}
    for argument in arguments:
        for item in _elements(argument) or []:
            if _is_number(item) and not (type(item) is float and math.isnan(item)):
                pool.setdefault(item, set()).add(type(item))
    return pool


def _provenance(result: Any, before: list[Any]) -> dict[str, Any] | None:
    """Do output elements keep the type (numbers) or identity (mutable objects) of input elements?"""
    items = _elements(result)
    if items is None:
        return None
    pool = _number_pool(before)
    checked = kept = mixed = 0
    for item in items:
        if not _is_number(item) or (type(item) is float and math.isnan(item)):
            continue
        types = pool.get(item)
        if not types:
            continue
        checked += 1
        kept += type(item) in types
        mixed += len(types) > 1
    identities = {id(element) for argument in before for element in (_elements(argument) or [])
                  if not _hashable(element)}
    mutable = [item for item in items if not _hashable(item)]
    return {
        "numbers_checked": checked, "numbers_kept": kept, "numbers_ambiguous": mixed,
        "mutable_elements": len(mutable),
        "mutable_shared": sum(1 for item in mutable if id(item) in identities),
    }


def _tie_order(result: Any, before: list[Any]) -> dict[str, Any] | None:
    """Order of equal numbers of different types (1 and 1.0) when the result permutes an argument."""
    if type(result) not in (list, tuple):
        return None
    for argument in before:
        if type(argument) not in (list, tuple) or len(argument) != len(result) or not argument:
            continue
        if not all(_is_number(item) for item in argument) or not all(_is_number(item) for item in result):
            continue
        if any(type(item) is float and math.isnan(item) for item in argument):
            continue
        try:
            if sorted(argument) != sorted(result):
                continue
        except TypeError:
            continue
        groups: dict[Any, list[str]] = {}
        for item in argument:
            groups.setdefault(item, []).append(type(item).__name__)
        outputs: dict[Any, list[str]] = {}
        for item in result:
            outputs.setdefault(item, []).append(type(item).__name__)
        tied = [value for value, names in groups.items() if len(set(names)) > 1]
        if not tied:
            return None
        stable = all(outputs[value] == groups[value] for value in tied)
        reversed_ = all(outputs[value] == groups[value][::-1] for value in tied)
        return {"groups": len(tied), "order": "stable" if stable else "reversed" if reversed_ else "other"}
    return None


def _typed(value: Any) -> tuple[str, Any]:
    return type(value).__name__, value


def _sorted_permutation(before: Any, after: Any) -> bool | None:
    """Is ``after`` the elements of ``before`` (same values AND types) in ascending order?

    True: a sorted rearrangement; False: a rearrangement that is NOT in ascending order; None: not a
    rearrangement of ``before`` (same order, other elements) or not comparable (unknown, never evidence)."""
    if type(before) not in (list, tuple) or type(after) not in (list, tuple) or len(before) != len(after):
        return None
    try:
        if any(type(item) is float and math.isnan(item) for item in before):
            return None
        if list(map(_typed, before)) == list(map(_typed, after)):
            return None  # not rearranged
        if sorted(before) != sorted(after) or sorted(map(_typed, before)) != sorted(map(_typed, after)):
            return None
        return all(not after[index + 1] < after[index] for index in range(len(after) - 1))
    except TypeError:
        return None


class Recorder:
    """Wraps ``capture_call``: same observation for the adapter, plus a contract record."""

    def __init__(self, compact_over: int) -> None:
        self.compact_over = compact_over
        self.records: list[dict[str, Any]] = []
        self.real = observations.capture_call

    def __call__(
        self, function: Callable[..., Any], args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None, *, compact_over: int | None = None,
    ) -> dict[str, Any]:
        keywords = {} if kwargs is None else kwargs
        limit = self.compact_over
        before = [_encoded(argument, limit) for argument in args]
        before_keywords = {name: _encoded(value, limit) for name, value in keywords.items()}
        shallow = [list(argument) if type(argument) in (list, tuple) else argument for argument in args]
        profiles = [_argument_profile(argument) for argument in args]
        # Equal int and float values anywhere in the inputs (1 in one list, 1.0 in another).
        pool = _number_pool(list(args) + [list(args)])
        holder: dict[str, Any] = {}

        def call(*inner_args: Any, **inner_kwargs: Any) -> Any:
            holder["result"] = function(*inner_args, **inner_kwargs)
            return holder["result"]

        started = time.perf_counter()
        observation = self.real(call, args, kwargs, compact_over=compact_over)
        elapsed = time.perf_counter() - started
        result = holder.get("result")
        record: dict[str, Any] = {
            "function": getattr(function, "__name__", "function"),
            "seconds": elapsed,
            "args_before": before, "kwargs_before": before_keywords,
            "args_after": [_encoded(argument, limit) for argument in args],
            "kwargs_after": {name: _encoded(value, limit) for name, value in keywords.items()},
            "lengths_after": [len(argument) if type(argument) in (list, dict, set, bytearray) else None
                              for argument in args],
            "argument_profiles": profiles,
            # Per argument: left as its own elements in ascending order (True), out of order (False)?
            "sorted_after": [_sorted_permutation(shallow[index], argument) for index, argument in enumerate(args)],
            "equal_int_float": sum(1 for types in pool.values() if len(types) > 1),
            "exception": observation.get("exception"),
            "stdout": observation.get("stdout", "")[:400], "stdout_chars": len(observation.get("stdout", "")),
            "stderr_chars": len(observation.get("stderr", "")),
        }
        try:
            record["parameters"] = list(inspect.signature(function).parameters)
        except (TypeError, ValueError):
            record["parameters"] = []
        if observation.get("exception") is None:
            record["result"] = _encoded(result, limit)
            record["result_type"] = _type_name(result)
            items = _elements(result)
            if items is not None:
                record["result_element_types"] = sorted({_type_name(item) for item in items})[:8]
            record["result_is_argument"] = [index for index, value in enumerate(args) if value is result] if (
                isinstance(result, observations.MUTABLE_CONTAINERS)
            ) else []
            record["provenance"] = _provenance(result, shallow)
            record["ties"] = _tie_order(result, shallow)
            # A NEW result that permutes an argument: in ascending order or not (None: no such argument).
            if not any(value is result for value in args):
                record["result_sorted"] = next((flag for flag in (
                    _sorted_permutation(value, result) for value in shallow) if flag is not None), None)
        self.records.append(record)
        return observation


def _contract(project: Path, adapter_path: Path, request: dict[str, Any]) -> dict[str, Any]:
    recorder = Recorder(int(request.get("compact_over", CONTRACT_COMPACT)))
    # Adapters bind capture_call at import, so the wrapper must be in place before loading.
    observations.capture_call = recorder
    try:
        adapter = load_adapter(adapter_path)
        budget = float(request.get("budget_seconds", 10.0))
        started = time.perf_counter()
        results: list[dict[str, Any]] = []
        for case in request["cases"]:
            if time.perf_counter() - started > budget:
                results.append({"case": case["name"], "status": "skipped", "reason": "contract time budget"})
                continue
            recorder.records.clear()
            try:
                observed = adapter.observe(project, case["params"])
                program = None if recorder.records else _program_record(adapter, project, case["params"], observed)
            except Exception as exc:  # the adapter could not build or encode this input
                results.append({"case": case["name"], "status": "unusable",
                                "reason": f"{type(exc).__name__}: {str(exc)[:300]}"})
                continue
            if program is not None:  # a whole program (runtime/program.py): stdin in, stdout out
                results.append({"case": case["name"], "status": "ok", "record": program})
                continue
            if len(recorder.records) != 1:
                results.append({"case": case["name"], "status": "unusable",
                                "reason": f"observe made {len(recorder.records)} capture_call calls; expected 1"})
                continue
            record = recorder.records[0]
            # A resource limit describes the machine, not the program's contract.
            limit = observations.resource_limit(record)
            if limit:
                results.append({"case": case["name"], "status": "unusable",
                                "reason": f"the original hits {limit} (a machine limit, not a contract fact)"})
                continue
            results.append({"case": case["name"], "status": "ok", "record": record})
        return {"results": results}
    finally:
        observations.capture_call = recorder.real


def program_features(observation: dict[str, Any]) -> dict[str, Any]:
    """What a program observation shows about its output streams (also used on the host for the
    oracle's program counterexamples). Text features are None when stdout is not plain text."""
    stdout = observation.get("stdout")
    text = stdout if isinstance(stdout, str) else None
    stderr = observation.get("stderr")
    features: dict[str, Any] = {
        "program": True, "exit_code": observation.get("exit_code"), "exception": observation.get("exception"),
        "stdout_sha256": observation.get("stdout_sha256"),
        "stderr_chars": len(stderr) if isinstance(stderr, str) else None,
        "stdout_chars": None, "ends_newline": None, "ends_blank_line": None, "trailing_space_lines": None,
        "stdout_lines": None, "stdout_preview": None,
    }
    if text is not None:
        lines = text.split("\n")
        features.update({
            "stdout_chars": len(text), "ends_newline": text.endswith("\n"), "ends_blank_line": text.endswith("\n\n"),
            "trailing_space_lines": sum(1 for line in lines if line.rstrip("\r").endswith((" ", "\t"))),
            "stdout_lines": text.count("\n") + (1 if text and not text.endswith("\n") else 0),
            "stdout_preview": text[:400],
        })
    return features


def _program_record(adapter: Any, project: Path, params: dict[str, Any], observation: Any) -> dict[str, Any] | None:
    """The contract record of one program run, or None when ``observation`` is not a program's.

    Runs the program a second time (a fresh process) to see whether it is deterministic."""
    from llmopt.runtime.program import is_program_observation

    if not is_program_observation(observation):
        return None
    record = program_features(observation)
    stdin = adapter.stdin_text(params) if callable(getattr(adapter, "stdin_text", None)) else None
    if isinstance(stdin, str):
        first = stdin.split(maxsplit=1)[:1]
        record.update({
            "stdin": stdin[:400], "stdin_chars": len(stdin),
            "stdin_lines": stdin.count("\n") + (1 if stdin and not stdin.endswith("\n") else 0),
            "stdin_first_int": int(first[0]) if first and first[0].lstrip("-").isdigit() else None,
        })
    again = adapter.observe(project, params)
    record["repeat_same"] = all(observation.get(key) == again.get(key)
                                for key in ("exit_code", "exception", "stdout_sha256", "stderr"))
    record["observation"] = {key: observations.compact(value, CONTRACT_COMPACT) if key in ("stdout", "stderr") else value
                             for key, value in observation.items()}
    record["stderr_text"] = record["observation"]["stderr"]
    return record


def _growth(project: Path, adapter_path: Path, request: dict[str, Any]) -> dict[str, Any]:
    adapter = load_adapter(adapter_path)
    budget = float(request.get("budget_seconds", 2.0))
    stop_after = float(request.get("stop_after_seconds", 0.25))
    started = time.perf_counter()
    points = []
    for case in request["cases"]:
        if time.perf_counter() - started > budget:
            break
        operation = adapter.prepare(project, case["params"])
        begin = time.perf_counter()
        operation()
        seconds = time.perf_counter() - begin
        calls = 1
        # Below a millisecond one call is mostly timer and call overhead: average a few.
        while seconds * calls < 0.005 and calls < 1000 and seconds < 0.001:
            begin = time.perf_counter()
            for _ in range(calls):
                operation()
            seconds = (time.perf_counter() - begin) / calls
            calls *= 4
        points.append({"case": case["name"], "params": case["params"], "seconds": seconds})
        if seconds > stop_after:
            break
    return {"points": points}


def _line_profile(project: Path, adapter_path: Path, request: dict[str, Any]) -> dict[str, Any]:
    adapter = load_adapter(adapter_path)
    files = {str((project / name).resolve()): name for name in request["files"]}
    max_events = int(request.get("max_events", 3_000_000))
    operation = adapter.prepare(project, request["case"]["params"])
    counts: dict[tuple[str, int], int] = {}
    state = {"events": 0, "truncated": False}
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is not None:
        tool = monitoring.PROFILER_ID
        monitoring.use_tool_id(tool, "llmopt-line-profile")
        disable = monitoring.DISABLE

        def on_line(code: Any, line: int) -> Any:
            name = files.get(code.co_filename)
            if name is None:
                return disable
            key = (name, line)
            counts[key] = counts.get(key, 0) + 1
            state["events"] += 1
            if state["events"] >= max_events:
                state["truncated"] = True
                monitoring.set_events(tool, 0)
            return None

        monitoring.register_callback(tool, monitoring.events.LINE, on_line)
        monitoring.set_events(tool, monitoring.events.LINE)
        try:
            operation()
        finally:
            monitoring.set_events(tool, 0)
            monitoring.register_callback(tool, monitoring.events.LINE, None)
            monitoring.free_tool_id(tool)
    else:  # pragma: no cover - Python < 3.12
        def tracer(frame: Any, event: str, arg: Any) -> Any:
            name = files.get(frame.f_code.co_filename)
            if name is None:
                return None
            if event == "line":
                key = (name, frame.f_lineno)
                counts[key] = counts.get(key, 0) + 1
                state["events"] += 1
                if state["events"] >= max_events:
                    state["truncated"] = True
                    sys.settrace(None)
                    return None
            return tracer

        sys.settrace(tracer)
        try:
            operation()
        finally:
            sys.settrace(None)
    ranked = sorted(counts.items(), key=lambda entry: -entry[1])
    lines = [{"file": name, "line": line, "hits": hits} for (name, line), hits in ranked]
    return {"lines": lines[:40], "events": state["events"], "truncated": state["truncated"]}


ACTIONS = {"contract": _contract, "growth": _growth, "line_profile": _line_profile}


def run_action(project: Path, adapter_path: Path, request: dict[str, Any]) -> dict[str, Any]:
    return ACTIONS[request["action"]](project, adapter_path, request)
