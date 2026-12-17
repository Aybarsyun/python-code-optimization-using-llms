from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import math
import re
from collections.abc import Callable
from typing import Any


class UnsupportedObservation(TypeError):
    pass


def encode(value: Any, _active: set[int] | None = None) -> Any:
    """Preserve common Python value types without pickle or object repr fallbacks."""
    active = set() if _active is None else _active
    if value is None:
        return ["none"]
    if type(value) is bool:
        return ["bool", value]
    if type(value) is int:
        try:
            return ["int", str(value)]
        except ValueError:
            # Beyond sys.get_int_max_str_digits() (4,300 by default), decimal conversion is
            # refused; hex has no such limit and keeps equality exact.
            return ["int-hex", hex(value)]
    if type(value) is str:
        return ["str", value]
    if type(value) is float:
        return ["float", "nan" if math.isnan(value) else value.hex()]
    if type(value) is bytes:
        return ["bytes", base64.b64encode(value).decode("ascii")]
    if id(value) in active:
        raise UnsupportedObservation("Cyclic values require a task-specific observer.")
    active.add(id(value))
    try:
        if type(value) in {list, tuple}:
            return [type(value).__name__, [encode(item, active) for item in value]]
        if type(value) is dict:
            return ["dict", [[encode(key, active), encode(item, active)] for key, item in value.items()]]
        if type(value) in {set, frozenset}:
            items = [encode(item, active) for item in value]
            return [type(value).__name__, sorted(items, key=lambda item: json.dumps(item))]
        raise UnsupportedObservation(
            f"{type(value).__module__}.{type(value).__qualname__} needs a task-specific observer."
        )
    finally:
        active.remove(id(value))


def compact(value: Any, limit: int | None) -> Any:
    """Replace an encoded value larger than ``limit`` bytes of JSON by its digest.

    Equality stays exact (SHA-256 of the canonical JSON), so behavior checks still detect
    any difference; only the counterexample detail shrinks to a size and a short preview.
    Large generated inputs would otherwise exceed the worker's output limit.
    """
    if limit is None:
        return value
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    if len(text.encode("utf-8")) <= limit:
        return value
    return ["digest", {
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "bytes": len(text.encode("utf-8")), "head": text[:200],
    }]


def preview(value: Any, max_items: int = 40, _depth: int = 0) -> Any:
    """``encode`` for display only: containers keep their first ``max_items`` items, followed by
    ``["more", n]``; strings and bytes are cut at 2,000 characters. Never used for equality."""
    try:
        if type(value) in {list, tuple, set, frozenset, dict} and _depth < 6:
            items = list(value.items()) if type(value) is dict else list(value)
            if type(value) in {set, frozenset}:
                items = sorted(items, key=lambda item: json.dumps(encode(item)))
            shown: list[Any] = []
            for item in items[:max_items]:
                if type(value) is dict:
                    shown.append([preview(item[0], max_items, _depth + 1), preview(item[1], max_items, _depth + 1)])
                else:
                    shown.append(preview(item, max_items, _depth + 1))
            if len(items) > max_items:
                shown.append(["more", len(items) - max_items])
            return [type(value).__name__, shown]
        if type(value) is str and len(value) > 2000:
            return ["str", value[:2000] + f"... ({len(value) - 2000} more characters)"]
        return compact(encode(value), INPUT_LIMIT)
    except (UnsupportedObservation, ValueError, RecursionError):
        return ["unsupported", f"{type(value).__module__}.{type(value).__qualname__}"]


MUTABLE_CONTAINERS = (list, dict, set, bytearray)

# ---------------------------------------------------------------------------------------------
# Limits and the normal form: the one definition (llmopt.behavior_io re-exports both).

# Exhausted process resources that surface as ordinary exceptions: no thread could be started
# (RuntimeError), and OSError with EAGAIN (11), ENOMEM (12), ENFILE (23) or EMFILE (24).
RESOURCE_TEXT = re.compile(
    r"can't (?:start|create) new thread|\[Errno (?:11|12|23|24)\]|Too many open files"
    r"|Cannot allocate memory|Resource temporarily unavailable",
)


def exception_limit(kind: str, message: str) -> str | None:
    """The resource limit an exception records (its qualified type name and message), or None:
    Python's recursion limit, a MemoryError (any ``*MemoryError`` type), or an exhausted process
    resource (threads, file descriptors, memory, EAGAIN). Limits of the process, not behavior."""
    if "RecursionError" in kind:
        return "Python's recursion limit"
    if "MemoryError" in kind:
        return "a memory limit (MemoryError)"
    found = RESOURCE_TEXT.search(message)
    return f"a resource limit ({found.group(0)})" if found else None


def resource_limit(observation: Any) -> str | None:
    """What resource limit an observation records, or None (:func:`exception_limit`).

    Function observations carry ``{"exception": {"type": ..., "message": ...}}``; program
    observations an ``exception`` record or text. Nested observations (a list of calls) are walked.
    """
    stack, seen = [observation], 0
    while stack and seen < 10_000:
        item = stack.pop()
        seen += 1
        if isinstance(item, dict):
            exception = item.get("exception")
            if isinstance(exception, dict):
                found = exception_limit(str(exception.get("type", "")), str(exception.get("message", "")))
            elif isinstance(exception, str):
                found = exception_limit(exception, exception)
            else:
                found = None
            if found:
                return found
            stack.extend(value for value in item.values() if isinstance(value, (dict, list)))
        elif isinstance(item, list):
            stack.extend(value for value in item if isinstance(value, (dict, list)))
    return None


def normal_form(observation: Any, identity: str = "message") -> Any:
    """What behavior comparisons see. ``"message"``: the observation itself. ``"type"`` (v2):
    every exception record keeps its type only, so interpreter-generated message text (which
    names local variables and changes between Python versions) is not behavior."""
    if identity == "message":
        return observation
    if isinstance(observation, list):
        return [normal_form(item, identity) for item in observation]
    if not isinstance(observation, dict):
        return observation
    out: dict[str, Any] = {}
    for key, value in observation.items():
        if key == "exception" and isinstance(value, dict) and "type" in value:
            out[key] = {"type": value["type"]}
        else:
            out[key] = normal_form(value, identity)
    return out


def digest(observation: Any, identity: str = "message") -> str:
    """SHA-256 of the canonical JSON of the observation's normal form (the oracle's comparison key)."""
    text = json.dumps(normal_form(observation, identity), sort_keys=True, separators=(",", ":"),
                      allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Set by the worker's observe_batch action when it needs each call's input for a readable
# counterexample; capture_call then appends one record per call to LAST_INPUTS.
RECORD_INPUTS = False
LAST_INPUTS: list[dict[str, Any]] = []
INPUT_LIMIT = 20_000

# Set by the worker's argument_digests action (src/llmopt/heldout.py): capture_call and
# capture_program then raise ArgumentsCaptured with the exact digest of the call's input
# BEFORE running any project code, so an input's identity costs only building it.
ARGUMENTS_ONLY = False


class ArgumentsCaptured(BaseException):
    """The input of the first observed call (arguments-only mode). A BaseException, so an
    adapter's ``except Exception`` cannot swallow it."""

    def __init__(self, digest: str) -> None:
        super().__init__(digest)
        self.digest = digest


def argument_digest(kind: str, *parts: Any) -> str:
    """SHA-256 of an input's exact canonical encoding (``encode``); values ``encode`` cannot
    represent fall back to their ``repr`` (still exact for the deterministic generators used)."""
    try:
        payload: Any = [kind, *(encode(part) for part in parts)]
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    except (UnsupportedObservation, ValueError, RecursionError):
        text = json.dumps([kind, "repr", [repr(part) for part in parts]], ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def capture_call(
    function: Callable[..., Any],
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    *,
    compact_over: int | None = None,
) -> dict[str, Any]:
    keywords = {} if kwargs is None else kwargs
    if ARGUMENTS_ONLY:
        raise ArgumentsCaptured(argument_digest("call", list(args), keywords))
    if RECORD_INPUTS:
        # Side channel for readable counterexamples (oracle confirmation runs only): the call's
        # arguments BEFORE the call. Never part of the observation, so digests are unchanged.
        LAST_INPUTS.append({
            "function": getattr(function, "__name__", "f"),
            "args": preview(args), "kwargs": preview(keywords),
        })
    stdout, stderr = io.StringIO(), io.StringIO()
    result: Any = None
    error: dict[str, str] | None = None
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            result = function(*args, **keywords)
        except MemoryError:
            # A resource limit, not behavior: the worker fails, so the oracle reports the
            # candidate as failed_execution (incomplete), never as a behavior difference.
            raise
        except Exception as exc:
            error = {"type": f"{type(exc).__module__}.{type(exc).__qualname__}", "message": str(exc)}
    observation = {
        "result": compact(encode(result), compact_over), "exception": error,
        "args_after": compact(encode(args), compact_over),
        "kwargs_after": compact(encode(keywords), compact_over),
        "stdout": stdout.getvalue(), "stderr": stderr.getvalue(),
    }
    if isinstance(result, MUTABLE_CONTAINERS):
        # Whether a mutable result is one of the arguments itself (an in-place sort that returns
        # its input) is behavior a caller can see: appending to the result changes the argument.
        observation["result_is_argument"] = [index for index, value in enumerate(args) if value is result] + [
            name for name, value in keywords.items() if value is result
        ]
    return observation
