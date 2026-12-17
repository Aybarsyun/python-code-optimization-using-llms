"""Readable counterexamples: the typed observation encoding as Python literals.

``runtime.observations.encode`` keeps types exact (``["float", "0x1.4p+2"]``), which is right for
comparing but hard for a model to read. This module turns encoded values back into Python
literal text (``5.0``, ``(1, 2)``, ``{'a': [1]}``) with bounded length, and describes how one
observation differs from another in a few plain sentences, for example::

    called with pairs_sum_to_zero([0, 3])
    the original returns False; the candidate returns True

Only search-phase feedback shows these to the model; validation and referee evidence keep
them in files.
"""
from __future__ import annotations

import base64
import json
from typing import Any

MAX_ITEMS = 24
MAX_CHARS = 600


def _float(text: str) -> str:
    if text == "nan":
        return "float('nan')"
    value = float.fromhex(text)
    if value in (float("inf"), float("-inf")):
        return "float('inf')" if value > 0 else "-float('inf')"
    return repr(value)


def _int(tag: str, text: str) -> str:
    if tag == "int":
        return text
    value = int(text, 16)
    try:
        return str(value)
    except ValueError:
        return f"<int with about {len(text) * 1.2:.0f} digits: {text[:40]}...>"


def literal(encoded: Any, limit: int = MAX_CHARS, *, max_items: int = MAX_ITEMS) -> str:
    """Python literal text for one encoded value, at most ``limit`` characters, containers shown
    up to ``max_items`` items. A digested value (``compact``) becomes a short placeholder."""
    text = _literal(encoded, max_items)
    if len(text) > limit:
        text = text[: limit - 5] + " ...>"
    return text


def decode(encoded: Any) -> Any:
    """The Python value of an encoded value. ``ValueError`` for what has no exact value here: a
    digest (``compact``), an unsupported object or a truncated preview (``["more", n]``)."""
    if not isinstance(encoded, list) or not encoded or not isinstance(encoded[0], str):
        raise ValueError("not an encoded value")
    tag = encoded[0]
    value = encoded[1] if len(encoded) > 1 else None
    if tag == "none":
        return None
    if tag == "bool":
        return bool(value)
    if tag == "int":
        return int(str(value))
    if tag == "int-hex":
        return int(str(value), 16)
    if tag == "str":
        return str(value)
    if tag == "float":
        return float("nan") if value == "nan" else float.fromhex(str(value))
    if tag == "bytes":
        return base64.b64decode(str(value))
    if tag in {"list", "tuple", "set", "frozenset"} and isinstance(value, list):
        items = [decode(item) for item in value]
        return {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}[tag](items)
    if tag == "dict" and isinstance(value, list):
        return {decode(pair[0]): decode(pair[1]) for pair in value}
    raise ValueError(f"cannot decode {tag!r}")


def _literal(encoded: Any, max_items: int) -> str:
    if not isinstance(encoded, list) or not encoded or not isinstance(encoded[0], str):
        return f"<unrecognized {json.dumps(encoded)[:80]}>"
    tag = encoded[0]
    value = encoded[1] if len(encoded) > 1 else None
    if tag == "none":
        return "None"
    if tag == "more":
        return f"... ({value} more)"
    if tag == "unsupported":
        return f"<{value} object>"
    if tag == "bool":
        return "True" if value else "False"
    if tag in {"int", "int-hex"}:
        return _int(tag, str(value))
    if tag == "float":
        return _float(str(value))
    if tag == "str":
        return repr(value)
    if tag == "bytes":
        return repr(base64.b64decode(str(value)))
    if tag == "digest":
        info = value if isinstance(value, dict) else {}
        return (f"<value of {info.get('bytes', '?')} bytes of encoded JSON, "
                f"sha256 {str(info.get('sha256', ''))[:12]}>")
    if tag in {"list", "tuple", "set", "frozenset"}:
        items = value if isinstance(value, list) else []
        hidden = 0
        if items and isinstance(items[-1], list) and items[-1][:1] == ["more"]:
            hidden, items = int(items[-1][1]), items[:-1]
        shown = [_literal(item, max_items) for item in items[:max_items]]
        hidden += max(0, len(items) - max_items)
        if hidden:
            shown.append(f"... ({hidden} more)")
        body = ", ".join(shown)
        if tag == "list":
            return f"[{body}]"
        if tag == "tuple":
            return f"({body},)" if len(items) == 1 else f"({body})"
        if not items:
            return "set()" if tag == "set" else "frozenset()"
        return "{" + body + "}" if tag == "set" else "frozenset({" + body + "})"
    if tag == "dict":
        pairs = value if isinstance(value, list) else []
        shown = [
            _literal(pair, max_items) if isinstance(pair, list) and pair and pair[0] == "more"
            else f"{_literal(pair[0], max_items)}: {_literal(pair[1], max_items)}"
            for pair in pairs[:max_items]
        ]
        if len(pairs) > max_items:
            shown.append(f"... ({len(pairs) - max_items} more)")
        return "{" + ", ".join(shown) + "}"
    return f"<{tag} value>"


def call_text(call: dict[str, Any] | None) -> str | None:
    """``name(arg, ...)`` from a recorded input (``capture_call``'s side channel)."""
    if not isinstance(call, dict):
        return None
    name = str(call.get("function") or "f")
    args = call.get("args")
    parts: list[str] = []
    if isinstance(args, list) and args and args[0] == "tuple" and isinstance(args[1], list):
        parts = [literal(item, limit=MAX_CHARS // 2) for item in args[1]]
    elif args is not None:
        parts = ["*" + literal(args)]
    kwargs = call.get("kwargs")
    if isinstance(kwargs, list) and kwargs and kwargs[0] == "dict" and isinstance(kwargs[1], list):
        for key, item in kwargs[1]:
            parts.append(f"{literal(key).strip(chr(39))}={literal(item, limit=MAX_CHARS // 2)}")
    return f"{name}({', '.join(parts)})"


def _outcome(observation: dict[str, Any]) -> str:
    error = observation.get("exception")
    if isinstance(error, dict):
        kind = str(error.get("type", "Exception")).removeprefix("builtins.")
        return f"raises {kind}({str(error.get('message', ''))[:200]!r})"
    return f"returns {literal(observation.get('result'))}"


def _items(encoded: Any) -> list[Any] | None:
    if isinstance(encoded, list) and len(encoded) == 2 and encoded[0] in {"tuple", "list"}:
        return encoded[1] if isinstance(encoded[1], list) else None
    return None


PROGRAM_KEYS = {"exception", "exit_code", "stderr", "stdout"}


def _exceptions_differ(expected: dict[str, Any], actual: dict[str, Any], identity: str) -> bool:
    """Whether the two exception records differ as behavior (``behavior_io.normal_form``): by
    type only under exception identity "type", else exactly."""
    left, right = expected.get("exception"), actual.get("exception")
    if identity == "type" and isinstance(left, dict) and isinstance(right, dict):
        return bool(left.get("type") != right.get("type"))
    return bool(left != right)


def _is_program(observation: Any) -> bool:
    return isinstance(observation, dict) and PROGRAM_KEYS <= set(observation) and "result" not in observation


def _first_difference(left: str, right: str, width: int = 160) -> tuple[str, str, int]:
    """Both texts around their first differing character (and that 1-based line number)."""
    index = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))
    start = max(0, index - width // 2)
    line = left.count("\n", 0, index) + 1

    def window(text: str) -> str:
        return ("..." if start else "") + text[start:start + width] + ("..." if len(text) > start + width else "")

    return window(left), window(right), line


def _program_lines(expected: dict[str, Any], actual: dict[str, Any], identity: str = "message") -> list[str]:
    """Program (file-level) observations: stdout, exit code, exception, stderr."""
    lines: list[str] = []
    try:  # The programs engine labels whitespace-only stdout differences (still a difference).
        from llmopt.runtime.program import difference_label  # type: ignore[import-not-found, unused-ignore]

        label = difference_label(expected, actual)
    except Exception:  # noqa: BLE001 - an optional label; never fails a description
        label = None
    if label:
        lines.append(str(label))
    if _exceptions_differ(expected, actual, identity):
        lines.append(f"the original raises {str(expected.get('exception'))[:200]!r}; "
                     f"the candidate raises {str(actual.get('exception'))[:200]!r}")
    if expected.get("exit_code") != actual.get("exit_code"):
        lines.append(f"the original exits with code {expected.get('exit_code')!r}; "
                     f"the candidate exits with code {actual.get('exit_code')!r}")
    left, right = str(expected.get("stdout") or ""), str(actual.get("stdout") or "")
    if left != right or expected.get("stdout_sha256") != actual.get("stdout_sha256"):
        if left != right:
            shown_left, shown_right, line = _first_difference(left, right)
            lines.append(f"stdout first differs on line {line}: the original prints {shown_left!r}; "
                         f"the candidate prints {shown_right!r}")
        else:
            lines.append("stdout differs (beyond the captured text; digests differ)")
    if expected.get("stderr") != actual.get("stderr"):
        lines.append(f"the original writes to stderr {str(expected.get('stderr'))[:200]!r}; "
                     f"the candidate writes {str(actual.get('stderr'))[:200]!r}")
    if not lines or lines == [label]:
        lines.append("the observations differ in a detail not shown here")
    return lines


def describe(
    expected: Any, actual: Any, *, call: dict[str, Any] | None = None, case: str | None = None,
    exception_identity: str = "message",
) -> str:
    """A few sentences on how the candidate's observation differs from the original's.

    Works on ``capture_call`` observations and program observations (``runtime/program.py``);
    any other observation shape falls back to the two values as JSON. Under exception identity
    "type" an exception whose type matches is not reported as a difference (messages are shown,
    never compared).
    """
    lines: list[str] = []
    called = call_text(call)
    if called:
        lines.append(f"called with {called}")
    elif case:
        lines.append(f"on input {case}")
    if _is_program(expected) and _is_program(actual):
        lines += _program_lines(expected, actual, exception_identity)
        return "\n".join(lines)
    if not (isinstance(expected, dict) and isinstance(actual, dict) and "result" in expected):
        lines.append(f"the original observes {json.dumps(expected)[:400]}; the candidate observes "
                     f"{json.dumps(actual)[:400]}")
        return "\n".join(lines)
    if _exceptions_differ(expected, actual, exception_identity) or expected.get("result") != actual.get("result"):
        original, candidate = _outcome(expected), _outcome(actual)
        if original == candidate:
            # Same text after shortening: show the encodings' first difference instead.
            original += " (exact value differs)"
        lines.append(f"the original {original}; the candidate {candidate}")
    before = _items(call.get("args")) if isinstance(call, dict) else None
    after_expected, after_actual = _items(expected.get("args_after")), _items(actual.get("args_after"))
    if after_expected is not None and after_actual is not None:
        for index, (left, right) in enumerate(zip(after_expected, after_actual), start=1):
            if left == right:
                continue
            given = before[index - 1] if before is not None and index - 1 < len(before) else None
            if given is not None and left != given and right == given:
                lines.append(f"the original mutates argument {index} to {literal(left)}; "
                             "the candidate leaves it unchanged")
            elif given is not None and left == given:
                lines.append(f"the original leaves argument {index} unchanged; the candidate mutates it "
                             f"to {literal(right)}")
            else:
                lines.append(f"after the call, argument {index} is {literal(left)} for the original and "
                             f"{literal(right)} for the candidate")
    if expected.get("kwargs_after") != actual.get("kwargs_after"):
        lines.append(f"after the call, keyword arguments are {literal(expected.get('kwargs_after'))} for "
                     f"the original and {literal(actual.get('kwargs_after'))} for the candidate")
    aliased_expected, aliased_actual = expected.get("result_is_argument"), actual.get("result_is_argument")
    if aliased_expected != aliased_actual:
        def alias(value: Any) -> str:
            if not value:
                return "returns a new object"
            names = ", ".join(f"argument {item + 1}" if isinstance(item, int) else str(item) for item in value)
            return f"returns {names} itself (the same object)"
        lines.append(f"the original {alias(aliased_expected)}; the candidate {alias(aliased_actual)}")
    for stream in ("stdout", "stderr"):
        if expected.get(stream) != actual.get(stream):
            verb = "prints" if stream == "stdout" else "writes to stderr"
            lines.append(f"the original {verb} {str(expected.get(stream))[:200]!r}; "
                         f"the candidate {verb} {str(actual.get(stream))[:200]!r}")
    if len(lines) == (1 if called or case else 0):
        lines.append("the observations differ in a detail not shown here")
    return "\n".join(lines)
