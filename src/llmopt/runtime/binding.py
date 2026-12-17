"""Digests that bind a timed call's result to the behavior observation ("timed = checked").

The worker digests the result kept by a bound timing batch (or the memory worker's one
call) exactly the way ``capture_call`` encodes ``result``: ``encode`` and, for large values,
the SHA-256 that ``compact`` stores. The evaluator digests the reference observation with
:func:`reference_digest`; equal digests mean the timed call returned what was checked.

Adapter protocol (all optional):

* ``BINDING = False``: the adapter's timed operation does not return the observed value;
  the worker reports binding as disabled and the case is never bound.
* ``binding_value(value) -> dict[str, Any]``: maps the timed operation's return value to
  already-encoded observation fields, e.g. ``{"exit_code": ..., "stdout": ...}`` for a
  program adapter. The reference digest then covers the same fields of the observation.
  Without it, the one field is ``{"result": encode(value)}``.
"""
from __future__ import annotations

import hashlib
import json
from types import ModuleType
from typing import Any

from llmopt.runtime.observations import UnsupportedObservation, encode

DEFAULT_FIELDS = ("result",)


def _text(value: Any) -> str:
    # Exactly the serialization compact() hashes.
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def field_digest(encoded: Any) -> str:
    """SHA-256 of one encoded field, seeing through ``compact``'s digest form."""
    if (
        isinstance(encoded, list) and len(encoded) == 2 and encoded[0] == "digest"
        and isinstance(encoded[1], dict) and isinstance(encoded[1].get("sha256"), str)
    ):
        return str(encoded[1]["sha256"])
    return hashlib.sha256(_text(encoded).encode("utf-8")).hexdigest()


def combine(fields: dict[str, str]) -> str:
    return hashlib.sha256(_text(sorted(fields.items())).encode("utf-8")).hexdigest()


def reference_digest(observation: Any, fields: list[str] | tuple[str, ...]) -> str | None:
    """The digest of an observation's ``fields``; None when it lacks any of them."""
    if not fields or not isinstance(observation, dict) or any(name not in observation for name in fields):
        return None
    try:
        return combine({name: field_digest(observation[name]) for name in fields})
    except (TypeError, ValueError):
        return None


def bound_digest(adapter: ModuleType | Any, value: Any) -> dict[str, Any]:
    """The worker's binding record for one kept result."""
    if getattr(adapter, "BINDING", True) is False:
        return {"status": "disabled"}
    hook = getattr(adapter, "binding_value", None)
    try:
        encoded = hook(value) if callable(hook) else {name: encode(value) for name in DEFAULT_FIELDS}
        if not isinstance(encoded, dict) or not encoded or not all(isinstance(key, str) for key in encoded):
            return {"status": "unsupported", "reason": "binding_value must return a non-empty dict of fields."}
        digests = {name: field_digest(item) for name, item in encoded.items()}
    except (UnsupportedObservation, TypeError, ValueError, RecursionError) as exc:
        return {"status": "unsupported", "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}
    return {"status": "bound", "fields": sorted(digests), "digest": combine(digests)}
