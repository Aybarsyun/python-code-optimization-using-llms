"""Choose the ContextBuilder from run configuration.

``search.context_builder`` is the name of a built-in builder, or ``"module:Attribute"`` for a
custom one. A custom builder is imported and runs inside the llmopt process on the host, not in
the execution sandbox, so only point it at code you trust. It is called as
``factory(max_chars=<search.max_context_chars>, **search.context_options)`` and must return an
object with ``build(task, original, profile) -> dict``.
"""
from __future__ import annotations

import importlib
from typing import Any

from llmopt.context import ContextBuilder
from llmopt.errors import ConfigurationError
from llmopt.models import SearchConfig

BUILTIN_BUILDERS = {
    "source": "llmopt.context:SourceContext",
    "hotspot": "llmopt.hotspot_context:HotspotContext",
    "call_graph": "llmopt.call_graph:CallGraphContext",
}


def _load(target: str, name: str) -> Any:
    module_name, _, attribute = target.partition(":")
    try:
        found: Any = importlib.import_module(module_name)
        for part in attribute.split("."):
            found = getattr(found, part)
    except (ImportError, AttributeError) as exc:
        raise ConfigurationError(f"Cannot load context builder {name!r} ({target}): {exc}") from exc
    return found


def create_context_builder(search: SearchConfig) -> ContextBuilder:
    if "max_chars" in search.context_options:
        raise ConfigurationError("Set search.max_context_chars instead of context_options.max_chars.")
    name = search.context_builder
    target = BUILTIN_BUILDERS.get(name, name)
    if ":" not in target:
        raise ConfigurationError(
            f"Unknown context builder {name!r}; use one of {sorted(BUILTIN_BUILDERS)} "
            "or 'module:Attribute'."
        )
    factory = _load(target, name)
    try:
        builder: ContextBuilder = factory(
            max_chars=search.max_context_chars, **search.context_options
        )
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Cannot create context builder {name!r}: {exc}") from exc
    if not callable(getattr(builder, "build", None)):
        raise ConfigurationError(f"Context builder {name!r} has no build(task, original, profile).")
    return builder
