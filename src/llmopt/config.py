from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from llmopt.errors import ConfigurationError
from llmopt.models import RunConfig, TaskSpec
from llmopt.paths import contained_path, relative_path

T = TypeVar("T", bound=BaseModel)


def read_toml(path: Path, model: type[T]) -> T:
    try:
        with path.open("rb") as handle:
            return model.model_validate(tomllib.load(handle))
    except (OSError, tomllib.TOMLDecodeError, ValidationError) as exc:
        raise ConfigurationError(f"Invalid {path}: {exc}") from exc


@dataclass(frozen=True)
class LoadedTask:
    spec: TaskSpec
    manifest: Path
    project: Path
    adapter: Path


def load_task(path: Path) -> LoadedTask:
    manifest = path.resolve(strict=True)
    spec = read_toml(manifest, TaskSpec)
    project = (manifest.parent / spec.project.root).resolve()
    adapter = (manifest.parent / spec.workload.adapter).resolve()
    if not project.is_dir():
        raise ConfigurationError(f"Project directory does not exist: {project}")
    if not adapter.is_file() or adapter.suffix != ".py":
        raise ConfigurationError(f"Workload adapter must be a Python file: {adapter}")
    if project == adapter.parent or project in adapter.parents:
        raise ConfigurationError("Keep the workload adapter outside the editable project.")
    try:
        json.dumps(spec.model_dump(), allow_nan=False)
        for value in spec.project.include + spec.project.editable + spec.project.context:
            relative_path(value)
            contained_path(project, value, must_exist=True)
        for value in spec.project.editable + spec.project.context:
            if not contained_path(project, value, must_exist=True).is_file():
                raise ValueError(f"Editable and context paths must be files: {value}")
        for value in spec.project.protected:
            relative_path(value)
        for value in spec.project.import_roots:
            if value != ".":
                relative_path(value)
                if not contained_path(project, value, must_exist=True).is_dir():
                    raise ValueError(f"Import root is not a directory: {value}")
        if len(set(spec.project.editable)) != len(spec.project.editable):
            raise ValueError("Duplicate editable paths.")
        for value in spec.project.editable:
            path_value = relative_path(value)
            if path_value.suffix != ".py":
                raise ValueError("Only existing Python source files are editable in V0.")
            if any(
                path_value == relative_path(protected)
                or relative_path(protected) in path_value.parents
                for protected in spec.project.protected
            ):
                raise ValueError(f"Editable file is protected: {value}")
            if path_value.name.startswith("test_") or path_value.name == "conftest.py":
                raise ValueError(f"Tests cannot be editable: {value}")
    except (ValueError, TypeError, OSError) as exc:
        raise ConfigurationError(str(exc)) from exc
    return LoadedTask(spec, manifest, project, adapter)


def load_config(path: Path | None, overrides: dict[str, Any] | None = None) -> RunConfig:
    config = read_toml(path, RunConfig) if path else RunConfig()
    data = config.model_dump()
    for group, values in (overrides or {}).items():
        if group not in data or not isinstance(values, dict):
            raise ConfigurationError(f"Invalid configuration override group: {group}")
        data[group].update(values)
    try:
        result = RunConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc
    if result.provider.replay and path:
        replay = str((path.resolve().parent / result.provider.replay).resolve())
        result = result.model_copy(
            update={"provider": result.provider.model_copy(update={"replay": replay})}
        )
    return result


def v2_settings(config: RunConfig) -> dict[str, Any]:
    """The run configuration's v2 engines in one record, for experiment.json
    and tools/score_methods.py: everything off reads as v1."""
    search, behavior, benchmark, certificate = config.search, config.behavior, config.benchmark, config.certificate
    return {
        "guidance": search.guidance,
        "behavior_generated_inputs": behavior.generated_inputs,
        "behavior_directed": behavior.directed,
        "certificate": certificate.mode,
        "bind_timed_outputs": benchmark.bind_timed_outputs,
        "sequential": benchmark.sequential,
        "hash_seeds": list(certificate.hash_seeds),
        "max_context_chars": search.max_context_chars,
        "max_output_tokens": config.provider.max_output_tokens,
    }


def v2_label(settings: dict[str, Any] | None) -> str:
    """A short label of v2_settings: "v1" when every v2 engine is off."""
    if not settings:
        return "?"
    parts = []
    if settings.get("guidance", "off") != "off":
        parts.append(f"guidance={settings['guidance']}")
    if settings.get("behavior_generated_inputs") or settings.get("behavior_directed"):
        parts.append(f"oracle={settings.get('behavior_generated_inputs', 0)}"
                     f"{'+directed' if settings.get('behavior_directed') else ''}")
    if settings.get("certificate", "off") != "off":
        parts.append(f"certificate={settings['certificate']}")
    if settings.get("bind_timed_outputs"):
        parts.append("binding")
    if settings.get("sequential"):
        parts.append("sequential")
    return ", ".join(parts) or "v1"


# The model server's window and the request budget (README.md): vLLM runs with
# --max-model-len 16384, and a request is refused when prompt + max_tokens exceed it. Every method
# checks its request against search.max_context_chars (canonical JSON characters, which count more
# characters than the message text the tokenizer sees). Code and JSON tokenize at no fewer than
# CHARS_PER_TOKEN characters per token (an assumed safe bound for these prompts, not a measurement
# of every tokenizer), plus CHAT_TEMPLATE_TOKENS for the chat template.
SERVER_MAX_MODEL_LEN = 16384
CHARS_PER_TOKEN = 3.2
CHAT_TEMPLATE_TOKENS = 256


def request_token_bound(config: RunConfig) -> int:
    """An upper bound on the tokens one request can occupy in the server's window."""
    import math

    return (math.ceil(config.search.max_context_chars / CHARS_PER_TOKEN) + config.provider.max_output_tokens
            + CHAT_TEMPLATE_TOKENS)
