from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llmopt.errors import ConfigurationError, ProviderError
from llmopt.models import ModelReply
from llmopt.storage import canonical_json


class ReplayProvider:
    """Replays explicitly supplied proposals; it does not claim to be a language model."""

    def __init__(self, path: Path) -> None:
        try:
            self.replies = json.loads(path.read_text(encoding="utf-8"))
            # json.loads accepts NaN/Infinity by default; these cannot be stored
            # or sent as valid proposals. Fail while loading, before starting a run.
            canonical_json(self.replies)
        except (OSError, ValueError) as exc:
            raise ConfigurationError(f"Invalid replay file: {path}") from exc
        if not isinstance(self.replies, list) or not self.replies:
            raise ConfigurationError("A replay file must be a non-empty JSON list of proposals.")
        self.position = 0

    def generate(
        self, context: dict[str, Any], feedback: list[dict[str, Any]], *, timeout: float,
    ) -> ModelReply:
        return self.complete([], timeout=timeout)

    def complete(
        self, request_messages: list[dict[str, str]], *, timeout: float, structured: bool = True,
    ) -> ModelReply:
        """The next recorded reply, whatever the messages; a string entry is returned as is."""
        if self.position >= len(self.replies):
            raise ProviderError("Replay exhausted.")
        value = self.replies[self.position]
        self.position += 1
        text = value if isinstance(value, str) else canonical_json(value)
        return ModelReply(text=text, model="replay/manual-fixtures", input_tokens=0, output_tokens=0)

    def close(self) -> None:
        pass
