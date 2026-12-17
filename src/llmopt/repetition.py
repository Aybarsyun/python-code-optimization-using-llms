from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from llmopt.models import Proposal
from llmopt.paths import contained_path
from llmopt.storage import canonical_json


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def invalid_response_key(text: str, error: ValidationError) -> str:
    """Identify invalid retries without blocking a subsequently valid proposal."""
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            value = {key: item for key, item in value.items() if key != "rationale"}
            edits = value.get("edits")
            if isinstance(edits, list) and all(
                isinstance(edit, dict) and isinstance(edit.get("path"), str)
                and isinstance(edit.get("content"), str) for edit in edits
            ):
                # Error locations retain schema progress; extra-field values and
                # a rewritten explanation do not make the same rejected code new.
                value = {
                    "edits": sorted(edits, key=canonical_json),
                    "errors": sorted(
                        (canonical_json(item["loc"]), item["type"])
                        for item in error.errors(include_input=False, include_url=False)
                    ),
                }
        return _digest(["json", value])
    except (ValueError, RecursionError):
        return _digest(["text", text.strip()])


def response_error_reason(error: ValidationError) -> str:
    """Keep actionable schema locations without echoing whole rejected files."""
    errors = error.errors(include_input=False, include_url=False)
    lines = ["Response does not match response_schema:"]
    for item in errors[:8]:
        location = ".".join(str(part) for part in item["loc"]) or "$"
        lines.append(f"{location[:160]}: {item['msg'][:200]} ({item['type']})")
    if len(errors) > 8:
        lines.append(f"{len(errors) - 8} additional schema errors omitted.")
    lines.append("Return only rationale and edits at the top level; put explanations inside rationale.")
    return "\n".join(lines)


def rejected_proposal_key(proposal: Proposal) -> str:
    # Original hashes remain significant: correcting a stale hash is progress.
    return _digest(sorted((edit.model_dump() for edit in proposal.edits), key=canonical_json))


def implementation_key(proposal: Proposal, original: Path) -> str | None:
    """Fingerprint syntax changes after normal edit validation has succeeded.

    Preserve docstrings, values, names and statement order. This only avoids
    retrying the same syntax; it does not establish behavioral equivalence.
    """
    changes = []
    for edit in sorted(proposal.edits, key=lambda item: item.path):
        source = contained_path(original, edit.path, must_exist=True)
        before_text = source.read_text(encoding="utf-8")
        try:
            before = ast.dump(ast.parse(before_text, type_comments=True))
            after = ast.dump(ast.parse(edit.content, type_comments=True))
        except SyntaxError:
            # Type-comment parsing can reject otherwise executable Python. In
            # that case retain exact text rather than guessing equivalence.
            before, after = before_text, edit.content
        if before != after:
            changes.append((edit.path, after))
    # Adding an unchanged/comment-only file cannot disguise a repeated change.
    return _digest(changes) if changes else None
