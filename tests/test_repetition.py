import json

import pytest
from pydantic import ValidationError

from llmopt.models import FileEdit, Proposal
from llmopt.paths import file_hash
from llmopt.repetition import implementation_key, invalid_response_key, response_error_reason


def edit(original, path, content):
    return FileEdit(path=path, original_sha256=file_hash(original / path), content=content)


def test_extra_unchanged_file_and_comments_cannot_disguise_same_implementation(tmp_path):
    (tmp_path / "a.py").write_text("def f(x): return x\n")
    (tmp_path / "b.py").write_text("VALUE = 1\n")
    first = Proposal(rationale="one", edits=[edit(tmp_path, "a.py", "def f(x): return x + 1\n")])
    retry = Proposal(rationale="two", edits=[
        edit(tmp_path, "b.py", "# added note\nVALUE = 1\n"),
        edit(tmp_path, "a.py", "# comment\ndef f(x):\n    return x + 1\n"),
    ])
    assert implementation_key(first, tmp_path) == implementation_key(retry, tmp_path)


@pytest.mark.parametrize("body", [
    'def f(x=1):\n    "new documentation"\n    return "one"\n',
    'def f(x=2):\n    "documentation"\n    return "one"\n',
    'def f(x=1):\n    "documentation"\n    return "two"\n',
    'def f(x=1):\n    "documentation"\n    unused = []\n    return "one"\n',
])
def test_observable_values_and_added_statements_remain_distinct(tmp_path, body):
    (tmp_path / "a.py").write_text("def f(x): return x\n")
    first = Proposal(rationale="one", edits=[edit(
        tmp_path, "a.py", 'def f(x=1):\n    "documentation"\n    return "one"\n',
    )])
    other = Proposal(rationale="two", edits=[edit(tmp_path, "a.py", body)])
    assert implementation_key(first, tmp_path) != implementation_key(other, tmp_path)


def test_schema_progress_is_distinct_but_new_rationale_is_not(good_proposal):
    value = {**good_proposal.model_dump(), "previous_outcome": "failed", "edited_paths": ["dedup.py"]}

    def key(value):
        text = json.dumps(value)
        with pytest.raises(ValidationError) as caught:
            Proposal.model_validate_json(text)
        return invalid_response_key(text, caught.value)

    first = key(value)
    assert first == key({**value, "rationale": "A different explanation"})
    assert first != key({name: item for name, item in value.items() if name != "edited_paths"})


def test_schema_feedback_names_field_without_echoing_rejected_file(good_proposal):
    value = good_proposal.model_dump()
    value["edited_files"] = "private file contents " * 1000
    with pytest.raises(ValidationError) as caught:
        Proposal.model_validate(value)
    reason = response_error_reason(caught.value)
    assert "edited_files" in reason
    assert "extra_forbidden" in reason
    assert "private file contents" not in reason
    assert "rationale and edits" in reason
    assert len(reason) < 1000
