from __future__ import annotations

import copy
import itertools
from typing import Any

import pytest

from llmopt.optimization_examples import LIBRARY_VERSION, _EXAMPLES, retrieve_examples


def _context(source: str, *, editable: bool = True, path: str = "module.py") -> dict[str, Any]:
    return {"files": [{"source": source, "path": path, "editable": editable}]}


def _card(card_id: str):
    return next(card for card in _EXAMPLES if card.id == card_id)


def _functions(card_id: str):
    card = _card(card_id)
    before: dict[str, Any] = {}
    after: dict[str, Any] = {}
    # Only trusted, bundled snippets are executed here, never retrieved user code.
    exec(card.before, before)
    exec(card.after, after)
    return before["optimize"], after["optimize"]


def _inputs():
    alphabet = (0, 1, "0", "")
    for size in range(5):
        for values in itertools.product(alphabet, repeat=size):
            yield list(values)
    yield [-10**100, 10**100, -10**100, "\N{SNOWMAN}", "\N{SNOWMAN}"]
    yield list(range(100)) * 3


@pytest.mark.parametrize("card_id", ["ordered_dedup_set", "single_pass_counts"])
def test_examples_preserve_declared_domain_order_values_and_inputs(card_id):
    before, after = _functions(card_id)
    for values in _inputs():
        original = copy.deepcopy(values)
        assert after(values) == before(values)
        assert values == original


def test_membership_example_preserves_order_duplicates_and_inputs():
    before, after = _functions("reuse_membership_set")
    allowed_cases = [[], [0], [0, "0", ""], [1, 1, "0"], list(range(100))]
    for values in _inputs():
        for allowed in allowed_cases:
            original = copy.deepcopy((values, allowed))
            assert after(values, allowed) == before(values, allowed)
            assert (values, allowed) == original


@pytest.mark.parametrize("card_id", [card.id for card in _EXAMPLES])
def test_unhashable_values_demonstrate_why_hashable_domain_is_required(card_id):
    before, after = _functions(card_id)
    arguments = ([[1], [2], [1]],)
    if card_id == "reuse_membership_set":
        arguments += ([[1]],)
    assert before(*arguments)
    with pytest.raises(TypeError):
        after(*arguments)


@pytest.mark.parametrize("card_id", [card.id for card in _EXAMPLES])
def test_custom_hash_side_effect_is_outside_supported_domain(card_id):
    class HashRaises(str):
        def __hash__(self):
            raise RuntimeError("Hashing changes observable behavior")

    before, after = _functions(card_id)
    values = [HashRaises("a"), HashRaises("b"), HashRaises("a")]
    arguments = (values, values) if card_id == "reuse_membership_set" else (values,)
    assert before(*arguments)
    with pytest.raises(RuntimeError, match="observable behavior"):
        after(*arguments)


def test_iterator_membership_is_not_a_safe_replacement():
    before, after = _functions("reuse_membership_set")
    assert before([2, 1], iter([1, 2])) == [2]
    assert after([2, 1], iter([1, 2])) == [2, 1]


def test_nan_grouping_is_outside_supported_counting_domain():
    before, after = _functions("single_pass_counts")
    value = float("nan")
    assert before([value])[0][1] == 0
    assert after([value])[0][1] == 1


@pytest.mark.parametrize("card_id", [card.id for card in _EXAMPLES])
def test_each_example_is_retrieved_from_its_before_structure(card_id):
    cards = retrieve_examples(_context(_card(card_id).before))
    assert card_id in {card["id"] for card in cards}
    for card in cards:
        assert card["version"] == 1
        assert card["library_version"] == LIBRARY_VERSION
        assert card["before"] and card["after"]
        assert card["preconditions"] and card["pitfalls"]
        assert card["likely_help"] and card["likely_hurt"]
        assert "not a proof" in card["verification_scope"]
        assert "No measured speedup" in card["verification_scope"]
        assert card["match_scope"].startswith("Syntax match only")


def test_identifier_names_do_not_control_retrieval():
    source = _card("ordered_dedup_set").before
    source = source.replace("values", "haystack").replace("value", "needle")
    source = source.replace("result", "collected").replace("optimize", "arbitrary")
    assert retrieve_examples(_context(source))[0]["id"] == "ordered_dedup_set"


def test_comments_docstrings_description_and_profile_cannot_trigger_examples():
    source = '# for value in values: if value not in result: result.append(value)\n'
    source += 'def optimize(values):\n    """set dedup membership sum counting"""\n    return values\n'
    context = _context(source)
    context.update({"description": _card("single_pass_counts").before,
                    "profile": {"function": "ordered_dedup_set", "hotspots": ["list membership"]}})
    assert retrieve_examples(context) == []


def test_only_explicitly_editable_files_trigger_matches():
    source = _card("ordered_dedup_set").before
    assert retrieve_examples(_context(source, editable=False)) == []
    for editable in (None, "true", 1):
        context = _context(source)
        context["files"][0]["editable"] = editable
        assert retrieve_examples(context) == []


@pytest.mark.parametrize("files", [None, {}, "module.py", 1, [None, {}, "invalid"]])
def test_malformed_file_containers_are_ignored(files):
    assert retrieve_examples({"files": files}) == []


@pytest.mark.parametrize("source", [None, 1, "def invalid(:", "\x00", "(" * 10000, "#" * 200001],
                         ids=["none", "number", "syntax", "null", "deep", "large"])
def test_malformed_or_excessive_source_is_ignored(source):
    assert retrieve_examples(_context(source)) == []


def test_invalid_file_does_not_hide_valid_matches():
    context = _context(_card("ordered_dedup_set").before)
    context["files"].insert(0, {"source": "bad syntax!", "path": "bad.py", "editable": True})
    assert retrieve_examples(context)[0]["id"] == "ordered_dedup_set"


def test_retrieval_is_bounded_stable_and_does_not_mutate_context():
    context = {"files": [
        _context(card.before, path=f"{index}.py")["files"][0]
        for index, card in enumerate(_EXAMPLES)
    ]}
    original = copy.deepcopy(context)
    cards = retrieve_examples(context, limit=100)
    assert len(cards) == 2
    assert [card["id"] for card in cards] == ["single_pass_counts", "ordered_dedup_set"]
    assert context == original
    assert retrieve_examples({"files": list(reversed(context["files"]))}) == cards
    assert len(retrieve_examples(context, limit=1)) == 1
    for limit in (0, -1, "two", None):
        assert retrieve_examples(context, limit=limit) == []
    cards[0]["matched_locations"].clear()
    assert retrieve_examples(context)[0]["matched_locations"]


def test_match_locations_are_deduplicated_sorted_and_bounded():
    source = _card("ordered_dedup_set").before
    files = [_context(source, path=f"{index}.py")["files"][0] for index in range(8)]
    result = retrieve_examples({"files": list(reversed(files)) + files})
    assert result[0]["matched_locations"] == [
        {"path": f"{index}.py", "line": 3} for index in range(3)
    ]


def test_mutating_lookup_is_not_recommended_as_stable_membership():
    source = """
def optimize(values, allowed):
    result = []
    for value in values:
        if value in allowed:
            result.append(value)
        allowed.append(value)
    return result
"""
    assert retrieve_examples(_context(source)) == []


def test_nested_scope_initializers_do_not_establish_outer_list_type():
    source = """
def optimize(values, result):
    def helper():
        result = []
    for value in values:
        if value not in result:
            result.append(value)
    return result
"""
    assert retrieve_examples(_context(source)) == []


@pytest.mark.parametrize("nested", [
    "def unused():\n            return value in allowed",
    "async def unused():\n            return value in allowed",
    "unused = lambda: value in allowed",
], ids=["function", "async-function", "lambda"])
def test_nested_membership_does_not_borrow_outer_loop_binding(nested):
    source = f"def optimize(values, allowed):\n    for value in values:\n        {nested}\n    return values\n"
    assert retrieve_examples(_context(source)) == []


def test_nested_count_does_not_borrow_outer_group_loop():
    source = """
def optimize(values):
    keys = []
    for value in values:
        if value not in keys:
            keys.append(value)
    for key in keys:
        def unused():
            return sum(1 for value in values if value == key)
    return keys
"""
    assert {card["id"] for card in retrieve_examples(_context(source))} == {"ordered_dedup_set"}


def test_nested_mutation_does_not_suppress_outer_membership_match():
    source = """
def optimize(values, allowed):
    result = []
    for value in values:
        if value in allowed:
            result.append(value)
        def unused():
            allowed.append(value)
    return result
"""
    assert retrieve_examples(_context(source))[0]["id"] == "reuse_membership_set"


def test_user_source_is_parsed_without_execution():
    source = 'raise RuntimeError("must never execute")\n' + _card("ordered_dedup_set").before
    assert retrieve_examples(_context(source))[0]["id"] == "ordered_dedup_set"
