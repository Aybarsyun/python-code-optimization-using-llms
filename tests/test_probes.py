from __future__ import annotations

import copy

import pytest

from llmopt.models import ProbeResult, WorkloadCase
from llmopt.probes import choose_probe


def case(name: str, size: int | float, **params) -> WorkloadCase:
    return WorkloadCase(name=name, params={"size": size, **params})


def outcome(workload: WorkloadCase, status: str = "passed") -> ProbeResult:
    return ProbeResult.model_validate({"case": workload, "status": status, "reason": status})


def pick(search, pool, *, dimensions=None, current=None, history=None, strategy="adaptive", seed=42):
    return choose_probe(
        search, pool, dimensions or ["size"], current or [], history or [],
        strategy=strategy, seed=seed,
    )


def test_farthest_selection_spreads_coverage_with_stable_ties():
    search = [case("search", 0)]
    pool = [case("near", 2), case("middle", 5), case("far", 10)]
    first = pick(search, pool)
    assert first.case.name == "far"
    second = pick(search, pool, current=[outcome(first.case)])
    assert second.case.name == "middle"
    third = pick(search, pool, current=[outcome(first.case), outcome(second.case)])
    assert third.case.name == "near"


def test_replay_does_not_depend_on_pool_or_history_order():
    search = [case("search", 5)]
    pool = [case("z-low", 0), case("a-high", 10)]
    history = [outcome(pool[0], "regression"), outcome(pool[1], "regression")]
    first = pick(search, pool, history=history)
    replay = pick(search, list(reversed(pool)), history=list(reversed(history)))
    assert first == replay
    # Ties are broken by a seeded order, not by name: the same seed always gives the same choice.
    assert first == pick(search, pool, history=history)


def test_ties_cover_untested_kinds_before_repeating_one():
    search = [case("search", 5, kind="declared")]
    kinds = ["distinct", "duplicates", "edge", "sorted"]
    pool = [case(f"{kind}-{size}", size, kind=kind) for kind in kinds for size in (0, 10)]
    current: list[ProbeResult] = []
    for _ in range(len(kinds)):
        choice = pick(search, pool, dimensions=["size", "kind"], current=current)
        current.append(outcome(choice.case))
    assert sorted(result.case.params["kind"] for result in current) == kinds


def test_adaptive_revisits_most_severe_prior_failure_then_others():
    search = [case("search", 0)]
    pool = [case("uncertain", 1), case("slow", 2), case("broken", 3), case("new", 10)]
    history = [
        outcome(pool[0], "inconclusive"), outcome(pool[1], "regression"),
        outcome(pool[2], "failed_checks"), outcome(pool[2]),
    ]
    first = pick(search, pool, history=history)
    assert first.case.name == "broken"
    current = [outcome(first.case)]
    second = pick(search, pool, current=current, history=history)
    assert second.case.name == "slow"
    current.append(outcome(second.case))
    third = pick(search, pool, current=current, history=history)
    assert third.case.name == "uncertain"
    current.append(outcome(third.case))
    assert pick(search, pool, current=current, history=history).case.name == "new"


@pytest.mark.parametrize("status", ["regression", "inconclusive"])
def test_adaptive_follows_nearest_untested_neighbor_of_current_adverse_point(status):
    search = [case("search", 0)]
    pool = [case("far", 100), case("boundary", 40), case("neighbor", 41)]
    selected = pick(search, pool, current=[outcome(pool[1], status)])
    assert selected.case.name == "neighbor"
    assert "nearest" in selected.reason


def test_adaptive_nearest_uses_all_current_adverse_points():
    search = [case("search", 0)]
    pool = [case("first", 10), case("second", 90), case("near-first", 12), case("near-second", 91)]
    selected = pick(search, pool, current=[outcome(pool[0], "regression"), outcome(pool[1], "regression")])
    assert selected.case.name == "near-second"


def test_prior_adverse_probe_precedes_neighbor_expansion():
    search = [case("search", 0)]
    pool = [case("current", 40), case("neighbor", 41), case("historical", 100)]
    selected = pick(
        search, pool, current=[outcome(pool[0], "regression")],
        history=[outcome(pool[2], "inconclusive")],
    )
    assert selected.case.name == "historical"


def test_farthest_control_ignores_historical_and_current_outcome_status():
    search = [case("search", 0)]
    pool = [case("current", 40), case("near", 41), case("far", 100)]
    selected = pick(
        search, pool, current=[outcome(pool[0], "regression")],
        history=[outcome(pool[1], "failed_checks")], strategy="farthest",
    )
    assert selected.case.name == "far"


def test_history_outside_current_pool_cannot_influence_selection():
    search = [case("search", 0)]
    pool = [case("near", 1), case("far", 10)]
    history = [
        outcome(case("unrelated", 3), "failed_checks"),
        outcome(case("near", 2), "failed_checks"),
        outcome(pool[0].model_copy(update={"weight": 2.0}), "failed_checks"),
    ]
    assert pick(search, pool, history=history).case.name == "far"


def test_matching_ignores_parameter_dictionary_order():
    search = [case("search", 0, flag=True)]
    pool = [case("near", 1, flag=True), case("far", 10, flag=True)]
    reordered = WorkloadCase(name="near", params={"flag": True, "size": 1})
    selected = pick(search, pool, history=[outcome(reordered, "regression")])
    assert selected.case.name == "near"
    selected = pick(search, pool, current=[outcome(reordered)])
    assert selected.case.name == "far"


def test_numeric_dimensions_are_normalized_independently():
    search = [case("search", 0, count=0)]
    pool = [case("size-only", 1_000_000, count=0), case("both", 600_000, count=6)]
    selected = pick(search, pool, dimensions=["size", "count"])
    assert selected.case.name == "both"


def test_constant_dimension_and_numeric_int_float_mix():
    search = [case("search", 0, constant=3)]
    pool = [case("near", 1.0, constant=3.0), case("far", 2, constant=3)]
    assert pick(search, pool, dimensions=["size", "constant"]).case.name == "far"


def test_extreme_finite_values_do_not_overflow_normalization():
    search = [case("search", -1e308)]
    pool = [case("near", 0), case("far", 1e308)]
    assert pick(search, pool).case.name == "far"


def test_categorical_boolean_and_null_dimensions():
    search = [WorkloadCase(name="search", params={"category": "same", "flag": False, "empty": None})]
    pool = [
        WorkloadCase(name="one-change", params={"category": "same", "flag": True, "empty": None}),
        WorkloadCase(name="two-changes", params={"category": "different", "flag": True, "empty": None}),
    ]
    selected = pick(search, pool, dimensions=["category", "flag", "empty"])
    assert selected.case.name == "two-changes"


def test_undeclared_parameters_do_not_influence_distance():
    search = [case("search", 0, payload={"huge": [1, 2, 3]})]
    pool = [case("near", 1, payload="different"), case("far", 10, payload=None)]
    assert pick(search, pool).case.name == "far"


@pytest.mark.parametrize("strategy", ["adaptive", "farthest", "random"])
def test_exhausted_pool_returns_none_without_repeating(strategy):
    search = [case("search", 0)]
    pool = [case("probe", 1)]
    assert pick(search, pool, current=[outcome(pool[0])], strategy=strategy) is None
    assert pick(search, [], strategy=strategy) is None


def test_seeded_random_is_replayable_non_repeating_and_order_independent():
    search = [case("search", 0)]
    pool = [case(f"p{value}", value) for value in range(1, 10)]

    def sequence(seed, pool_order):
        current = []
        while choice := pick(search, pool_order, current=current, strategy="random", seed=seed):
            current.append(outcome(choice.case))
        return [item.case.name for item in current]

    first = sequence(42, pool)
    assert first == sequence(42, list(reversed(pool)))
    assert first != sequence(43, pool)
    assert set(first) == {item.name for item in pool}


def test_random_control_ignores_adverse_outcomes_and_history():
    search = [case("search", 0)]
    pool = [case(f"p{value}", value) for value in range(1, 8)]
    normal = pick(search, pool, current=[outcome(pool[0])], strategy="random")
    adverse = pick(
        search, pool, current=[outcome(pool[0], "regression")],
        history=[outcome(pool[2], "failed_checks")], strategy="random",
    )
    assert normal == adverse


def test_selection_does_not_mutate_inputs():
    search = [case("search", 0)]
    pool = [case("probe", 10)]
    history = [outcome(pool[0], "regression")]
    original = copy.deepcopy((search, pool, history))
    pick(search, pool, history=history)
    assert (search, pool, history) == original


@pytest.mark.parametrize("params", [{}, {"size": []}, {"size": {}}, {"size": "ten"}, {"size": True}])
def test_invalid_dimension_values_are_rejected(params):
    search = [case("search", 0)]
    pool = [WorkloadCase(name="probe", params=params)]
    with pytest.raises(ValueError):
        pick(search, pool)


def test_nonfinite_values_are_rejected_even_if_model_validation_was_bypassed():
    search = [case("search", 0)]
    pool = [case("probe", 1).model_copy(update={"params": {"size": float("inf")}})]
    with pytest.raises(ValueError):
        pick(search, pool)


@pytest.mark.parametrize("dimensions", [[], ["size", "size"], [f"d{index}" for index in range(9)]])
def test_invalid_dimension_declarations_are_rejected(dimensions):
    with pytest.raises(ValueError, match="dimensions"):
        choose_probe([case("search", 0)], [case("probe", 1)], dimensions, [], [], strategy="adaptive", seed=0)


def test_out_of_pool_current_case_is_rejected():
    with pytest.raises(ValueError, match="pool exactly"):
        pick([case("search", 0)], [case("probe", 1)], current=[outcome(case("probe", 2))])


@pytest.mark.parametrize("pool", [[case("search", 1)], [case("probe", 0)]])
def test_duplicate_search_and_pool_identity_is_rejected(pool):
    with pytest.raises(ValueError, match="unique"):
        pick([case("search", 0)], pool)


def test_existing_repeated_search_parameters_remain_supported():
    search = [case("search-a", 0), case("search-b", 0)]
    assert pick(search, [case("probe", 1)]).case.name == "probe"


def test_pool_limit_and_search_requirement_are_enforced():
    with pytest.raises(ValueError, match="64"):
        pick([case("search", 0)], [case(f"p{index}", index) for index in range(1, 66)])
    with pytest.raises(ValueError, match="search cases"):
        pick([], [case("probe", 1)])


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        pick([case("search", 0)], [case("probe", 1)], strategy="unbounded")
