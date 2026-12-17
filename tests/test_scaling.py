from __future__ import annotations

import pytest

from llmopt.models import BenchmarkConfig, CaseMeasurement, Constraints, Interval, TimingPair
from llmopt.scaling import ScalePoint, check_scaling, log_log_slope
from llmopt.statistics import summarize


def point(name: str, size: float, low: float, estimate: float, high: float) -> ScalePoint:
    return ScalePoint(name=name, size=size, speedup=Interval(estimate=estimate, low=low, high=high))


def test_motivating_case_is_rejected() -> None:
    verdict = check_scaling([
        point("small", 100, 45.0, 50.0, 55.0),
        point("large", 100_000, 0.33, 0.40, 0.48),
    ])
    assert verdict.assessed and verdict.status == "regression"
    assert verdict.holds is False
    assert any("slower than the original" in reason for reason in verdict.reasons)
    assert any("Speedup decreases" in warning for warning in verdict.warnings)
    assert verdict.log_log_slope is not None and verdict.log_log_slope < 0


def test_middle_regression_is_not_hidden_by_recovery() -> None:
    verdict = check_scaling([
        point("small", 100, 1.8, 2.0, 2.2),
        point("middle", 1000, 0.4, 0.5, 0.6),
        point("large", 10000, 1.8, 2.0, 2.2),
    ])
    assert verdict.status == "regression" and verdict.holds is False
    assert verdict.cases[1].slowdown == "regression"
    assert any("middle:" in reason for reason in verdict.reasons)


def test_genuine_speedup_holds() -> None:
    verdict = check_scaling([
        point("small", 100, 1.8, 2.0, 2.2),
        point("medium", 1_000, 1.9, 2.1, 2.3),
        point("large", 10_000, 2.0, 2.2, 2.4),
    ])
    assert verdict.assessed and verdict.status == "holds" and verdict.holds is True
    assert verdict.reasons == verdict.warnings == []
    assert verdict.sizes == [100, 1_000, 10_000]


def test_shrinking_useful_gain_is_only_a_warning() -> None:
    verdict = check_scaling([
        point("small", 100, 9.0, 10.0, 11.0),
        point("large", 10000, 1.8, 2.0, 2.2),
    ], min_speedup=1.05)
    assert verdict.holds is True and verdict.reasons == []
    assert len(verdict.warnings) == 1 and "Speedup decreases" in verdict.warnings[0]


def test_overlapping_intervals_are_not_a_trend() -> None:
    verdict = check_scaling([
        point("small", 100, 1.10, 1.30, 1.50),
        point("large", 10_000, 1.05, 1.20, 1.40),
    ])
    assert verdict.holds is True and verdict.warnings == []
    assert verdict.log_log_slope is not None and verdict.log_log_slope < 0


def test_threshold_overlap_is_uncertain_not_a_proven_miss() -> None:
    verdict = check_scaling([
        point("small", 100, 1.20, 1.30, 1.40),
        point("large", 10000, 1.01, 1.08, 1.15),
    ], min_speedup=1.05)
    assert verdict.holds is True
    assert [case.minimum_speedup for case in verdict.cases] == ["met", "inconclusive"]
    assert any("cannot determine" in warning for warning in verdict.warnings)


def test_minimum_misses_are_reported_even_when_every_size_misses() -> None:
    verdict = check_scaling([
        point("small", 100, 1.00, 1.02, 1.04),
        point("large", 10000, 1.00, 1.02, 1.04),
    ], min_speedup=1.05)
    # Scaling holds within the slowdown allowance; this is not overall eligibility.
    assert verdict.holds is True
    assert all(case.minimum_speedup == "below" for case in verdict.cases)
    assert len(verdict.warnings) == 2


def test_slowdown_overlap_is_inconclusive() -> None:
    verdict = check_scaling([
        point("small", 100, 2.0, 2.0, 2.0),
        point("large", 10000, 0.90, 0.97, 1.10),
    ])
    assert verdict.assessed and verdict.status == "inconclusive"
    assert verdict.holds is None and verdict.cases[-1].slowdown == "inconclusive"


def test_regression_takes_precedence_over_another_uncertain_size() -> None:
    verdict = check_scaling([
        point("small", 100, 0.9, 1.0, 1.1),
        point("large", 10000, 0.4, 0.5, 0.6),
    ])
    assert verdict.status == "regression" and verdict.holds is False


def test_configured_slowdown_allowance_is_used() -> None:
    points = [point("small", 100, 2.0, 2.0, 2.0), point("large", 10000, 0.98, 0.98, 0.99)]
    assert check_scaling(points).holds is True
    assert check_scaling(points, max_case_slowdown=1.0).status == "regression"


@pytest.mark.parametrize(("low", "high", "status"), [
    (1.0, 1.0, "holds"), (0.9, 1.0, "inconclusive"), (0.9, 0.99, "regression"),
])
def test_slowdown_boundary(low, high, status) -> None:
    verdict = check_scaling([
        point("small", 100, 2.0, 2.0, 2.0), point("large", 10000, low, 1.0, high),
    ], max_case_slowdown=1.0)
    assert verdict.status == status


def test_sizes_are_sorted_without_mutating_input() -> None:
    points = [point("large", 10000, 0.3, 0.4, 0.5), point("small", 100, 9.0, 10.0, 11.0)]
    verdict = check_scaling(points)
    assert verdict.sizes == [100, 10000]
    assert points[0].name == "large"
    assert verdict.holds is False


@pytest.mark.parametrize("points", [[], [point("only", 100, 1.8, 2.0, 2.2)]])
def test_insufficient_sizes_are_not_a_pass(points) -> None:
    verdict = check_scaling(points)
    assert not verdict.assessed and verdict.status == "not_assessed"
    assert verdict.holds is None and verdict.log_log_slope is None


def test_single_size_keeps_its_individual_diagnostic() -> None:
    verdict = check_scaling([point("only", 100, 0.4, 0.5, 0.6)])
    assert verdict.status == "not_assessed" and verdict.cases[0].slowdown == "regression"


def test_duplicate_sizes_are_rejected() -> None:
    with pytest.raises(ValueError, match="distinct sizes"):
        check_scaling([point("a", 100, 1.8, 2.0, 2.2), point("b", 100, 1.8, 2.0, 2.2)])


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), -float("inf"), True, "1"])
def test_invalid_min_speedup_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="min_speedup must be finite and positive"):
        check_scaling([], min_speedup=value)


@pytest.mark.parametrize("value", [0, 0.9, float("nan"), float("inf"), -float("inf"), True, "1"])
def test_invalid_slowdown_allowance_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="max_case_slowdown must be finite and at least 1"):
        check_scaling([], max_case_slowdown=value)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_size_is_rejected(value) -> None:
    with pytest.raises(ValueError):
        point("bad", value, 1.8, 2.0, 2.2)


@pytest.mark.parametrize(("low", "estimate", "high"), [
    (0, 1, 2), (-1, 1, 2), (1, 0, 2), (1, -1, 2), (1, 1, 0), (2, 1, 1),
    (float("nan"), 1, 2), (1, float("inf"), 2), (1, 1, float("inf")),
])
def test_invalid_speedups_are_rejected(low, estimate, high) -> None:
    with pytest.raises(ValueError):
        point("bad", 100, low, estimate, high)


def test_estimate_need_not_lie_inside_bootstrap_interval() -> None:
    assert point("valid", 100, 1.1, 1.0, 1.2).speedup.estimate == 1.0


def test_slope_is_descriptive_and_handles_no_variation() -> None:
    assert log_log_slope([]) is None
    assert log_log_slope([point("only", 100, 2.0, 2.0, 2.0)]) is None
    assert log_log_slope([point("a", 100, 2.0, 2.0, 2.0), point("b", 100, 4.0, 4.0, 4.0)]) is None
    assert log_log_slope([point("a", 10, 2.0, 2.0, 2.0), point("b", 100, 2.0, 2.0, 2.0)]) == 0
    assert log_log_slope([point("a", 10, 2.0, 2.0, 2.0), point("b", 100, 20.0, 20.0, 20.0)]) == pytest.approx(1)


def test_scaling_consumes_existing_case_confidence_bounds() -> None:
    constraints = Constraints()
    sizes = {"small": 100, "middle": 1000, "large": 10000}
    measurements = [CaseMeasurement(
        name=name, weight=1.0,
        pairs=[TimingPair(original=1.0, candidate=seconds, order="AB") for _ in range(5)],
        original_memory=[10000] * 3, candidate_memory=[10000] * 3,
    ) for name, seconds in [("small", 0.02), ("middle", 2.0), ("large", 0.5)]]
    evaluation = summarize(
        measurements, BenchmarkConfig(bootstrap_samples=200), constraints, seed=1, phase="search",
    )
    before = evaluation.model_dump_json()
    verdict = check_scaling(
        [ScalePoint(name=case.name, size=sizes[case.name], speedup=case.speedup) for case in evaluation.cases],
        min_speedup=constraints.min_speedup, max_case_slowdown=constraints.max_case_slowdown,
    )
    assert verdict.status == "regression" and verdict.cases[1].slowdown == "regression"
    assert evaluation.model_dump_json() == before
