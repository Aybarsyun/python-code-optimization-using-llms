"""Selecting a size family from measured cases, before any verdict is formed."""
from __future__ import annotations

import pytest

from llmopt.models import CaseSummary, Interval, WorkloadCase
from llmopt.scaling import scale_points


def case(name: str, **params: object) -> WorkloadCase:
    return WorkloadCase(name=name, params=params)


def summary(name: str, low: float, estimate: float, high: float) -> CaseSummary:
    return CaseSummary(
        name=name, speedup=Interval(estimate=estimate, low=low, high=high),
        original_seconds=1.0, candidate_seconds=1.0, memory_ratio=1.0,
        original_peak_rss_bytes=1, candidate_peak_rss_bytes=1,
        original_relative_mad=0.0, candidate_relative_mad=0.0, pairs=5,
    )


def test_same_shape_family_is_selected() -> None:
    cases = [
        case("small", size=100, distinct=8, seed=1),
        case("large", size=900, distinct=8, seed=1),
    ]
    summaries = [summary("small", 1.8, 2.0, 2.2), summary("large", 1.9, 2.1, 2.3)]
    points, excluded = scale_points(cases, summaries, "size")
    assert [point.name for point in points] == ["small", "large"]
    assert [point.size for point in points] == [100, 900]
    assert excluded == []


def test_different_shape_is_excluded() -> None:
    """A case that also changes another parameter is a different workload, not a bigger one."""
    cases = [
        case("small", size=100, distinct=8, seed=1),
        case("large", size=900, distinct=8, seed=1),
        case("duplicate-heavy", size=500, distinct=2, seed=1),
    ]
    summaries = [
        summary("small", 1.8, 2.0, 2.2), summary("large", 1.9, 2.1, 2.3),
        summary("duplicate-heavy", 0.2, 0.3, 0.4),
    ]
    points, excluded = scale_points(cases, summaries, "size")
    assert [point.name for point in points] == ["small", "large"]
    assert excluded == ["duplicate-heavy"]


def test_largest_family_wins() -> None:
    cases = [
        case("a1", size=100, distinct=8), case("a2", size=200, distinct=8),
        case("a3", size=300, distinct=8), case("b1", size=100, distinct=2),
        case("b2", size=200, distinct=2),
    ]
    summaries = [summary(name, 1.8, 2.0, 2.2) for name in ("a1", "a2", "a3", "b1", "b2")]
    points, excluded = scale_points(cases, summaries, "size")
    assert [point.name for point in points] == ["a1", "a2", "a3"]
    assert excluded == ["b1", "b2"]


def test_unmeasured_cases_are_excluded() -> None:
    cases = [
        case("small", size=100, distinct=8),
        case("large", size=900, distinct=8),
        case("never-measured", size=500, distinct=8),
    ]
    summaries = [summary("small", 1.8, 2.0, 2.2), summary("large", 1.9, 2.1, 2.3)]
    points, excluded = scale_points(cases, summaries, "size")
    assert [point.name for point in points] == ["small", "large"]
    assert excluded == ["never-measured"]


def test_repeated_size_in_one_family_is_dropped() -> None:
    """Two cases at one size add no scaling information."""
    cases = [
        case("small", size=100, distinct=8), case("small-again", size=100, distinct=8),
        case("large", size=900, distinct=8),
    ]
    summaries = [summary(name, 1.8, 2.0, 2.2) for name in ("small", "small-again", "large")]
    points, excluded = scale_points(cases, summaries, "size")
    assert [point.size for point in points] == [100, 900]
    assert "small-again" in excluded


def test_missing_or_non_numeric_dimension_is_excluded() -> None:
    cases = [
        case("small", size=100, distinct=8), case("large", size=900, distinct=8),
        case("no-size", distinct=8), case("text-size", size="big", distinct=8),
        case("flag-size", size=True, distinct=8),
    ]
    summaries = [
        summary(name, 1.8, 2.0, 2.2)
        for name in ("small", "large", "no-size", "text-size", "flag-size")
    ]
    points, excluded = scale_points(cases, summaries, "size")
    assert [point.name for point in points] == ["small", "large"]
    assert excluded == ["flag-size", "no-size", "text-size"]


def test_selection_is_stable_regardless_of_input_order() -> None:
    cases = [
        case("a1", size=100, distinct=8), case("a2", size=200, distinct=8),
        case("b1", size=300, distinct=2), case("b2", size=400, distinct=2),
    ]
    summaries = [summary(name, 1.8, 2.0, 2.2) for name in ("a1", "a2", "b1", "b2")]
    first, _ = scale_points(cases, summaries, "size")
    second, _ = scale_points(list(reversed(cases)), summaries, "size")
    assert [point.name for point in first] == [point.name for point in second]


def test_no_measurements_yields_no_points() -> None:
    points, excluded = scale_points([case("only", size=100)], [], "size")
    assert points == []
    assert excluded == ["only"]


def test_empty_dimension_is_rejected() -> None:
    with pytest.raises(ValueError, match="scale dimension is required"):
        scale_points([case("only", size=100)], [summary("only", 1.8, 2.0, 2.2)], "")
