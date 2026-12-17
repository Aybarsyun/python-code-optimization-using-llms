"""Diagnostics over measured sizes; this module does not select candidates.

Supply sizes explicitly for one workload family, holding its other parameters
fixed. Results describe only the supplied measurements, not unmeasured sizes.
The existing optimizer's aggregate, memory and noise gates still apply.
"""
from __future__ import annotations

import json
import math
import statistics
from typing import Literal

from llmopt.models import (
    CaseSummary,
    ScaleAssessment,
    ScalePoint,
    ScalingVerdict,
    WorkloadCase,
)


def _shape(case: WorkloadCase, scale_dimension: str) -> str:
    """Identify a workload family: every parameter except the scale dimension."""
    rest = {key: value for key, value in case.params.items() if key != scale_dimension}
    return json.dumps(rest, sort_keys=True, allow_nan=False)


def scale_points(
    cases: list[WorkloadCase], summaries: list[CaseSummary], scale_dimension: str,
) -> tuple[list[ScalePoint], list[str]]:
    """Collect one same-shape family of measured cases, largest family wins.

    Cases that differ in any other parameter describe a different workload shape,
    not a larger input, so mixing them would attribute a shape effect to size.
    Returns the family and the names excluded from it, so a thin verdict can be
    read against what was available rather than looking like missing data.
    """
    if not scale_dimension:
        raise ValueError("A scale dimension is required.")
    measured = {summary.name: summary for summary in summaries}
    families: dict[str, list[ScalePoint]] = {}
    excluded: list[str] = []
    for case in sorted(cases, key=lambda item: item.name):
        summary = measured.get(case.name)
        value = case.params.get(scale_dimension)
        if summary is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            excluded.append(case.name)
            continue
        if not math.isfinite(value) or value <= 0:
            excluded.append(case.name)
            continue
        families.setdefault(_shape(case, scale_dimension), []).append(
            ScalePoint(name=case.name, size=float(value), speedup=summary.speedup)
        )
    if not families:
        return [], excluded
    # Prefer the family with the most distinct sizes; the shape key breaks ties
    # so the same inputs always yield the same family.
    def rank(item: tuple[str, list[ScalePoint]]) -> tuple[int, str]:
        shape, points = item
        return -len({point.size for point in points}), shape

    chosen_shape, chosen = min(families.items(), key=rank)
    excluded += [
        point.name for shape, points in families.items() if shape != chosen_shape for point in points
    ]
    seen: set[float] = set()
    family: list[ScalePoint] = []
    for point in sorted(chosen, key=lambda item: (item.size, item.name)):
        # Two cases at one size add no scaling information; keep the first by name.
        if point.size in seen:
            excluded.append(point.name)
            continue
        seen.add(point.size)
        family.append(point)
    return family, sorted(excluded)


def log_log_slope(points: list[ScalePoint]) -> float | None:
    """Descriptive slope of point estimates, with no confidence or pass claim."""
    if len(points) < 2:
        return None
    xs = [math.log(point.size) for point in points]
    ys = [math.log(point.speedup.estimate) for point in points]
    mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator == 0:
        return None
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denominator


def check_scaling(
    points: list[ScalePoint], *, min_speedup: float = 1.0, max_case_slowdown: float = 1.03,
    excluded: list[str] | None = None,
) -> ScalingVerdict:
    """Check every measured size against the permitted slowdown.

    An upper bound below 1 / max_case_slowdown demonstrates a regression.
    An interval crossing that limit is inconclusive. ``holds`` requires every
    lower bound to meet it and at least two sizes. This is separate from the
    optimizer's eligibility decision. Per-size min_speedup results and shrinking
    benefits are diagnostics; neither substitutes for the aggregate speedup gate.
    Input intervals are compared as supplied, without a joint-confidence claim.
    """
    if (isinstance(min_speedup, bool) or not isinstance(min_speedup, (int, float))
            or not math.isfinite(min_speedup) or min_speedup <= 0):
        raise ValueError("min_speedup must be finite and positive.")
    if (isinstance(max_case_slowdown, bool) or not isinstance(max_case_slowdown, (int, float))
            or not math.isfinite(max_case_slowdown) or max_case_slowdown < 1):
        raise ValueError("max_case_slowdown must be finite and at least 1.")
    sizes = [point.size for point in points]
    if len(set(sizes)) != len(sizes):
        raise ValueError("Scaling points must have distinct sizes.")
    ordered = sorted(points, key=lambda point: point.size)
    floor = 1 / max_case_slowdown
    cases: list[ScaleAssessment] = []
    reasons: list[str] = []
    warnings: list[str] = []
    best_lower: ScalePoint | None = None
    for point in ordered:
        interval = point.speedup
        slowdown: Literal["within_limit", "regression", "inconclusive"]
        if interval.high < floor:
            slowdown = "regression"
            reasons.append(
                f"{point.name}: slower than the original beyond the allowed slowdown at "
                f"size {point.size:g} (speedup upper bound {interval.high:.3g} < {floor:.3g})."
            )
        elif interval.low < floor:
            slowdown = "inconclusive"
            reasons.append(f"{point.name}: interval crosses the slowdown limit at size {point.size:g}.")
        else:
            slowdown = "within_limit"

        minimum: Literal["met", "below", "inconclusive"]
        if interval.low >= min_speedup:
            minimum = "met"
        elif interval.high < min_speedup:
            minimum = "below"
            warnings.append(f"{point.name}: below min_speedup {min_speedup:g} at size {point.size:g}.")
        else:
            minimum = "inconclusive"
            warnings.append(
                f"{point.name}: cannot determine whether min_speedup {min_speedup:g} "
                f"is met at size {point.size:g}."
            )
        cases.append(ScaleAssessment(
            name=point.name, size=point.size, slowdown=slowdown, minimum_speedup=minimum,
        ))
        # Retain the largest earlier lower bound to catch dips hidden by recovery
        # at a later size, without comparing every pair of points.
        if best_lower is not None and interval.high < best_lower.speedup.low:
            warnings.append(
                f"Speedup decreases from size {best_lower.size:g} to {point.size:g}: "
                f"{best_lower.speedup.low:.3g}x or better to at most {interval.high:.3g}x."
            )
        if best_lower is None or interval.low > best_lower.speedup.low:
            best_lower = point

    status: Literal["holds", "regression", "inconclusive", "not_assessed"]
    if len(ordered) < 2:
        status = "not_assessed"
        reasons.insert(0, "Fewer than two input sizes; scaling was not assessed.")
    elif any(case.slowdown == "regression" for case in cases):
        status = "regression"
    elif any(case.slowdown == "inconclusive" for case in cases):
        status = "inconclusive"
    else:
        status = "holds"
    return ScalingVerdict(
        assessed=len(ordered) >= 2,
        status=status,
        holds=True if status == "holds" else False if status == "regression" else None,
        reasons=reasons, warnings=warnings, cases=cases,
        sizes=[point.size for point in ordered],
        log_log_slope=log_log_slope(ordered),
        excluded=list(excluded or []),
    )
