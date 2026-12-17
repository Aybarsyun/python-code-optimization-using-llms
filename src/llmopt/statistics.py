from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from typing import Literal

from llmopt.models import (
    BenchmarkConfig,
    CaseMeasurement,
    CaseSummary,
    Constraints,
    Evaluation,
    MeasurementPhase,
    Interval,
)


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values or not 0 <= fraction <= 1:
        raise ValueError("Percentile needs data and a fraction in [0, 1].")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def relative_mad(values: Sequence[float]) -> float:
    middle = statistics.median(values)
    if middle <= 0:
        raise ValueError("Timings must be positive.")
    return statistics.median(abs(value - middle) for value in values) / middle


def log_speedups(measurement: CaseMeasurement) -> list[float]:
    return [math.log(pair.original) - math.log(pair.candidate) for pair in measurement.pairs]


def bootstrap_interval(
    cases: list[CaseMeasurement], config: BenchmarkConfig, seed: int,
) -> Interval:
    if not cases:
        raise ValueError("At least one measured case is required.")
    rng = random.Random(seed)
    groups = [log_speedups(case) for case in cases]
    # Normalize before summing so valid large weights cannot overflow the mean.
    scale = max(case.weight for case in cases)
    weights = [case.weight / scale for case in cases]
    weight = sum(weights)
    estimate = math.exp(sum(
        value * statistics.fmean(group) for value, group in zip(weights, groups, strict=True)
    ) / weight)
    resampled = []
    for _ in range(config.bootstrap_samples):
        weighted = 0.0
        for value, group in zip(weights, groups, strict=True):
            sampled = rng.choices(group, k=len(group))
            weighted += value * statistics.fmean(sampled)
        resampled.append(math.exp(weighted / weight))
    tail = (1 - config.confidence) / 2
    return Interval(
        estimate=estimate, low=percentile(resampled, tail), high=percentile(resampled, 1 - tail),
    )


def decisive_despite_noise(
    measurement: CaseMeasurement,
    original_mad: float,
    candidate_mad: float,
    config: BenchmarkConfig,
    constraints: Constraints,
    *,
    guardrail_only: bool,
) -> bool:
    """Whether a case's timing noise is too small to change its decision.

    True when the least favorable timing pair still beats the case's threshold after the
    original's time is divided, and the candidate's multiplied, by (1 + noise_margin_mads x
    that side's relative MAD). The threshold is min_speedup (or only the slowdown guardrail with guardrail_only).
    This depends on no resampling, so it holds with few pairs.
    """
    if not config.noise_margin_mads:
        return False
    threshold = 1 / constraints.max_case_slowdown
    if not guardrail_only:
        threshold = max(threshold, constraints.min_speedup)
    margin = (1 + config.noise_margin_mads * original_mad) * (1 + config.noise_margin_mads * candidate_mad)
    worst = min(pair.original / pair.candidate for pair in measurement.pairs)
    return worst >= threshold * margin


def cached_across_calls(
    measurement: CaseMeasurement, config: BenchmarkConfig, constraints: Constraints,
) -> str | None:
    """A reason when the candidate's speed comes only from repeating the same call.

    Timing repeats one call on one input in each process, so work cached across calls (a
    module-level memo, lru_cache on a helper) is paid only by the first call. That shows as a
    first call far slower than the repeats, relative to the original, while the first call
    itself is no faster than the original's first call.
    """
    if not config.max_first_call_ratio:
        return None
    original_first = [pair.original_first for pair in measurement.pairs if pair.original_first]
    candidate_first = [pair.candidate_first for pair in measurement.pairs if pair.candidate_first]
    if len(original_first) != len(measurement.pairs) or len(candidate_first) != len(measurement.pairs):
        return None
    original_ratio = statistics.median(
        first / pair.original for first, pair in zip(original_first, measurement.pairs, strict=True))
    candidate_ratio = statistics.median(
        first / pair.candidate for first, pair in zip(candidate_first, measurement.pairs, strict=True))
    first_call_speedup = statistics.median(original_first) / statistics.median(candidate_first)
    if candidate_ratio > config.max_first_call_ratio * max(original_ratio, 1.0) \
            and first_call_speedup < constraints.min_speedup:
        return (f"{measurement.name}: the candidate's first call is {candidate_ratio:.0f}x its repeated calls "
                f"and {first_call_speedup:.2f}x the original's first-call speed; the timed speedup "
                "comes from work cached across calls.")
    return None


def summarize(
    measurements: list[CaseMeasurement],
    config: BenchmarkConfig,
    constraints: Constraints,
    *,
    seed: int,
    phase: MeasurementPhase,
    guardrail_only: bool = False,
    sequential: Literal["pass", "fail"] | None = None,
) -> Evaluation:
    """Decide an evaluation from paired timings and memory.

    ``sequential`` is the anytime-valid verdict of ``llmopt.sequential`` when it stopped
    early: "pass" replaces the bootstrap lower-bound tests (every case is confidently above
    its threshold, which implies the aggregate is); "fail" adds a confident failure. The
    dispersion, cache and memory checks apply either way.
    """
    if phase not in {"search", "validation"}:
        raise ValueError("Unknown measurement phase.")
    summaries = []
    reasons = []
    confident_failure = False
    any_noisy_case = False
    if sequential == "fail":
        reasons.append(
            "Sequential test: the speedup is confidently below the slowdown guardrail." if guardrail_only
            else "Sequential test: every case's speedup is confidently below min_speedup."
        )
        confident_failure = True
    for index, measurement in enumerate(measurements):
        if any(value <= 0 for value in measurement.original_memory + measurement.candidate_memory):
            raise ValueError("Peak RSS measurements must be positive.")
        speedup = bootstrap_interval([measurement], config, seed + index + 1)
        original = [pair.original for pair in measurement.pairs]
        candidate = [pair.candidate for pair in measurement.pairs]
        original_memory = int(statistics.median(measurement.original_memory))
        candidate_memory = int(statistics.median(measurement.candidate_memory))
        memory_ratio = candidate_memory / original_memory
        original_mad, candidate_mad = relative_mad(original), relative_mad(candidate)
        noisy = max(original_mad, candidate_mad) > config.max_relative_mad
        if noisy and decisive_despite_noise(measurement, original_mad, candidate_mad, config, constraints,
                                            guardrail_only=guardrail_only):
            noisy = False
        any_noisy_case = any_noisy_case or noisy
        # With a floor set, a relative slowdown counts only if it is also that large per call.
        floor = constraints.min_case_slowdown_seconds
        material = not floor or statistics.median(candidate) - statistics.median(original) > floor
        if sequential != "pass" and material and speedup.low < 1 / constraints.max_case_slowdown:
            reasons.append(f"{measurement.name}: per-case speedup lower bound is below the guardrail.")
        if sequential != "pass" and material and not noisy and speedup.high < 1 / constraints.max_case_slowdown:
            confident_failure = True
        cached = cached_across_calls(measurement, config, constraints)
        if cached:
            reasons.append(cached)
            confident_failure = True
        if memory_ratio > constraints.max_memory_ratio:
            reasons.append(f"{measurement.name}: peak RSS ratio exceeds the memory limit.")
            confident_failure = True
        if noisy:
            reasons.append(f"{measurement.name}: timing dispersion exceeds max_relative_mad.")
        summaries.append(CaseSummary(
            name=measurement.name, speedup=speedup,
            original_seconds=statistics.median(original), candidate_seconds=statistics.median(candidate),
            memory_ratio=memory_ratio, original_peak_rss_bytes=original_memory,
            candidate_peak_rss_bytes=candidate_memory,
            original_relative_mad=original_mad, candidate_relative_mad=candidate_mad,
            pairs=len(measurement.pairs),
        ))
    aggregate = bootstrap_interval(measurements, config, seed)
    if sequential != "pass" and not guardrail_only and aggregate.low < constraints.min_speedup:
        reasons.append("Aggregate speedup lower bound is below min_speedup.")
    # A narrow bootstrap interval cannot rescue timings rejected by the dispersion
    # gate. Noise in any input case also makes the aggregate interval untrustworthy.
    if sequential != "pass" and not guardrail_only and not any_noisy_case \
            and aggregate.high < constraints.min_speedup:
        confident_failure = True
    return Evaluation(
        speedup=aggregate, cases=summaries, eligible=not reasons, reasons=reasons,
        confidence=config.confidence, phase=phase,
        verdict="pass" if not reasons else "fail" if confident_failure else "inconclusive",
        guardrail_only=guardrail_only,
    )
