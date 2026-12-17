"""Anytime-valid early stopping for paired timing (``benchmark.sequential``).

Each case's paired log-ratios ``d = log(original / candidate)`` are tested after every pair
from ``sequential_min_pairs`` on, in two directions:

* up:   H0 ``mean(d) <= log(pass threshold)``; rejecting it decides the case "pass";
* down: H0 ``mean(d) >= log(low threshold)``;  rejecting it decides the case "low".

The test is the safe (anytime-valid) t-test: a Bayes factor for Gaussian data with unknown
variance, with the right-Haar prior 1/sigma on the scale and a mixture over the
standardized effect delta = mean / sigma. Because the scale prior is the right-Haar measure
of the scale group, the Bayes factor equals the likelihood ratio of the scale-invariant
statistic (Wijsman's representation; Berger, Pericchi & Varshavsky 1998), which is a
nonnegative martingale with mean 1 under the null boundary for every sigma. Ville's
inequality then bounds the chance that it EVER reaches 1/alpha by alpha, whatever the
stopping rule.

Sources: Grunwald, de Heide & Koolen, "Safe testing", JRSS-B 86(5), 2024 (Sec. on the safe
t-test); Perez-Ortiz, Lardy, de Heide & Grunwald, "E-statistics, group invariance and
anytime-valid testing", Annals of Statistics 52(4), 2024; Lai, "On confidence sequences",
Annals of Statistics 4(2), 1976 (the same invariant mixture for the normal mean).

Validity is exact at the null boundary for i.i.d. Gaussian log-ratios; inside the null
(a true mean further from the alternative) the statistic is stochastically smaller
(monotone likelihood ratio of the noncentral t family). tests/test_sequential.py checks
both by simulation with optional stopping after every pair up to 20, plus heavy-tailed
timing-like noise, which is an assumption, not a theorem. The level is split by a union
bound: each case and direction is tested at ``sequential_alpha / cases``, so the chance of
any false "pass" is at most ``sequential_alpha``, and likewise for "low".

Only futility stops early (``Evaluator.measure``, since the meter review). The Gaussian
assumption is what a "pass" stop needed, and real timings break it: in the review's
candidate-only-stall null (5% of candidate processes 3x slower, mean log-ratio exactly at
the 1.05 threshold, 1 case, 20 pairs, the same pair data both ways), stopping toward "pass"
accepted 53.5% against the fixed design's 35.7% (2,000 repetitions;
tests/test_sequential.py reproduces the comparison). So a case may stop early only toward
"low", which can only end in a "fail"; a "pass" is decided on the full planned pairs with
v1's bootstrap rule, exactly as the fixed design decides it. An accepted patch's reported
speedup and confidence interval therefore always come from complete data (a sample stopped
when it first looked good overstates the speedup, and its interval under-covers the truth).
The price is the pair savings: only clearly slower candidates stop early, and the passes'
savings are gone (see docs/methods.md).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from llmopt.models import Constraints

CaseDecision = Literal["pass", "low"]
# Mixture over the standardized effect: 0.5 to 128, equal weights. Timing effects are
# large in standardized units (a 2x speedup with 5% noise is delta ~ 10; 30x is ~ 50), and
# only a wide mixture can decide such cases after three pairs.
DELTA_GRID = tuple(2.0 ** power for power in range(-1, 8))


def _log_j(n: int, c: float) -> float:
    """log of J(n, c) = integral_0^inf u^(n-1) exp(-(u - c)^2 / 2) du, for c > 0.

    Integration by parts gives J(n) = c J(n-1) + (n-2) J(n-2), with
    J(1) = sqrt(2 pi) Phi(c) and J(2) = exp(-c^2/2) + c J(1). Every term is positive for
    c > 0, so the forward recursion is stable; it is rescaled to avoid overflow.
    """
    j1 = math.sqrt(math.pi / 2) * math.erfc(-c / math.sqrt(2))
    if n == 1:
        return math.log(j1)
    j2 = math.exp(-c * c / 2) + c * j1
    scale = 0.0
    previous, current = j1, j2
    for k in range(3, n + 1):
        previous, current = current, c * current + (k - 2) * previous
        if current > 1e150:
            previous /= current
            scale += math.log(current)
            current = 1.0
    return scale + math.log(current)


def _log_denominator(n: int) -> float:
    # J(n, 0) = 2^(n/2 - 1) Gamma(n/2).
    return (n / 2 - 1) * math.log(2) + math.lgamma(n / 2)


def log_e_value(values: Sequence[float], grid: Sequence[float] = DELTA_GRID) -> float:
    """log of the mixture safe t-test e-value for H0: mean <= 0 against mean > 0.

    Exact when the sample sum is positive. Otherwise every mixture component is at most 1
    (the integrand is dominated by the null's), so 0.0 is returned as an upper bound: the
    process cannot be near a rejection threshold there.
    """
    n = len(values)
    if n == 0:
        return 0.0
    s1 = math.fsum(values)
    s2 = math.fsum(value * value for value in values)
    if not (s2 > 0 and s1 > 0 and math.isfinite(s1) and math.isfinite(s2)):
        return 0.0
    r = min(s1 / math.sqrt(s2), math.sqrt(n))
    denominator = _log_denominator(n)
    logs = []
    for delta in grid:
        c = delta * r
        logs.append((c * c - n * delta * delta) / 2 + _log_j(n, c) - denominator)
    top = max(logs)
    return top + math.log(math.fsum(math.exp(item - top) for item in logs) / len(logs))


def thresholds(constraints: Constraints, *, guardrail_only: bool) -> tuple[float, float]:
    """(log pass threshold, log low threshold) for one case.

    "pass": confidently above min_speedup and the slowdown guardrail (only the guardrail with
    guardrail_only), so every case passing implies the aggregate passes.
    "low": confidently below min_speedup (below the guardrail with guardrail_only).
    """
    guardrail = 1 / constraints.max_case_slowdown
    if guardrail_only:
        return math.log(guardrail), math.log(guardrail)
    return math.log(max(constraints.min_speedup, guardrail)), math.log(constraints.min_speedup)


def case_decision(
    log_ratios: Sequence[float], *, pass_log: float, low_log: float, alpha: float, allow_low: bool = True,
    allow_pass: bool = True,
) -> CaseDecision | None:
    """Decide one case at level ``alpha`` per direction, or None to keep measuring.

    ``Evaluator.measure`` passes ``allow_pass=False``: only futility stops early (see the
    module docstring); a "pass" is left to the fixed design on every planned pair.
    """
    bound = math.log(1 / alpha)
    if allow_pass and log_e_value([value - pass_log for value in log_ratios]) >= bound:
        return "pass"
    if allow_low and log_e_value([low_log - value for value in log_ratios]) >= bound:
        return "low"
    return None


def overall(decisions: Sequence[CaseDecision | None], *, guardrail_only: bool) -> Literal["pass", "fail"] | None:
    """The evaluation's sequential verdict, or None when the fixed design must decide.

    With ``Evaluator.measure``'s futility-only decisions, the result is "fail" or None.

    Pass needs every case "pass". Fail needs a confident guardrail breach (guardrail_only:
    any case "low"), or, for the speedup test, every case "low": each case's true speedup is
    then below min_speedup, so the weighted aggregate is too.
    """
    if decisions and all(item == "pass" for item in decisions):
        return "pass"
    if guardrail_only and any(item == "low" for item in decisions):
        return "fail"
    if not guardrail_only and decisions and all(item == "low" for item in decisions):
        return "fail"
    return None
