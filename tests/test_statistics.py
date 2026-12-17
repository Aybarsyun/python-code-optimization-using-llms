import pytest
from pydantic import ValidationError

from llmopt.models import BenchmarkConfig, CaseMeasurement, Constraints, Interval, TimingPair
from llmopt.statistics import bootstrap_interval, percentile, relative_mad, summarize


def measurement(name="case", originals=None, candidates=None, memory_ratio=1.0, weight=1.0):
    originals = originals or [1.0] * 5
    candidates = candidates or [0.5] * 5
    return CaseMeasurement(
        name=name, weight=weight,
        pairs=[TimingPair(original=a, candidate=b, order="AB") for a, b in zip(originals, candidates)],
        original_memory=[10000] * 3, candidate_memory=[int(10000 * memory_ratio)] * 3,
    )


def evaluate(cases):
    return summarize(cases, BenchmarkConfig(bootstrap_samples=300), Constraints(), seed=1, phase="validation")


def test_constant_speedup_interval():
    result = evaluate([measurement()])
    assert result.speedup.estimate == pytest.approx(2)
    assert result.speedup.low == pytest.approx(2)
    assert result.eligible
    assert result.verdict == "pass"


def test_no_speedup_is_not_improvement():
    result = evaluate([measurement(candidates=[1.0] * 5)])
    assert not result.eligible
    assert any("min_speedup" in reason for reason in result.reasons)
    assert result.verdict == "fail"


def test_slow_case_cannot_hide_behind_large_win():
    result = evaluate([measurement("fast", candidates=[0.01] * 5), measurement("slow", candidates=[1.4] * 5)])
    assert result.speedup.estimate > 1.05
    assert not result.eligible
    assert any("slow:" in reason for reason in result.reasons)
    assert result.verdict == "fail"


def test_memory_guard():
    result = evaluate([measurement(memory_ratio=1.5)])
    assert not result.eligible
    assert any("RSS" in reason for reason in result.reasons)
    assert result.verdict == "fail"


def test_unstable_measurements_rejected():
    result = evaluate([measurement(originals=[1, 2, 3, 4, 5])])
    assert not result.eligible
    assert any("dispersion" in reason for reason in result.reasons)
    assert result.verdict == "inconclusive"


def test_quiet_aggregate_interval_crossing_required_gain_is_inconclusive():
    result = evaluate([measurement(candidates=[0.90, 0.92, 0.94, 0.96, 0.98])])
    assert result.speedup.low < Constraints().min_speedup <= result.speedup.high
    assert result.cases[0].candidate_relative_mad < BenchmarkConfig().max_relative_mad
    assert not result.eligible
    assert result.verdict == "inconclusive"
    assert result.reasons == ["Aggregate speedup lower bound is below min_speedup."]


def test_quiet_case_interval_crossing_slowdown_limit_is_inconclusive():
    result = evaluate([
        measurement("uncertain", candidates=[1.0, 1.02, 1.04, 1.06, 1.08]),
        measurement("fast"),
    ])
    assert result.speedup.low >= Constraints().min_speedup
    uncertain = result.cases[0]
    assert uncertain.speedup.low < 1 / Constraints().max_case_slowdown <= uncertain.speedup.high
    assert uncertain.candidate_relative_mad < BenchmarkConfig().max_relative_mad
    assert not result.eligible
    assert result.verdict == "inconclusive"
    assert result.reasons == ["uncertain: per-case speedup lower bound is below the guardrail."]


@pytest.mark.parametrize("originals,candidates", [
    ([1, 2, 3, 4, 5], [20] * 5),
    ([1] * 5, [10, 20, 30, 40, 50]),
    ([1, 2, 3, 4, 5], [2, 4, 6, 8, 10]),
])
def test_noisy_timings_cannot_establish_a_performance_failure(originals, candidates):
    result = evaluate([measurement(originals=originals, candidates=candidates)])
    assert result.speedup.high < 1 / Constraints().max_case_slowdown
    assert not result.eligible
    assert result.verdict == "inconclusive"
    assert result.reasons == [
        "case: per-case speedup lower bound is below the guardrail.",
        "case: timing dispersion exceeds max_relative_mad.",
        "Aggregate speedup lower bound is below min_speedup.",
    ]


def test_noisy_case_prevents_confident_aggregate_failure():
    result = evaluate([
        measurement("quiet", candidates=[1.0] * 5),
        measurement("noisy", originals=[1, 2, 3, 4, 5], candidates=[20] * 5),
    ])
    assert result.speedup.high < Constraints().min_speedup
    assert result.cases[0].speedup.low >= 1 / Constraints().max_case_slowdown
    assert result.verdict == "inconclusive"
    assert not result.eligible


def test_quiet_regression_still_fails_with_another_noisy_case():
    result = evaluate([
        measurement("quiet-slow", candidates=[1.4] * 5),
        measurement("noisy-fast", originals=[1, 2, 3, 4, 5]),
    ])
    assert result.speedup.low > Constraints().min_speedup
    assert result.cases[0].speedup.high < 1 / Constraints().max_case_slowdown
    assert result.verdict == "fail"
    assert not result.eligible


def test_memory_failure_is_not_downgraded_by_timing_noise():
    result = evaluate([measurement(originals=[1, 2, 3, 4, 5], memory_ratio=1.5)])
    assert result.verdict == "fail"
    assert not result.eligible
    assert any("RSS" in reason for reason in result.reasons)
    assert any("dispersion" in reason for reason in result.reasons)


def test_threshold_equalities_keep_existing_acceptance_rules(monkeypatch):
    config, constraints = BenchmarkConfig(), Constraints()
    floor = 1 / constraints.max_case_slowdown
    intervals = iter([
        Interval(estimate=floor, low=floor, high=floor),
        Interval(estimate=constraints.min_speedup, low=constraints.min_speedup, high=constraints.min_speedup),
    ])
    monkeypatch.setattr("llmopt.statistics.bootstrap_interval", lambda *args: next(intervals))
    result = summarize([measurement()], config, constraints, seed=1, phase="search")
    assert result.eligible
    assert result.verdict == "pass"
    assert result.reasons == []


@pytest.mark.parametrize("boundary", ["case", "aggregate"])
def test_upper_bound_exactly_on_threshold_is_inconclusive(monkeypatch, boundary):
    config, constraints = BenchmarkConfig(), Constraints()
    floor = 1 / constraints.max_case_slowdown
    case_interval = Interval(estimate=2.0, low=2.0, high=2.0)
    aggregate_interval = case_interval
    if boundary == "case":
        case_interval = Interval(estimate=floor - 0.01, low=floor - 0.02, high=floor)
    else:
        target = constraints.min_speedup
        aggregate_interval = Interval(estimate=target - 0.01, low=target - 0.02, high=target)
    intervals = iter([case_interval, aggregate_interval])
    monkeypatch.setattr("llmopt.statistics.bootstrap_interval", lambda *args: next(intervals))
    result = summarize([measurement()], config, constraints, seed=1, phase="search")
    assert not result.eligible
    assert result.verdict == "inconclusive"


def test_weighted_geometric_mean():
    result = evaluate([measurement("a", candidates=[0.25] * 5, weight=1), measurement("b", candidates=[0.5] * 5, weight=3)])
    assert result.speedup.estimate == pytest.approx((4 * 2**3) ** 0.25)


def test_bootstrap_seed_is_reproducible():
    cases = [measurement(originals=[1, 1.03, 0.99, 1.02, 1.01])]
    config = BenchmarkConfig(bootstrap_samples=200)
    assert bootstrap_interval(cases, config, 19) == bootstrap_interval(cases, config, 19)


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_bad_timings_rejected(value):
    with pytest.raises(ValidationError):
        TimingPair(original=value, candidate=1.0, order="AB")


def test_percentiles_and_mad():
    assert percentile([1, 2, 3], 0.25) == 1.5
    assert relative_mad([2, 2, 2]) == 0
    with pytest.raises(ValueError):
        percentile([], 0.5)


def test_empty_measurements_fail():
    with pytest.raises(ValueError):
        bootstrap_interval([], BenchmarkConfig(), 1)


def test_guard_only_neutral_workload_does_not_require_an_aggregate_gain():
    cases = [measurement(candidates=[1.0] * 5)]
    primary = evaluate(cases)
    guarded = summarize(
        cases, BenchmarkConfig(bootstrap_samples=300), Constraints(), seed=1,
        phase="validation", guardrail_only=True,
    )
    assert primary.verdict == "fail"
    assert not primary.guardrail_only
    assert guarded.verdict == "pass"
    assert guarded.eligible and guarded.guardrail_only
    assert guarded.reasons == []
    assert guarded.speedup == primary.speedup
    assert guarded.cases == primary.cases


@pytest.mark.parametrize("kwargs,verdict,reason", [
    ({"candidates": [1.4] * 5}, "fail", "per-case"),
    # Noisy and no faster: the guardrail cannot be decided either way.
    ({"originals": [1, 2, 3, 4, 5], "candidates": [1.0] * 5}, "inconclusive", "dispersion"),
    ({"memory_ratio": 1.5}, "fail", "RSS"),
])
def test_guard_only_preserves_slowdown_noise_and_memory_gates(kwargs, verdict, reason):
    result = summarize(
        [measurement(**kwargs)], BenchmarkConfig(bootstrap_samples=300), Constraints(),
        seed=1, phase="search", guardrail_only=True,
    )
    assert result.guardrail_only
    assert not result.eligible
    assert result.verdict == verdict
    assert any(reason in item for item in result.reasons)
    assert not any("min_speedup" in item for item in result.reasons)


def test_noisy_case_far_above_the_threshold_is_decisive():
    # The sympy necklaces fix on a shared host: about 1000x faster, but 13% timing dispersion.
    originals = [0.131, 0.150, 0.128, 0.134, 0.112]
    candidates = [0.000122, 0.000140, 0.000101, 0.000123, 0.000105]
    result = evaluate([measurement(originals=originals, candidates=candidates)])
    case = result.cases[0]
    assert max(case.original_relative_mad, case.candidate_relative_mad) > BenchmarkConfig().max_relative_mad
    assert result.eligible and result.verdict == "pass"
    assert not result.reasons


def test_noise_margin_zero_restores_the_plain_dispersion_gate():
    originals = [0.131, 0.150, 0.128, 0.134, 0.112]
    candidates = [0.000122, 0.000140, 0.000101, 0.000123, 0.000105]
    result = summarize([measurement(originals=originals, candidates=candidates)],
                       BenchmarkConfig(bootstrap_samples=300, noise_margin_mads=0), Constraints(),
                       seed=1, phase="validation")
    assert result.verdict == "inconclusive"
    assert result.reasons == ["case: timing dispersion exceeds max_relative_mad."]


@pytest.mark.parametrize("originals,candidates", [
    # Worst pair is exactly 2x, below 1.05 x (1 + 3 x 0.33) = 2.1.
    ([1, 2, 3, 4, 5], [0.5] * 5),
    # Modest speedup with noise: noise could plausibly explain it.
    ([1.0, 1.3, 0.85, 1.4, 1.0], [0.8] * 5),
    # One unfavorable pair is enough to keep the case inconclusive.
    ([1.0] * 5, [0.01, 0.013, 0.008, 0.011, 2.0]),
])
def test_noisy_case_near_the_threshold_stays_inconclusive(originals, candidates):
    result = evaluate([measurement(originals=originals, candidates=candidates)])
    assert result.verdict == "inconclusive"
    assert "case: timing dispersion exceeds max_relative_mad." in result.reasons


def test_guardrail_only_uses_the_slowdown_limit_as_threshold():
    # Same speed, noisy original: not decisive (needs about 0.97 x margin > 1 in every pair).
    same = summarize([measurement(originals=[1, 1.3, 0.8, 1.2, 1.0], candidates=[0.8] * 5)],
                     BenchmarkConfig(bootstrap_samples=300), Constraints(), seed=1, phase="search",
                     guardrail_only=True)
    assert "case: timing dispersion exceeds max_relative_mad." in same.reasons
    fast = summarize([measurement(originals=[1, 1.3, 0.8, 1.2, 1.0], candidates=[0.1] * 5)],
                     BenchmarkConfig(bootstrap_samples=300), Constraints(), seed=1, phase="search",
                     guardrail_only=True)
    assert fast.eligible


def first_call_measurement(original_first, candidate_first, originals=None, candidates=None):
    originals = originals or [1.0] * 5
    candidates = candidates or [0.01] * 5
    return CaseMeasurement(
        name="case", weight=1.0,
        pairs=[TimingPair(original=a, candidate=b, order="AB", original_first=original_first,
                          candidate_first=candidate_first) for a, b in zip(originals, candidates)],
        original_memory=[10000] * 3, candidate_memory=[10000] * 3,
    )


def test_speedup_that_exists_only_on_repeated_calls_fails():
    # A memo across calls: the first call costs what the original costs, the repeats are free.
    result = evaluate([first_call_measurement(original_first=1.0, candidate_first=1.0)])
    assert result.verdict == "fail" and not result.eligible
    assert "cached across calls" in result.reasons[0]


def test_fast_first_call_is_not_mistaken_for_caching():
    # Bytecode warm-up makes the candidate's first call slower than its repeats, but the
    # first call is still far faster than the original's.
    result = evaluate([first_call_measurement(original_first=1.1, candidate_first=0.3)])
    assert result.verdict == "pass"


def test_timings_without_first_calls_skip_the_cache_check():
    assert evaluate([measurement(candidates=[0.01] * 5)]).verdict == "pass"


def test_first_call_check_can_be_turned_off():
    result = summarize([first_call_measurement(original_first=1.0, candidate_first=1.0)],
                       BenchmarkConfig(bootstrap_samples=300, max_first_call_ratio=0), Constraints(),
                       seed=1, phase="validation")
    assert result.verdict == "pass"
