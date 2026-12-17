"""Anytime-valid sequential timing (``benchmark.sequential``, src/llmopt/sequential.py).

Three kinds of evidence:

* the e-value is the closed form it claims to be (quadrature, scale invariance);
* validity by simulation: with optional stopping after EVERY pair from ``min_pairs`` to 20,
  the chance that a case at (or inside) the null boundary is ever decided stays below alpha,
  for Gaussian, heavy-tailed and timing-ratio noise;
* the evaluator: clear cases stop early with the fixed design's verdict, undecided ones are
  finished to the configured pairs, ``measure(sequential=...)`` overrides the config, and the
  feature off leaves v1 artifacts and requests unchanged.
"""
from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from typing import Any

import pytest

from llmopt.evaluator import Evaluator
from llmopt.models import BENCHMARK_V2_FIELDS, BenchmarkConfig, Constraints, TaskSpec
from llmopt.sequential import (
    DELTA_GRID,
    _log_denominator,
    _log_j,
    case_decision,
    log_e_value,
    overall,
    thresholds,
)
from llmopt.storage import RunStore

MAX_PAIRS = 20
MIN_PAIRS = 3


# ---------------------------------------------------------------------------------------
# The e-value
# ---------------------------------------------------------------------------------------

def log_j_by_quadrature(n: int, c: float) -> float:
    """log of integral_0^inf u^(n-1) exp(-(u - c)^2 / 2) du by Simpson's rule (in log space)."""
    peak = max(c, 1e-9)
    upper = c + math.sqrt(n) + 40
    steps = 40_000
    width = upper / steps

    def log_f(u: float) -> float:
        if u == 0:
            return -c * c / 2 if n == 1 else -math.inf
        return (n - 1) * math.log(u) - (u - c) ** 2 / 2

    logs = []
    for index in range(steps + 1):
        weight = 1 if index in {0, steps} else 4 if index % 2 else 2
        value = log_f(index * width)
        if value > -math.inf:
            logs.append(math.log(weight) + value)
    top = max(logs + [log_f(peak)])
    return top + math.log(math.fsum(math.exp(item - top) for item in logs) * width / 3)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 12, 20])
@pytest.mark.parametrize("c", [0.05, 1.0, 4.0, 25.0])
def test_log_j_matches_quadrature(n, c):
    assert _log_j(n, c) == pytest.approx(log_j_by_quadrature(n, c), abs=1e-6)


@pytest.mark.parametrize("n", [1, 2, 3, 8, 20])
def test_log_denominator_is_j_at_zero(n):
    assert _log_denominator(n) == pytest.approx(log_j_by_quadrature(n, 0.0), abs=1e-6)


def invariant_bayes_factor(values: list[float], delta: float) -> float:
    """The Bayes factor of N(delta sigma, sigma^2) against N(0, sigma^2) with the 1/sigma
    prior, integrated numerically over sigma (no closed form used)."""
    n = len(values)

    def log_marginal(effect: float) -> float:
        # integral_0^inf sigma^-1 prod phi((x_i - effect sigma) / sigma) / sigma dsigma, over
        # log sigma on a wide grid (the integrand is smooth and unimodal in log sigma).
        logs = []
        grid = [-12 + 24 * index / 20_000 for index in range(20_001)]
        for log_sigma in grid:
            sigma = math.exp(log_sigma)
            square = sum((value / sigma - effect) ** 2 for value in values)
            logs.append(-n * log_sigma - square / 2)
        top = max(logs)
        return top + math.log(math.fsum(math.exp(item - top) for item in logs))

    return math.exp(log_marginal(delta) - log_marginal(0.0))


@pytest.mark.parametrize("values", [[0.3, 0.1, 0.25], [1.0, -0.2, 0.4, 0.5], [0.02, 0.03, 0.01, 0.05, 0.04]])
@pytest.mark.parametrize("delta", [0.5, 2.0])
def test_e_value_is_the_scale_invariant_bayes_factor(values, delta):
    assert math.exp(log_e_value(values, grid=[delta])) == pytest.approx(
        invariant_bayes_factor(values, delta), rel=1e-4)


def test_e_value_is_scale_invariant_and_a_mixture():
    values = [0.12, 0.08, 0.15, 0.11]
    assert log_e_value(values) == pytest.approx(log_e_value([value * 1000 for value in values]))
    parts = [math.exp(log_e_value(values, grid=[delta])) for delta in DELTA_GRID]
    assert math.exp(log_e_value(values)) == pytest.approx(sum(parts) / len(parts))


@pytest.mark.parametrize("values", [[], [-0.1, -0.2, -0.3], [0.1, -0.1], [0.0, 0.0, 0.0]])
def test_no_evidence_without_a_positive_sum(values):
    assert log_e_value(values) == 0.0


# ---------------------------------------------------------------------------------------
# Validity under optional stopping (simulation)
# ---------------------------------------------------------------------------------------

def gaussian(rng: random.Random) -> float:
    return rng.gauss(0, 1)


def student_t3(rng: random.Random) -> float:
    chi = sum(rng.gauss(0, 1) ** 2 for _ in range(3))
    return rng.gauss(0, 1) / math.sqrt(chi / 3)


def timing_ratio(rng: random.Random) -> float:
    """log(original / candidate) of two right-skewed timings with occasional 3x stalls."""
    def side() -> float:
        stall = 3.0 if rng.random() < 0.05 else 1.0
        return stall * rng.lognormvariate(0, 0.1)
    return math.log(side() / side()) / 0.15


NOISES = {"gaussian": gaussian, "student-t3": student_t3, "timing-ratio": timing_ratio}


def ever_decided(
    rng: random.Random, noise, *, shift: float, sigma: float, pass_log: float, low_log: float, alpha: float,
    direction: str,
) -> bool:
    """Stop after every pair from MIN_PAIRS to MAX_PAIRS; True if the case is EVER decided
    in ``direction`` (the error under the null this sequence was drawn from)."""
    log_ratios: list[float] = []
    for _ in range(MAX_PAIRS):
        log_ratios.append(shift + sigma * noise(rng))
        if len(log_ratios) >= MIN_PAIRS:
            decision = case_decision(log_ratios, pass_log=pass_log, low_log=low_log, alpha=alpha)
            if decision is not None:
                return decision == direction
    return False


def crossing_rate(noise, *, alpha: float, offset: float, direction: str, sequences: int, seed: int | str) -> float:
    """Rate of a wrong decision with the true mean log-ratio at the boundary plus ``offset``
    (toward the null's interior), for pass (H0: mean <= log 1.05) or low (H0: mean >= log 1.05)."""
    rng = random.Random(seed)
    pass_log, low_log = thresholds(Constraints(), guardrail_only=False)
    errors = 0
    for _ in range(sequences):
        sigma = rng.choice([0.01, 0.05, 0.3])
        if direction == "pass":
            shift = pass_log - offset * sigma
        else:
            shift = low_log + offset * sigma
        errors += ever_decided(rng, noise, shift=shift, sigma=sigma, pass_log=pass_log, low_log=low_log,
                               alpha=alpha, direction=direction)
    return errors / sequences


@pytest.mark.parametrize("noise", sorted(NOISES))
@pytest.mark.parametrize("alpha", [0.05, 0.01])
@pytest.mark.parametrize("direction", ["pass", "low"])
def test_null_crossing_rate_stays_below_alpha_with_stopping_after_every_pair(noise, alpha, direction):
    sequences = 2000
    rate = crossing_rate(NOISES[noise], alpha=alpha, offset=0.0, direction=direction, sequences=sequences,
                         seed=f"{noise}/{alpha}/{direction}")
    # Ville: P(ever >= 1/alpha) <= alpha. Allow three standard errors of the simulation.
    assert rate <= alpha + 3 * math.sqrt(alpha * (1 - alpha) / sequences), rate


@pytest.mark.parametrize("noise", sorted(NOISES))
def test_inside_the_null_errors_are_rarer_still(noise):
    rate = crossing_rate(NOISES[noise], alpha=0.05, offset=0.5, direction="pass", sequences=1000, seed=11)
    assert rate <= 0.05 / 2, rate


def test_clear_effects_are_decided_within_a_few_pairs():
    rng = random.Random(3)
    pass_log, low_log = thresholds(Constraints(), guardrail_only=False)
    alpha = 0.01 / 4  # four cases
    for speedup, expected, within in [(30.0, "pass", 3), (2.0, "pass", 6), (0.5, "low", 6), (0.8, "low", 8)]:
        decided = 0
        for _ in range(100):
            values = [math.log(speedup) + rng.gauss(0, 0.05) for _ in range(within)]
            decided += any(
                case_decision(values[:n], pass_log=pass_log, low_log=low_log, alpha=alpha) == expected
                for n in range(MIN_PAIRS, within + 1))
        assert decided >= 95, (speedup, decided)


def test_near_the_threshold_nothing_is_decided_early():
    rng = random.Random(4)
    pass_log, low_log = thresholds(Constraints(), guardrail_only=False)
    values = [math.log(1.05) + rng.gauss(0, 0.05) for _ in range(MAX_PAIRS)]
    assert all(
        case_decision(values[:n], pass_log=pass_log, low_log=low_log, alpha=0.01) is None
        for n in range(MIN_PAIRS, MAX_PAIRS + 1))


def test_thresholds_and_overall():
    constraints = Constraints(min_speedup=1.2, max_case_slowdown=1.1)
    assert thresholds(constraints, guardrail_only=False) == (math.log(1.2), math.log(1.2))
    assert thresholds(constraints, guardrail_only=True) == (math.log(1 / 1.1), math.log(1 / 1.1))
    assert overall(["pass", "pass"], guardrail_only=False) == "pass"
    assert overall(["pass", None], guardrail_only=False) is None
    assert overall(["pass", "low"], guardrail_only=False) is None
    assert overall(["low", "low"], guardrail_only=False) == "fail"
    assert overall(["pass", "low"], guardrail_only=True) == "fail"
    assert overall([], guardrail_only=False) is None
    assert case_decision([-1.0, -1.1, -0.9, -1.0], pass_log=0.0, low_log=0.0, alpha=0.01, allow_low=False) is None


# ---------------------------------------------------------------------------------------
# The evaluator
# ---------------------------------------------------------------------------------------

def task(cases: int = 2) -> TaskSpec:
    return TaskSpec.model_validate({
        "name": "sequential", "description": "fake timings",
        "project": {"root": ".", "include": ["x.py"], "editable": ["x.py"]},
        "checks": {"command": ["python", "-c", "pass"]},
        "workload": {
            "adapter": "workload.py",
            "search": [{"name": f"search-{index}", "params": {"n": index}} for index in range(cases)],
            "validation": [{"name": f"case-{index}", "params": {"n": 100 + index}} for index in range(cases)],
        },
    })


class TimingExecutor:
    """Fake worker. A pair's two timings depend only on (seed, case, pair index), never on the
    order or the stopping rule, so a sequential and a fixed measurement see the same data."""

    def __init__(self, speedups: dict[str, float], noise: float, seed: int = 0,
                 stall: tuple[float, float] | None = None):
        self.speedups, self.noise, self.seed, self.stall = speedups, noise, seed, stall
        self.counts: dict[tuple[str, str], int] = {}
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def run(self, project: Path, action: str, payload: dict[str, Any], *, timeout=None) -> dict[str, Any]:
        side = "original" if project.name == "original" else "candidate"
        self.calls.append((side, action, copy.deepcopy(payload)))
        if action == "memory":
            return {"peak_rss_bytes": 1_000_000}
        name = payload["case"]["name"]
        index = self.counts.get((side, name), 0)
        self.counts[(side, name)] = index + 1
        rng = random.Random(f"{self.seed}/{name}/{index}/{side}")
        base = 0.01 if side == "original" else 0.01 / self.speedups[name]
        seconds = base * math.exp(rng.gauss(0, self.noise))
        if self.stall is not None and side == "candidate" and rng.random() < self.stall[0]:
            seconds *= self.stall[1]  # a candidate-only stall (the review's skewed null)
        return {"seconds": seconds}

    def bench_calls(self) -> int:
        return sum(action == "bench" for _, action, _ in self.calls)


def evaluate(tmp_path: Path, speedups: dict[str, float], noise: float, *, seed: int = 0, config_sequential=False,
             sequential: bool | None = None, guardrail_only: bool = False, pairs: int = 15,
             stall: tuple[float, float] | None = None, bootstrap_samples: int = 200, **benchmark):
    for name in ("original", "candidate"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    spec = task(len(speedups))
    executor = TimingExecutor(speedups, noise, seed, stall)
    config = BenchmarkConfig(validation_pairs=pairs, memory_repeats=1, bootstrap_samples=bootstrap_samples,
                             sequential=config_sequential, **benchmark)
    store = RunStore(tmp_path / "run")
    evaluator = Evaluator(executor, spec, config, store, seed=seed)
    evaluation = evaluator.measure(
        tmp_path / "original", tmp_path / "candidate", spec.workload.validation, Constraints(),
        phase="validation", artifact_prefix="validation", guardrail_only=guardrail_only,
        **({"sequential": sequential} if sequential is not None else {}),
    )
    return evaluation, executor, store


def test_clear_speedup_is_decided_on_every_planned_pair(tmp_path):
    """Review: a "pass" never stops early; it is the fixed design's decision on all pairs, so
    an accepted patch's speedup and interval come from complete data."""
    speedups = {"case-0": 2.0, "case-1": 3.0}
    sequential, executor, store = evaluate(tmp_path / "s", speedups, 0.01, config_sequential=True)
    fixed, fixed_executor, _ = evaluate(tmp_path / "f", speedups, 0.01)
    assert sequential.verdict == fixed.verdict == "pass"
    assert [case.pairs for case in sequential.cases] == [15, 15]
    assert executor.bench_calls() == fixed_executor.bench_calls() == 2 * 2 * 15
    record = json.loads((store.root / "validation" / "sequential.json").read_text())
    assert record["verdict"] is None and record["stopped_early"] is False
    assert [item["decision"] for item in record["cases"]] == [None, None]
    assert record["alpha_per_test"] == pytest.approx(0.01 / 2)
    # Same pair data (only the AB/BA order differs): exactly the fixed design's evaluation.
    assert sequential.model_dump() == fixed.model_dump()
    batch = json.loads((store.root / "validation" / "batch.json").read_text())
    assert batch["sequential"] == {"min_pairs": 3, "alpha_per_direction": 0.01}


def test_clear_regression_fails_early(tmp_path):
    speedups = {"case-0": 0.5, "case-1": 0.6}
    sequential, executor, _ = evaluate(tmp_path / "s", speedups, 0.03, config_sequential=True)
    fixed, _, _ = evaluate(tmp_path / "f", speedups, 0.03)
    assert sequential.verdict == fixed.verdict == "fail"
    assert any(reason.startswith("Sequential test") for reason in sequential.reasons)
    assert executor.bench_calls() < 2 * 2 * 15


def test_one_slow_case_is_not_enough_to_fail_the_speedup_test(tmp_path):
    # The aggregate can still pass when one case is below min_speedup: the fixed design decides.
    sequential, executor, store = evaluate(
        tmp_path, {"case-0": 3.0, "case-1": 1.0}, 0.02, config_sequential=True)
    record = json.loads((store.root / "validation" / "sequential.json").read_text())
    assert record["verdict"] is None and record["stopped_early"] is False
    assert [case.pairs for case in sequential.cases] == [15, 15]
    assert executor.bench_calls() == 2 * 2 * 15


def test_undecided_measurement_is_finished_and_decided_like_the_fixed_design(tmp_path):
    speedups = {"case-0": 1.06, "case-1": 1.04}
    sequential, executor, store = evaluate(tmp_path / "s", speedups, 0.03, config_sequential=True)
    fixed, _, _ = evaluate(tmp_path / "f", speedups, 0.03)
    assert executor.bench_calls() == 2 * 2 * 15
    record = json.loads((store.root / "validation" / "sequential.json").read_text())
    assert record["verdict"] is None and all(item["pairs"] == 15 for item in record["cases"])
    # Same pair data (only the AB/BA order differs), so exactly the fixed design's decision.
    assert sequential.model_dump() == fixed.model_dump()


def test_guardrail_breach_on_a_probe_fails_early(tmp_path):
    sequential, executor, _ = evaluate(
        tmp_path, {"case-0": 0.5}, 0.03, config_sequential=True, guardrail_only=True)
    assert sequential.verdict == "fail" and executor.bench_calls() == 2 * 3
    harmless, _, _ = evaluate(tmp_path / "ok", {"case-0": 1.0}, 0.01, config_sequential=True, guardrail_only=True)
    assert harmless.verdict == "pass"


def test_measure_argument_overrides_the_config(tmp_path):
    speedups = {"case-0": 0.5, "case-1": 0.5}
    forced_off, executor, store = evaluate(tmp_path / "off", speedups, 0.03, config_sequential=True,
                                           sequential=False)
    assert executor.bench_calls() == 2 * 2 * 15 and not (store.root / "validation" / "sequential.json").exists()
    forced_on, executor, store = evaluate(tmp_path / "on", speedups, 0.03, sequential=True)
    assert executor.bench_calls() < 2 * 2 * 15 and (store.root / "validation" / "sequential.json").exists()
    assert forced_off.verdict == forced_on.verdict == "fail"


def test_sequential_off_keeps_v1_artifacts_and_requests(tmp_path):
    _, executor, store = evaluate(tmp_path, {"case-0": 2.0}, 0.03)
    assert set(json.loads((store.root / "validation" / "batch.json").read_text())) == {
        "phase", "pairs_per_case", "seed", "search_remeasurement", "guardrail_only"}
    assert not (store.root / "validation" / "sequential.json").exists()
    assert all(set(payload) == {"case", "phase"} for _, action, payload in executor.calls if action == "bench")
    assert not set(BenchmarkConfig().model_dump()) & set(BENCHMARK_V2_FIELDS)
    dumped = BenchmarkConfig(sequential=True, sequential_min_pairs=4).model_dump()
    assert dumped["sequential"] is True and dumped["sequential_min_pairs"] == 4
    assert "sequential_alpha" not in dumped


def test_sequential_never_changes_the_pair_order_balance(tmp_path):
    # Balanced AB/BA blocks: a case stopped after an even number of pairs has both orders equally.
    _, _, store = evaluate(tmp_path, {"case-0": 0.5}, 0.03, config_sequential=True, sequential_min_pairs=4)
    measured = json.loads((store.root / "validation" / "measurements.json").read_text())
    orders = [pair["order"] for pair in measured[0]["pairs"]]
    assert len(orders) == 4 and orders.count("AB") == orders.count("BA") == 2


def test_decisions_match_the_fixed_design_with_fewer_pairs(tmp_path):
    """Many simulated candidates, each measured both ways on the same pair data."""
    scenarios = [
        (speedup, noise, seed)
        for speedup in (0.5, 0.8, 0.95, 1.0, 1.3, 1.6, 2.0, 5.0, 30.0)
        for noise in (0.02, 0.06)
        for seed in range(3)
    ]
    agree = disagree = 0
    sequential_pairs = fixed_pairs = 0
    for index, (speedup, noise, seed) in enumerate(scenarios):
        speedups = {"case-0": speedup, "case-1": speedup * 1.1}
        sequential, executor, _ = evaluate(tmp_path / f"s{index}", speedups, noise, seed=seed, config_sequential=True)
        fixed, fixed_executor, _ = evaluate(tmp_path / f"f{index}", speedups, noise, seed=seed)
        sequential_pairs += executor.bench_calls()
        fixed_pairs += fixed_executor.bench_calls()
        if sequential.verdict == fixed.verdict:
            agree += 1
        else:
            disagree += 1
    assert disagree == 0, (agree, disagree)
    # Futility only: only the slower scenarios stop early (2,746 of 3,240 pairs here; with
    # "pass" stops it was under 60%).
    assert sequential_pairs <= 0.9 * fixed_pairs, (sequential_pairs, fixed_pairs)


def test_skewed_null_never_accepts_more_than_the_fixed_design(tmp_path):
    """Regression (review sim2.py, "cstall"): 5% of the candidate's processes stall 3x, and the
    mean log-ratio sits exactly at the 1.05 threshold. Stopping toward "pass" accepted 53.5%
    against the fixed design's 35.7% (2,000 repetitions). Now a pass needs every planned pair
    and v1's rule, so on identical pair data the sequential design accepts a subset of what
    the fixed design accepts."""
    speedup = 1.05 * math.exp(0.05 * math.log(3))  # typical ratio; mean log-ratio = log(1.05)
    accepted = {"sequential": 0, "fixed": 0, "sequential_only": 0}
    for seed in range(120):
        runs = {
            design: evaluate(tmp_path / f"{design}-{seed}", {"case-0": speedup}, 0.03, seed=5000 + seed,
                             config_sequential=design == "sequential", pairs=20, stall=(0.05, 3.0),
                             bootstrap_samples=1000)[0].verdict == "pass"
            for design in ("sequential", "fixed")
        }
        accepted["sequential"] += runs["sequential"]
        accepted["fixed"] += runs["fixed"]
        accepted["sequential_only"] += runs["sequential"] and not runs["fixed"]
    assert accepted["sequential_only"] == 0, accepted
    assert accepted["sequential"] <= accepted["fixed"], accepted
    assert accepted["fixed"] > 10, accepted  # the scenario is the hard one: v1 itself accepts often
