"""The measurement controller: probes planned from [workload.domain] instead of a declared pool."""

from dataclasses import replace

import pytest

from conftest import FakeExecutor, FakeProvider
from llmopt.domain import domain_case, is_domain_case
from llmopt.domain_probes import SMALLEST_TIMED_SIZE, choose_domain_probe, plan, size_ladder
from llmopt.errors import ConfigurationError
from llmopt.models import (
    BenchmarkConfig, CaseMeasurement, Constraints, ProbeResult, RunConfig, TaskSpec, TimingPair,
    WorkloadCase, WorkloadDomain,
)
from llmopt.optimizer import Optimizer
from llmopt.statistics import summarize

KINDS = ["random", "sorted", "edge"]


def domain(**update):
    values = {"size": "size", "min_size": 0, "max_size": 20000, "kinds": KINDS, "fixed": {"ratio": 0.5}}
    values.update(update)
    return WorkloadDomain(**values)


def search(*sizes):
    return [WorkloadCase(name=f"s{size}", params={"size": size, "distinct": 10, "seed": 1}) for size in sizes]


def result(case, status):
    return ProbeResult(case=case, status=status, reason=status)


def test_ladder_steps_outside_the_searched_range_by_a_constant_factor():
    assert size_ladder(domain(), search(1200, 3000)) == ([12000, 20000], [300, 75, 18])


def test_ladder_never_times_below_the_floor():
    up, down = size_ladder(domain(), search(SMALLEST_TIMED_SIZE * 3, 100))
    assert down == []
    assert up[-1] == 20000


def test_plan_scales_up_then_down_then_covers_every_kind():
    names = [case.name for case, _ in plan(domain(), search(1200, 3000), seed=7)]
    assert names[:4] == [
        "domain-random-12000-s7", "domain-random-18-s7", "domain-sorted-3000-s7", "domain-edge-3000-s7",
    ]
    assert len(names) == len(set(names))
    cases = [case for case, _ in plan(domain(), search(1200, 3000), seed=7)]
    assert all(is_domain_case(domain(), case) for case in cases)


def test_plan_falls_back_to_the_geometric_middle_without_sized_search_cases():
    cases = [WorkloadCase(name="x", params={"other": 1})]
    first, _ = plan(domain(min_size=100, max_size=10000), cases, seed=0)[0]
    assert first.params["size"] == 4000


def test_farthest_follows_the_plan_and_random_is_a_seeded_permutation():
    ordered = [case.name for case, _ in plan(domain(), search(1200, 3000), seed=3)]

    def drain(strategy, seed=3):
        current = []
        while choice := choose_domain_probe(domain(), search(1200, 3000), current, [], strategy=strategy, seed=seed):
            current.append(result(choice.case, "passed"))
        return [item.case.name for item in current]

    assert drain("farthest") == ordered
    shuffled = drain("random")
    assert sorted(shuffled) == sorted(ordered) and shuffled != ordered
    assert drain("random") == shuffled


def test_adaptive_repeats_an_inconclusive_probe_once_with_a_fresh_seed():
    first = choose_domain_probe(domain(), search(1200, 3000), [], [], strategy="adaptive", seed=3)
    current = [result(first.case, "inconclusive")]
    retry = choose_domain_probe(domain(), search(1200, 3000), current, [], strategy="adaptive", seed=3)
    assert retry.case == domain_case(domain(), size=12000, kind="random", seed=4)
    current.append(result(retry.case, "passed"))
    following = choose_domain_probe(domain(), search(1200, 3000), current, [], strategy="adaptive", seed=3)
    assert following.case.name == "domain-random-18-s3"


def test_adaptive_revisits_earlier_failures_worst_first():
    sorted_case = domain_case(domain(), size=3000, kind="sorted", seed=3)
    edge_case = domain_case(domain(), size=3000, kind="edge", seed=3)
    history = [result(sorted_case, "regression"), result(edge_case, "failed_checks")]
    choice = choose_domain_probe(domain(), search(1200, 3000), [], history, strategy="adaptive", seed=3)
    assert choice.case == edge_case
    farthest = choose_domain_probe(domain(), search(1200, 3000), [], history, strategy="farthest", seed=3)
    assert farthest.case.name == "domain-random-12000-s3"


def test_is_domain_case_rejects_declared_and_altered_cases():
    case = domain_case(domain(), size=40, kind="sorted", seed=2)
    assert is_domain_case(domain(), case)
    assert not is_domain_case(None, case)
    assert not is_domain_case(domain(), search(40)[0])
    assert not is_domain_case(domain(), case.model_copy(update={"params": {**case.params, "extra": 1}}))
    assert not is_domain_case(domain(), case.model_copy(update={"name": "validation-like"}))


def timing(original, candidate):
    return CaseMeasurement(
        name="tiny", weight=1.0,
        pairs=[TimingPair(original=original, candidate=candidate, order="AB") for _ in range(5)],
        original_memory=[1000] * 3, candidate_memory=[1000] * 3,
    )


@pytest.mark.parametrize(("candidate", "eligible"), [(0.7e-6, True), (4.6e-6, False)])
def test_absolute_floor_ignores_sub_microsecond_slowdowns(candidate, eligible):
    constraints = Constraints(min_case_slowdown_seconds=1e-6)
    evaluation = summarize(
        [timing(0.55e-6, candidate)], BenchmarkConfig(bootstrap_samples=200), constraints,
        seed=1, phase="search", guardrail_only=True,
    )
    assert evaluation.eligible is eligible
    relative = summarize(
        [timing(0.55e-6, candidate)], BenchmarkConfig(bootstrap_samples=200), Constraints(),
        seed=1, phase="search", guardrail_only=True,
    )
    assert not relative.eligible


def without_domain(task):
    data = task.spec.model_dump()
    data["workload"]["domain"] = None
    return replace(task, spec=TaskSpec.model_validate(data))


def configure(config, **search_update):
    data = config.model_dump()
    data["search"].update(search_update)
    return RunConfig.model_validate(data)


def test_probe_budget_needs_a_pool_or_a_domain(task, config, tmp_path):
    with pytest.raises(ConfigurationError, match="workload.domain"):
        Optimizer(without_domain(task), configure(config, probe_budget=2), tmp_path / "run",
                  executor=FakeExecutor(), provider=FakeProvider([]))


def test_generated_probes_run_and_are_revalidated(task, config, tmp_path, good_proposal):
    executor = FakeExecutor()
    run = Optimizer(task, configure(config, probe_budget=3), tmp_path / "run",
                    executor=executor, provider=FakeProvider([good_proposal]))
    outcome = run.run()

    assert outcome.status == "improved"
    names = [probe.case.name for probe in outcome.candidates[0].probes]
    assert names == [case.name for case, _ in plan(task.spec.workload.domain, task.spec.workload.search, 42)[:3]]
    assert {case.name for case in outcome.probe_validation.cases} == set(names)
    validation_names = {case.name for case in task.spec.workload.validation}
    assert not validation_names & set(names)


def test_generated_behavior_difference_rejects_the_candidate(task, config, tmp_path, good_proposal):
    executor = FakeExecutor()
    executor.mismatch_names = {"domain-random-18-s42"}
    outcome = Optimizer(task, configure(config, probe_budget=3), tmp_path / "run",
                        executor=executor, provider=FakeProvider([good_proposal])).run()

    assert outcome.status == "unchanged"
    assert outcome.candidates[0].status == "failed_checks"
    assert "domain-random-18-s42" in outcome.candidates[0].reason
