import pytest
from pydantic import ValidationError

from llmopt.config import load_config, load_task, read_toml
from llmopt.errors import ConfigurationError
from llmopt.models import (
    BenchmarkConfig, CaseMeasurement, Constraints, Evaluation, Interval, RunConfig,
    RunResult, TimingPair, WorkloadCase, WorkloadSpec,
)
from llmopt.statistics import summarize


def test_secure_default():
    assert RunConfig().execution.backend == "docker"
    assert RunConfig().benchmark.engine == "builtin"
    assert RunConfig().benchmark.search_remeasurement_pairs == 0
    assert RunConfig().search.probe_budget == 0
    assert RunConfig().search.probe_strategy == "adaptive"
    assert RunConfig().search.example_limit == 0


@pytest.mark.parametrize("pairs", [1, 3, 5, 101, True, "15"])
def test_invalid_search_remeasurement_budget(pairs):
    with pytest.raises(ValidationError):
        BenchmarkConfig(search_pairs=5, search_remeasurement_pairs=pairs)


def test_enabled_search_remeasurement_budget_is_larger():
    assert BenchmarkConfig(search_pairs=5, search_remeasurement_pairs=15).search_remeasurement_pairs == 15


def test_legacy_evaluation_loads_without_verdict():
    evaluation = Evaluation(
        speedup=Interval(estimate=1.0, low=0.9, high=1.1), cases=[], eligible=False,
        reasons=["Old failure reason"], confidence=0.95, phase="search",
    )
    assert evaluation.verdict is None
    with pytest.raises(ValidationError, match="agree with eligibility"):
        Evaluation.model_validate({**evaluation.model_dump(), "verdict": "pass"})


@pytest.mark.parametrize("data", [
    {"surprise": 1}, {"execution": {"memroy_mb": 20}},
    {"search": {"max_candidates": 0}}, {"search": {"max_candidates": "3"}},
    {"benchmark": {"confidence": 1.0}}, {"benchmark": {"validation_pairs": 2}},
])
def test_reject_invalid_config(data):
    with pytest.raises(ValidationError):
        RunConfig.model_validate(data)


@pytest.mark.parametrize("data", [
    {"min_speedup": 1.0}, {"max_memory_ratio": 0.5},
    {"max_changed_lines": 0}, {"max_case_slowdown": float("nan")},
])
def test_constraints_are_validated(data):
    with pytest.raises(ValidationError):
        Constraints.model_validate(data)


def test_duplicate_workload_names():
    with pytest.raises(ValidationError, match="unique"):
        WorkloadSpec(
            adapter="a.py", search=[WorkloadCase(name="same", params={"x": 1})],
            validation=[WorkloadCase(name="same", params={"x": 2})],
        )


def test_identical_holdout_params_rejected():
    with pytest.raises(ValidationError, match="differ"):
        WorkloadSpec(
            adapter="a.py", search=[WorkloadCase(name="a", params={"n": 7, "seed": 3})],
            validation=[WorkloadCase(name="b", params={"seed": 3, "n": 7})],
        )


def test_json_only_workload_parameters():
    with pytest.raises(ValidationError):
        WorkloadCase(name="case", params={"value": object()})


def test_missing_manifest(tmp_path):
    with pytest.raises(ConfigurationError):
        read_toml(tmp_path / "missing.toml", RunConfig)


def test_bad_toml(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("[invalid")
    with pytest.raises(ConfigurationError):
        load_config(path)


def test_override_and_relative_replay(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[provider]\nreplay="replay.json"\n')
    result = load_config(path, {"search": {"max_candidates": 2}})
    assert result.search.max_candidates == 2
    assert result.provider.replay == str(tmp_path / "replay.json")


def test_example_task(task):
    assert task.project.is_dir()
    assert task.adapter.is_file()
    assert len(task.spec.workload.validation) >= 2
    # The example declares a size family, so a run reports a scaling verdict.
    workload = task.spec.workload
    assert workload.scale_dimension == "size"
    family = [
        case for case in workload.search + workload.validation
        if {key: value for key, value in case.params.items() if key != "size"}
        == {"distinct": 800, "seed": 17}
    ]
    assert len({case.params["size"] for case in family}) >= 3


def test_invalid_editable_path(task, tmp_path):
    text = task.manifest.read_text()
    text = text.replace('root = "project"', f'root = "{task.project}"')
    text = text.replace('adapter = "workload.py"', f'adapter = "{task.adapter}"')
    text = text.replace('editable = ["dedup.py"]', 'editable = ["../dedup.py"]')
    path = tmp_path / "task.toml"
    path.write_text(text)
    with pytest.raises(ConfigurationError):
        load_task(path)


def test_protected_editable_path(task, tmp_path):
    text = task.manifest.read_text()
    text = text.replace('root = "project"', f'root = "{task.project}"')
    text = text.replace('adapter = "workload.py"', f'adapter = "{task.adapter}"')
    text = text.replace('editable = ["dedup.py"]', 'editable = ["tests/test_dedup.py"]')
    path = tmp_path / "task.toml"
    path.write_text(text)
    with pytest.raises(ConfigurationError, match="protected"):
        load_task(path)


def test_accepted_result_requires_fresh_evidence():
    with pytest.raises(ValueError, match="selected, accepted"):
        RunResult(task="test", status="improved", reason="missing", elapsed_seconds=1)
    with pytest.raises(ValueError, match="fresh validation"):
        RunResult(
            task="test", status="improved", reason="missing", elapsed_seconds=1,
            selected_candidate="001", accepted_candidate="001",
        )
    with pytest.raises(ValueError, match="Only an improved"):
        RunResult(
            task="test", status="unchanged", reason="bad", elapsed_seconds=1,
            accepted_candidate="001",
        )


@pytest.mark.parametrize("search", [
    {"probe_budget": -1}, {"probe_budget": 17}, {"probe_budget": True},
    {"example_limit": -1}, {"example_limit": 3}, {"example_limit": True},
    {"probe_strategy": "unbounded"},
])
def test_optional_search_features_reject_invalid_bounds(search):
    with pytest.raises(ValidationError):
        RunConfig.model_validate({"search": search})


def probe_workload():
    return {
        "adapter": "adapter.py",
        "search": [{"name": "search", "params": {"size": 10}}],
        "validation": [{"name": "hidden", "params": {"size": 20}}],
        "probes": [{"name": "probe", "params": {"size": 30}}],
        "probe_dimensions": ["size"],
    }


@pytest.mark.parametrize("group", ["search", "validation", "probes"])
@pytest.mark.parametrize("field", ["name", "params"])
def test_probe_pool_cannot_alias_search_hidden_or_other_probe(group, field):
    data = probe_workload()
    other = {"name": "second-probe", "params": {"size": 40}}
    other[field] = data[group][0][field]
    data["probes"].append(other)
    with pytest.raises(ValidationError, match="unique|differ"):
        WorkloadSpec.model_validate(data)


@pytest.mark.parametrize("update", [
    {"probes": []}, {"probe_dimensions": []},
    {"probe_dimensions": ["size", "size"]},
    {"probe_dimensions": ["missing"]},
    {"probe_dimensions": [f"dimension-{i}" for i in range(9)]},
])
def test_probe_pool_requires_bounded_valid_dimensions(update):
    with pytest.raises(ValidationError):
        WorkloadSpec.model_validate({**probe_workload(), **update})


def test_probe_pool_limit_and_hidden_dimensions_are_independent():
    data = probe_workload()
    # Hidden cases need not share search-only selection dimensions.
    data["validation"][0]["params"] = {"private_shape": "held-out"}
    data["probes"] = [
        {"name": f"probe-{i}", "params": {"size": 100 + i}} for i in range(64)
    ]
    assert len(WorkloadSpec.model_validate(data).probes) == 64
    data["probes"].append({"name": "too-many", "params": {"size": 1000}})
    with pytest.raises(ValidationError):
        WorkloadSpec.model_validate(data)


def accepted_probe_result():
    def measured(names, *, guardrail_only=False):
        cases = [CaseMeasurement(
            name=name, weight=1.0,
            pairs=[TimingPair(original=1.0, candidate=0.5, order="AB")] * 3,
            original_memory=[100], candidate_memory=[100],
        ) for name in names]
        return summarize(
            cases, BenchmarkConfig(bootstrap_samples=100), Constraints(), seed=1,
            phase="validation", guardrail_only=guardrail_only,
        ).model_dump()

    def discovered(name, size, status):
        return {"case": {"name": name, "params": {"size": size}}, "status": status, "reason": status}

    return {
        "task": "test", "status": "improved", "reason": "validated", "elapsed_seconds": 1.0,
        "selected_candidate": "001", "accepted_candidate": "001",
        "candidates": [
            {"candidate_id": "001", "status": "measured", "reason": "eligible",
             "probes": [discovered("first-probe", 30, "passed")]},
            {"candidate_id": "002", "status": "failed_checks", "reason": "rejected",
             "probes": [discovered("later-probe", 40, "failed_checks")]},
        ],
        "validation": measured(["search", "hidden"]),
        "probe_validation": measured(["first-probe", "later-probe"], guardrail_only=True),
    }


@pytest.mark.parametrize("defect", ["missing", "partial_union", "not_fresh", "not_guard_only", "failed"])
def test_accepted_result_requires_fresh_guards_for_union_of_all_discovered_probes(defect):
    data = accepted_probe_result()
    assert RunResult.model_validate(data).status == "improved"
    if defect == "missing":
        data["probe_validation"] = None
    elif defect == "partial_union":
        data["probe_validation"]["cases"].pop()
    elif defect == "not_fresh":
        data["probe_validation"]["phase"] = "search"
    elif defect == "not_guard_only":
        data["probe_validation"]["guardrail_only"] = False
    else:
        data["probe_validation"].update(eligible=False, verdict="fail")
    with pytest.raises(ValidationError, match="fresh guardrails"):
        RunResult.model_validate(data)


def test_guard_only_evaluation_cannot_replace_primary_validation():
    data = accepted_probe_result()
    data["validation"]["guardrail_only"] = True
    with pytest.raises(ValidationError, match="fresh validation"):
        RunResult.model_validate(data)
