"""tools/score_methods.py: methods scored on synthetic referee verdicts."""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("score_methods", ROOT / "tools" / "score_methods.py")
assert spec and spec.loader
score_methods = importlib.util.module_from_spec(spec)
sys.modules["score_methods"] = score_methods
spec.loader.exec_module(score_methods)

CONFIG = "a" * 64


def write_run(experiment: Path, task: str, rep: int, verdict: str | None, speedup: float = 1.0, *,
              status: str | None = None, method: str = "pipeline", output_tokens: int = 1000,
              calls: int | None = None, config: str = CONFIG, refereed: bool = True) -> None:
    """One finished run; verdict None means nothing was delivered."""
    delivered = verdict is not None
    run = experiment / "runs" / task / f"rep{rep}"
    run.mkdir(parents=True)
    result = {
        "status": status or ("improved" if delivered else "unchanged"), "reason": "", "candidates": [{}] * 4,
        "elapsed_seconds": 120.0, "input_tokens_known": 2000, "output_tokens_known": output_tokens,
        "token_usage_complete": True, "accepted_candidate": "001" if delivered else None,
    }
    if method != "pipeline":
        result.update(kind="baseline", method=method, model_calls=calls if calls is not None else 4)
    (run / "result.json").write_text(json.dumps(result), encoding="utf-8")
    if not refereed:
        return
    referee = experiment / "referee" / task / f"rep{rep}"
    referee.mkdir(parents=True)
    (referee / "referee.json").write_text(json.dumps({
        "task": task, "run": str(run), "method": method, "run_status": result["status"], "delivered": delivered,
        "verdict": verdict or "none-delivered", "verified_speedup": speedup, "reason": "",
        "hidden_seed": 7919, "referee_config_sha256": config, "referee_version": 1,
    }), encoding="utf-8")


@pytest.fixture
def experiments(tmp_path):
    pipeline, raw = tmp_path / "pipeline", tmp_path / "raw"
    # Pipeline: t1 4x in both reps, t2 2x once and unchanged once, t3 unchanged, t4 delivered nothing faster.
    write_run(pipeline, "t1", 1, "faster-and-correct", 4.0)
    write_run(pipeline, "t1", 2, "faster-and-correct", 4.0)
    write_run(pipeline, "t2", 1, "faster-and-correct", 2.0)
    write_run(pipeline, "t2", 2, None)
    write_run(pipeline, "t3", 1, None)
    write_run(pipeline, "t3", 2, None, status="error")
    write_run(pipeline, "t4", 1, "not-faster", 1.0)
    write_run(pipeline, "t4", 2, None, status="interrupted")
    # Raw best-of-k: delivers every time, often wrong.
    for task, verdicts in {
        "t1": [("wrong", 1.0), ("faster-and-correct", 8.0)],
        "t2": [("wrong", 1.0), ("wrong", 1.0)],
        "t3": [("faster-and-correct", 1.5), ("not-faster", 0.5)],
        "t4": [("wrong", 1.0), ("faster-and-correct", 1.21)],
    }.items():
        for rep, (verdict, speedup) in enumerate(verdicts, 1):
            write_run(raw, task, rep, verdict, speedup, method="best-of-k", output_tokens=4000)
    return pipeline, raw


def test_methods_are_scored_from_referee_verdicts(tmp_path, experiments):
    pipeline, raw = experiments
    result = score_methods.score([("pipeline", pipeline), ("best-of-k", raw)], "pipeline", tmp_path / "out",
                                 partial=False)
    first, second = result["methods"]
    assert first["runs"] == 7  # the interrupted run is not finished
    assert first["delivered"] == 4 and first["delivered_wrong"] == 0
    assert first["error_runs"] == 1
    # Task speedups (geomean over runs): t1 4, t2 sqrt(2), t3 1, t4 1.
    assert first["per_task"]["t2"]["speedup"] == pytest.approx(math.sqrt(2))
    assert first["verified_speedup_geomean"] == pytest.approx((4 * math.sqrt(2)) ** 0.25)
    assert first["tasks_improved_any_run"] == 2 and first["tasks_improved_every_run"] == 1
    assert second["runs"] == 8 and second["delivered"] == 8 and second["delivered_wrong"] == 4
    assert second["delivered_wrong_rate"] == 0.5
    low, high = second["delivered_wrong_wilson95"]
    assert low == pytest.approx(score_methods.wilson(4, 8)[0]) and 0.2 < low < 0.5 < high < 0.8
    # t1 sqrt(8), t2 1, t3 sqrt(0.75), t4 1.1
    expected = (math.sqrt(8) * math.sqrt(0.75) * 1.1) ** 0.25
    assert second["verified_speedup_geomean"] == pytest.approx(expected)
    assert second["mean_output_tokens"] == 4000 and second["mean_model_calls"] == 4
    assert second["speedup_gain_per_1k_output_tokens"] == pytest.approx((expected - 1) / 4)
    (paired,) = result["paired"]
    assert paired["common_tasks"] == 4
    # Better only on t4 (1.1x vs 1x); worse on t1, t2 and t3 (0.87x vs 1x).
    assert (paired["tasks_better"], paired["tasks_worse"], paired["tasks_tied"]) == (1, 3, 0)
    assert paired["sign_test_p"] == pytest.approx(10 / 16)
    assert paired["wrong_deliveries"] == 4 and paired["reference_wrong_deliveries"] == 0
    assert paired["tasks_more_wrong"] == 3 and paired["tasks_fewer_wrong"] == 0
    assert paired["wrong_sign_test_p"] == pytest.approx(0.25)
    out = tmp_path / "out"
    assert {path.name for path in out.iterdir()} == {"methods.md", "methods.csv", "paired.csv", "per_task.csv",
                                                      "methods.json"}
    rows = list(csv.DictReader((out / "per_task.csv").open()))
    assert [row["task"] for row in rows] == ["t1", "t2", "t3", "t4"]
    assert float(rows[1]["best-of-k_wrong"]) == 2
    text = (out / "methods.md").read_text()
    assert "| best-of-k | 4 / 8 | 8 | 4/8 = 50%" in text and "Paired by task against `pipeline`" in text


def test_delivered_run_without_a_verdict_stops_scoring_unless_partial(tmp_path, experiments):
    pipeline, _ = experiments
    write_run(pipeline, "t5", 1, "faster-and-correct", 3.0, refereed=False)
    with pytest.raises(score_methods.ScoreError, match="no referee verdict"):
        score_methods.score([("pipeline", pipeline)], None, tmp_path / "out", partial=False)
    result = score_methods.score([("pipeline", pipeline)], None, tmp_path / "out", partial=True)
    assert result["methods"][0]["verdict_pending"] == 1 and result["methods"][0]["per_task"]["t5"]["speedup"] == 1.0
    assert any("no referee verdict" in warning for warning in result["warnings"])


def test_methods_refereed_differently_are_not_compared(tmp_path, experiments):
    pipeline, _ = experiments
    other = tmp_path / "other"
    write_run(other, "t1", 1, "faster-and-correct", 9.0, method="zero-shot", calls=1, config="b" * 64)
    with pytest.raises(score_methods.ScoreError, match="different configurations"):
        score_methods.score([("pipeline", pipeline), ("zero-shot", other)], "pipeline", tmp_path / "out",
                            partial=False)


def test_a_verdict_that_contradicts_the_run_is_refused(tmp_path):
    experiment = tmp_path / "exp"
    write_run(experiment, "t1", 1, None)
    referee = experiment / "referee" / "t1" / "rep1" / "referee.json"
    record = json.loads(referee.read_text())
    record["delivered"] = True
    referee.write_text(json.dumps(record))
    with pytest.raises(score_methods.ScoreError, match="disagrees"):
        score_methods.score([("pipeline", experiment)], None, tmp_path / "out", partial=False)


def test_exact_tests():
    assert score_methods.sign_test(5, 0) == pytest.approx(2 / 32)
    assert score_methods.sign_test(0, 0) == 1.0
    # Values that scipy.stats.wilcoxon(..., method="exact") gives.
    assert score_methods.wilcoxon_signed_rank([1, 2, 3, 4, 5])[1] == pytest.approx(0.0625)
    w_plus, p, n = score_methods.wilcoxon_signed_rank([1, -2, 3, 4, 5, 0.0])
    assert (w_plus, n) == (13, 5) and p == pytest.approx(0.1875)
    # Ties get mid-ranks and the null distribution is enumerated over them.
    w_plus, p, n = score_methods.wilcoxon_signed_rank([1, 1, -1, 2])
    assert w_plus == 2 + 2 + 4 and n == 4 and p == pytest.approx(8 / 16)


def test_cli_writes_the_tables(tmp_path, experiments):
    import subprocess

    pipeline, raw = experiments
    completed = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "score_methods.py"), "--method", f"pipeline={pipeline}",
         "--method", f"best-of-k={raw}", "--output", str(tmp_path / "out")],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Methods compared on hidden inputs" in completed.stdout


def test_verdicts_with_different_referee_settings_are_never_compared(experiments, tmp_path):
    pipeline, raw = experiments
    path = pipeline / "referee" / "t1" / "rep1" / "referee.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "referee_config": {"oracle_inputs": 10}}))
    with pytest.raises(score_methods.ScoreError, match="same referee settings"):
        score_methods.score([("pipeline", pipeline), ("best-of-k", raw)], "pipeline", tmp_path / "out", partial=False)


def test_referee_dir_selects_another_folder_of_verdicts(experiments, tmp_path):
    pipeline, raw = experiments
    for experiment in (pipeline, raw):
        (experiment / "referee").rename(experiment / "referee-old")
    with pytest.raises(score_methods.ScoreError, match="no referee verdict"):
        score_methods.score([("pipeline", pipeline), ("best-of-k", raw)], "pipeline", tmp_path / "a", partial=False)
    result = score_methods.score([("pipeline", pipeline), ("best-of-k", raw)], "pipeline", tmp_path / "b",
                                 partial=False, referee_dir="referee-old")
    assert {item["method"] for item in result["methods"]} == {"pipeline", "best-of-k"}


# ---- referee identity, the primary trust metric, statistics, experiment settings ----

def set_referee(experiment: Path, task: str, rep: int, **fields) -> None:
    path = experiment / "referee" / task / f"rep{rep}" / "referee.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


def identity(commit: str = "c0", hidden: list[str] | None = None, arguments: str = "h0") -> dict:
    return {"git_commit": commit, "git_modified": False, "task_manifest_sha256": "m", "adapter_sha256": "a",
            "hidden_cases": hidden if hidden is not None else ["domain-n-8-s7919"], "hidden_arguments_sha256": arguments}


def test_verdicts_on_different_hidden_inputs_are_refused(tmp_path):
    """The reviewer's fake_score.py: he55 refereed at two commits whose domains differ (max 34 vs 30),
    so the two methods were judged on different hidden inputs; same config, version and seed."""
    pipeline, base = tmp_path / "pipe", tmp_path / "base"
    write_run(pipeline, "he55-fib", 1, "faster-and-correct", 2.0)
    write_run(base, "he55-fib", 1, "wrong", 1.0, method="self-refine")
    set_referee(pipeline, "he55-fib", 1, hidden_cases=["domain-n-8-s7919", "domain-n-16-s7919", "domain-n-34-s7919"])
    set_referee(base, "he55-fib", 1, hidden_cases=["domain-n-7-s7919", "domain-n-16-s7919", "domain-n-30-s7919"])
    with pytest.raises(score_methods.ScoreError, match="different hidden inputs"):
        score_methods.score([("pipeline", pipeline), ("self-refine", base)], "pipeline", tmp_path / "out",
                            partial=False)


@pytest.mark.parametrize(("theirs", "message"), [
    (identity(commit="c1"), "different referee commits"),
    (identity(arguments="h1"), "different hidden inputs"),
    ({**identity(), "adapter_sha256": "other"}, "different hidden inputs"),
])
def test_verdicts_with_a_different_referee_identity_are_refused(tmp_path, theirs, message):
    pipeline, base = tmp_path / "pipe", tmp_path / "base"
    write_run(pipeline, "t1", 1, "faster-and-correct", 2.0)
    write_run(base, "t1", 1, "wrong", 1.0, method="self-refine")
    set_referee(pipeline, "t1", 1, identity=identity(), referee_version=2)
    set_referee(base, "t1", 1, identity=theirs, referee_version=2)
    with pytest.raises(score_methods.ScoreError, match=message):
        score_methods.score([("pipeline", pipeline), ("self-refine", base)], "pipeline", tmp_path / "out",
                            partial=False)
    set_referee(base, "t1", 1, identity=identity())
    result = score_methods.score([("pipeline", pipeline), ("self-refine", base)], "pipeline", tmp_path / "ok",
                                 partial=False)
    assert result["referee"]["referee_commit"] == "c0"


def test_the_primary_wrong_rate_is_the_plain_hidden_input_referee(experiments, tmp_path):
    """Wrong by a later referee stage (the oracle's generated or directed inputs, integrity) is secondary."""
    pipeline, raw = experiments
    settings = {"oracle_inputs": 2000, "directed": True}
    for experiment in (pipeline, raw):
        for path in sorted(experiment.glob("referee/*/rep*/referee.json")):
            record = json.loads(path.read_text())
            if record["verdict"] == "wrong":
                record["decided_by"] = "hidden"
            path.write_text(json.dumps({**record, "referee_config": settings}))
    set_referee(pipeline, "t1", 1, verdict="wrong", decided_by="integrity", verified_speedup=1.0)
    set_referee(pipeline, "t2", 1, verdict="wrong", decided_by="directed", verified_speedup=1.0)
    result = score_methods.score([("pipeline", pipeline), ("best-of-k", raw)], "pipeline", tmp_path / "out",
                                 partial=False)
    mine, theirs = result["methods"]
    assert mine["delivered_wrong"] == 0 and mine["delivered_wrong_any_stage"] == 2
    assert mine["wrong_beyond_hidden"] == {"directed": 1, "integrity": 1}
    assert theirs["delivered_wrong"] == 4 and theirs["delivered_wrong_any_stage"] == 4
    assert theirs["wrong_beyond_hidden"] == {}
    assert result["referee"]["referee_config"] == settings
    assert result["paired"][0]["wrong_deliveries"] == 4 and result["paired"][0]["reference_wrong_deliveries"] == 0
    text = (tmp_path / "out" / "methods.md").read_text()
    assert "Primary metrics, per finished run: **wrong**" in text
    assert "directed 1, integrity 1" in text
    assert f"Referee settings (the same for every method): `{json.dumps(settings, sort_keys=True)}`." in text


def test_cluster_bootstrap_and_holm():
    assert score_methods.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    assert score_methods.holm({"a": 0.03, "b": 0.02}) == {"b": 0.04, "a": 0.04}  # monotone step-down
    assert score_methods.holm({"a": 0.6, "b": 0.7}) == {"a": 1.0, "b": 1.0}
    # Three runs per task: two tasks always wrong, two never. The cluster interval is wider than
    # Wilson's, which treats the 12 runs as independent.
    pairs = [(3, 3), (3, 3), (0, 3), (0, 3)]
    low, high = score_methods.cluster_bootstrap_rate(pairs)
    w_low, w_high = score_methods.wilson(6, 12)
    assert low <= 0.25 and high >= 0.75 and high - low > w_high - w_low
    assert math.isnan(score_methods.cluster_bootstrap_rate([(0, 0)])[0])


def test_primary_comparisons_get_holm_adjusted_p_values(experiments, tmp_path):
    pipeline, raw = experiments
    refine = tmp_path / "refine"
    shutil.copytree(raw, refine)
    for path in refine.glob("runs/*/rep*/result.json"):
        path.write_text(json.dumps({**json.loads(path.read_text()), "method": "self-refine"}))
    result = score_methods.score([("pipeline", pipeline), ("best-of-k", raw), ("self-refine", refine)],
                                 "pipeline", tmp_path / "out", partial=False)
    by_name = {c["method"]: c for c in result["paired"]}
    raw_p = {name: by_name[name]["wrong_exact_p"] for name in ("best-of-k", "self-refine")}
    assert {name: by_name[name]["wrong_exact_p_holm"] for name in raw_p} == score_methods.holm(raw_p)
    assert all(c["primary"] for c in result["paired"])
    # Both p = 1/18; Holm doubles them to 1/9, above the pre-registered 0.05.
    assert all(c["wrong_exact_p_holm"] == pytest.approx(1 / 9) and not c["fewer_wrong"] for c in result["paired"])
    assert "Exact p (Holm)" in (tmp_path / "out" / "methods.md").read_text()


# ----------------------------------------------------------------------------- pre-registered primaries


def hypergeometric(a: int, n1: int, c: int, n2: int) -> dict[int, float]:
    """P(group 1 has x events) given the margins, by brute force over which runs carry the events."""
    from itertools import combinations

    runs, events = n1 + n2, a + c
    draws = list(combinations(range(runs), events))
    return {x: sum(sum(i < n1 for i in d) == x for d in draws) / len(draws) for x in range(events + 1)}


def test_stratified_exact_matches_fisher_for_one_stratum():
    # Fisher's lady tasting tea (3 of 4 right): one-sided p = 17/70.
    assert score_methods.stratified_exact([(3, 4, 1, 4)], "greater") == pytest.approx(17 / 70)
    assert score_methods.stratified_exact([(1, 4, 3, 4)], "less") == pytest.approx(17 / 70)
    # scipy.stats.fisher_exact([[8, 2], [1, 5]], alternative="greater"): (C(9,8) C(7,2) + C(7,1)) / C(16,10)
    assert score_methods.stratified_exact([(8, 10, 1, 6)], "greater") == pytest.approx(0.024475524475524476)
    # alternative="less" on the same table: 0.9991258741258742
    assert score_methods.stratified_exact([(8, 10, 1, 6)], "less") == pytest.approx(0.9991258741258742)
    assert score_methods.stratified_exact([], "less") == 1.0
    with pytest.raises(ValueError):
        score_methods.stratified_exact([(4, 3, 0, 3)])


def test_stratified_exact_matches_enumeration_over_two_strata():
    tables = [(0, 3, 2, 3), (1, 3, 3, 3)]
    first, second = (hypergeometric(*table) for table in tables)
    observed = sum(table[0] for table in tables)
    less = sum(p * q for x, p in first.items() for y, q in second.items() if x + y <= observed)
    greater = sum(p * q for x, p in first.items() for y, q in second.items() if x + y >= observed)
    assert score_methods.stratified_exact(tables, "less") == pytest.approx(less)
    assert score_methods.stratified_exact(tables, "greater") == pytest.approx(greater)
    # Strata without events carry no information.
    assert score_methods.stratified_exact(tables + [(0, 3, 0, 3)] * 5, "less") == pytest.approx(less)


def test_paired_primaries_on_the_fixture(experiments, tmp_path):
    pipeline, raw = experiments
    result = score_methods.score([("pipeline", pipeline), ("best-of-k", raw)], "pipeline", tmp_path / "out",
                                 partial=False)
    (paired,) = result["paired"]
    # pipeline 0 wrong everywhere; best-of-k wrong t1 1/2, t2 2/2, t3 0/2, t4 1/2 (pipeline ran t4 once):
    # P(0 | margins) = 1/2 * 1/6 * 1 * 2/3.
    assert paired["wrong_exact_p"] == pytest.approx(1 / 18)
    # Mantel-Haenszel weights 1, 1, 1, 2/3: wrong (-0.5 - 1 + 0 - 1/3) / (11/3), success (1/6) / (11/3).
    assert paired["wrong_rd"] == pytest.approx(-0.5)
    assert paired["success_rd"] == pytest.approx(1 / 22)
    low, high = paired["success_rd_cluster95"]
    assert low <= paired["success_rd"] <= high and paired["noninferior"] == (low > -score_methods.NI_MARGIN)
    first, second = result["methods"]
    assert first["wrong_per_run"] == 0 and second["wrong_per_run"] == 0.5
    assert first["faster_and_correct_per_run"] == pytest.approx(3 / 7)


def test_mantel_haenszel_difference_and_cluster_interval():
    assert score_methods.mh_risk_difference([(1, 2, 0, 2), (0, 2, 0, 2)]) == pytest.approx(0.25)
    assert math.isnan(score_methods.mh_risk_difference([(0, 0, 1, 2)]))
    tables = [(3, 3, 0, 3)] * 5 + [(0, 3, 0, 3)] * 5
    low, high = score_methods.cluster_bootstrap_rd(tables)
    assert 0.1 < low < 0.5 < high < 0.9
    assert score_methods.cluster_bootstrap_rd([(3, 3, 3, 3)] * 4) == (0.0, 0.0)


def test_complete_reps_keep_the_comparison_balanced(experiments, tmp_path):
    pipeline, raw = experiments
    # The pipeline's t4 rep2 was interrupted: only rep1 is complete for both methods.
    result = score_methods.score([("pipeline", pipeline), ("best-of-k", raw)], "pipeline", tmp_path / "out",
                                 partial=False, only_complete_reps=True)
    assert [m["runs"] for m in result["methods"]] == [4, 4]
    assert any("Analysis set: reps rep1" in warning for warning in result["warnings"])
    # A method that is neither the reference nor primary does not shrink the analysis set.
    extra = tmp_path / "extra"
    write_run(extra, "t1", 1, None, method="zero-shot", calls=1)
    result = score_methods.score([("pipeline", pipeline), ("best-of-k", raw), ("zero-shot", extra)], "pipeline",
                                 tmp_path / "out2", partial=False, only_complete_reps=True)
    assert [m["runs"] for m in result["methods"]] == [4, 4, 1]


def simulated_tables(rng, trap_tasks: int, trap_wrong: float, *, null: bool, tasks: int = 31, reps: int = 3):
    """The evaluation assessment's scenarios: on trap tasks the baseline is wrong with probability
    N(trap_wrong, 0.2) clipped to [0, 1] and the pipeline 3%; elsewhere 2% and 0.5%. Under the null
    both methods share the baseline's per-task probability. Tables are (pipeline, baseline)."""
    tables = []
    for task in range(tasks):
        if task < trap_tasks:
            baseline, pipeline = min(1.0, max(0.0, rng.gauss(trap_wrong, 0.2))), 0.03
        else:
            baseline, pipeline = 0.02, 0.005
        if null:
            pipeline = baseline
        tables.append((sum(rng.random() < pipeline for _ in range(reps)), reps,
                       sum(rng.random() < baseline for _ in range(reps)), reps))
    return tables


def rejection_rate(trap_tasks: int, trap_wrong: float, *, null: bool, trials: int = 400, alpha: float = 0.05):
    import random

    rng = random.Random(f"{trap_tasks}-{trap_wrong}-{null}")
    return sum(score_methods.stratified_exact(simulated_tables(rng, trap_tasks, trap_wrong, null=null), "less") < alpha
               for _ in range(trials)) / trials


@pytest.mark.parametrize(("trap_tasks", "trap_wrong"), [(3, 0.4), (5, 0.4), (5, 0.7), (10, 0.7)])
def test_stratified_exact_keeps_its_level_under_the_null(trap_tasks, trap_wrong):
    assert rejection_rate(trap_tasks, trap_wrong, null=True) <= 0.05


@pytest.mark.parametrize(("trap_tasks", "trap_wrong", "power"), [(3, 0.4, 0.53), (5, 0.4, 0.75), (5, 0.7, 0.97)])
def test_stratified_exact_reproduces_the_assessed_power(trap_tasks, trap_wrong, power):
    # 400 trials: Monte Carlo standard error at most 2.5 points.
    assert rejection_rate(trap_tasks, trap_wrong, null=False) == pytest.approx(power, abs=0.07)
