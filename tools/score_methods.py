"""Score methods against each other from refereed runs: the pipeline versus vanilla-LLM baselines.

Usage (from the repository root, after tools/judge_runs.py --referee on every experiment):
    python tools/score_methods.py \\
        --method pipeline=runs/experiments/coffe-main \\
        --method coffe-generate=runs/experiments/baseline-coffe-generate \\
        --method zero-shot=runs/experiments/baseline-zero-shot \\
        --method best-of-k=runs/experiments/baseline-best-of-k \\
        --method self-refine=runs/experiments/baseline-self-refine \\
        --reference pipeline --output runs/experiments/method-comparison

Each experiment holds runs/<task>/rep<k>/result.json and referee/<task>/rep<k>/referee.json.
Writes methods.md, methods.csv, per_task.csv, paired.csv and methods.json. Standard library only.

Rules, so no method is flattered:
- Interrupted runs are not finished and are left out. Error and unchanged runs count as 1x.
- A delivered patch counts only by the referee's verdict on hidden inputs: wrong = 1x,
  faster-and-correct = its hidden speedup, not-faster = 1x (or its slowdown when the referee
  found it significantly slower). A delivered run without a referee verdict stops the tool
  (or, with --partial, counts as 1x and is reported as pending).
- Every referee verdict must come from the same referee configuration, version and hidden
  seed, and the same referee identity (src/llmopt/judge.py ``referee_identity``): one referee
  commit, and per task the same task manifest, adapter, hidden cases and digest of the hidden
  inputs' arguments. The tool refuses to compare otherwise (a referee re-run at another commit,
  or a task whose domain changed between methods, would judge methods on different inputs).
- PRIMARY metrics are per finished run. Trust: "wrong",
  by the plain hidden-input referee: the delivered patch fails the project's tests or differs from
  the original on a hidden input. Hidden inputs are held out by construction
  (src/llmopt/heldout.py). Usefulness: "faster and correct". Both get a cluster bootstrap over
  tasks (runs of one task are not independent). Wrong per delivered patch is the precision column
  (Wilson 95% interval). The referee's later stages (the behavior oracle's generated and
  directed inputs, the timed code's integrity) are SECONDARY: "wrong at any stage" adds their
  refutations, counted by stage. A failed-execution verdict (a timeout or resource limit on an
  input observed alone) counts 1x and is reported separately, never as wrong.
- The primary comparisons (the reference against best-of-k and self-refine; --primary), on the
  tasks both ran, stratified by task (reference minus method): trust is a one-sided exact
  stratified test (stratified_exact) that the reference has fewer wrong runs, Holm-adjusted over
  the primary comparisons at ALPHA; usefulness is non-inferiority of the faster-and-correct rate,
  the 95% task-cluster bootstrap interval of the Mantel-Haenszel difference above -NI_MARGIN.
  --complete-reps scores only reps the reference and the primary methods finished on every task.
- Descriptive only: a task's speedup is the geometric mean over its runs; a method's is the
  geometric mean over tasks, with a bootstrap 95% interval over tasks; the speedup ratio, sign
  tests and Wilcoxon test against the reference.

The referee's settings (src/llmopt/judge.py RefereeConfig: oracle inputs, directed inputs,
hash seeds, introspection) are covered by referee_config_sha256, so verdicts made with different
settings are never compared; methods.md lists them.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from typing import Any

VERDICTS = ("faster-and-correct", "not-faster", "wrong", "failed-execution", "none-delivered", "pending")
# Stages of the plain hidden-input referee: a wrong verdict decided by one of these is primary.
HIDDEN_STAGES = ("tests", "hidden")
PRIMARY = ("best-of-k", "self-refine")
# Primary comparisons (docs/methods.md): one-sided level of the trust test, Holm over the primary
# comparisons, and the non-inferiority margin of the per-run faster-and-correct rate.
ALPHA = 0.05
NI_MARGIN = 0.10


class ScoreError(Exception):
    pass


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def geomean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(v) for v in values)) if values else math.nan


def bootstrap_geomean(values: list[float], samples: int = 5000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    rng = random.Random(seed)
    stats = sorted(geomean(rng.choices(values, k=len(values))) for _ in range(samples))
    return stats[int(0.025 * samples)], stats[int(0.975 * samples) - 1]


def cluster_bootstrap_rate(pairs: list[tuple[int, int]], samples: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% interval of sum(k) / sum(n) when whole clusters (tasks: (k wrong, n delivered)) are
    resampled with replacement; resamples with no delivery are skipped."""
    pairs = [pair for pair in pairs if pair[1] > 0]
    if not pairs:
        return math.nan, math.nan
    rng = random.Random(seed)
    rates = []
    for _ in range(samples):
        chosen = rng.choices(pairs, k=len(pairs))
        total = sum(n for _, n in chosen)
        if total:
            rates.append(sum(k for k, _ in chosen) / total)
    rates.sort()
    return rates[int(0.025 * len(rates))], rates[int(0.975 * len(rates)) - 1]


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * value))
        adjusted[name] = running
    return adjusted


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial test of wins against losses (ties dropped), p = 1/2."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(wins, losses) + 1)) / (1 << n)
    return min(1.0, 2 * tail)


def wilcoxon_signed_rank(differences: list[float]) -> tuple[float, float, int]:
    """Exact two-sided Wilcoxon signed-rank test: (W+, p, n), zeros dropped, ties given mid-ranks.

    The null distribution is enumerated over all 2^n sign assignments of the observed (mid-)ranks,
    so the p-value is exact with ties too.
    """
    values = [d for d in differences if abs(d) > 1e-12]
    n = len(values)
    if n == 0:
        return 0.0, 1.0, 0
    order = sorted(range(n), key=lambda i: abs(values[i]))
    doubled = [0] * n  # twice the mid-rank, an integer
    position = 0
    while position < n:
        end = position
        while end + 1 < n and math.isclose(abs(values[order[end + 1]]), abs(values[order[position]]),
                                           rel_tol=1e-9, abs_tol=1e-12):
            end += 1
        for index in order[position:end + 1]:
            doubled[index] = position + end + 2  # (position+1 + end+1)
        position = end + 1
    observed = sum(rank for rank, value in zip(doubled, values) if value > 0)
    counts = {0: 1}
    for rank in doubled:
        updated: dict[int, int] = defaultdict(int)
        for total, ways in counts.items():
            updated[total] += ways
            updated[total + rank] += ways
        counts = updated
    all_ways = 2**n
    low = sum(ways for total, ways in counts.items() if total <= observed) / all_ways
    high = sum(ways for total, ways in counts.items() if total >= observed) / all_ways
    return observed / 2, min(1.0, 2 * min(low, high)), n


def stratified_exact(tables: list[tuple[int, int, int, int]], direction: str = "less") -> float:
    """One-sided exact conditional test over strata (tasks) of 2x2 tables ``(a, n1, c, n2)``:
    ``a`` events in ``n1`` runs of group 1 and ``c`` in ``n2`` runs of group 2.

    H0: within each stratum both groups share one event probability (which may differ between
    strata). Given a stratum's margins, ``a`` is hypergeometric; strata are independent, so the
    null distribution of the total of ``a`` is the convolution of the strata's hypergeometrics,
    computed exactly in integers. "less": group 1 has fewer events (p = P(total <= observed));
    "greater": more. With one stratum this is Fisher's exact test.
    """
    if direction not in ("less", "greater"):
        raise ValueError(f"direction must be 'less' or 'greater', not {direction!r}")
    ways: dict[int, int] = {0: 1}
    denominator, observed = 1, 0
    for a, n1, c, n2 in tables:
        if not (0 <= a <= n1 and 0 <= c <= n2):
            raise ValueError(f"invalid table {(a, n1, c, n2)}")
        events, runs = a + c, n1 + n2
        observed += a
        denominator *= comb(runs, n1)
        stratum = {x: comb(events, x) * comb(runs - events, n1 - x)
                   for x in range(max(0, events - n2), min(events, n1) + 1)}
        combined: dict[int, int] = defaultdict(int)
        for total, count in ways.items():
            for x, count_x in stratum.items():
                combined[total + x] += count * count_x
        ways = combined
    tail = sum(count for total, count in ways.items()
               if (total <= observed if direction == "less" else total >= observed))
    return min(1.0, tail / denominator)


def mh_risk_difference(tables: list[tuple[int, int, int, int]]) -> float:
    """Mantel-Haenszel risk difference over strata, group 1 minus group 2:
    sum(w * (a/n1 - c/n2)) / sum(w) with w = n1 * n2 / (n1 + n2)."""
    numerator = denominator = 0.0
    for a, n1, c, n2 in tables:
        if n1 and n2:
            weight = n1 * n2 / (n1 + n2)
            numerator += weight * (a / n1 - c / n2)
            denominator += weight
    return numerator / denominator if denominator else math.nan


def cluster_bootstrap_rd(tables: list[tuple[int, int, int, int]], samples: int = 5000,
                         seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of the Mantel-Haenszel risk difference, resampling whole strata (tasks)."""
    tables = [table for table in tables if table[1] and table[3]]
    if not tables:
        return math.nan, math.nan
    rng = random.Random(seed)
    values = sorted(mh_risk_difference(rng.choices(tables, k=len(tables))) for _ in range(samples))
    return values[int(0.025 * samples)], values[int(0.975 * samples) - 1]


def load_method(name: str, experiment: Path, *, partial: bool, referee_dir: str = "referee") -> dict[str, Any]:
    meta_file = experiment / "experiment.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    rows = []
    for path in sorted(experiment.glob("runs/*/rep*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        status = result.get("status")
        if status == "interrupted":
            continue
        task, rep = path.parent.parent.name, path.parent.name
        delivered = status == "improved"
        referee_file = experiment / referee_dir / task / rep / "referee.json"
        referee = json.loads(referee_file.read_text(encoding="utf-8")) if referee_file.exists() else None
        if referee is not None and bool(referee["delivered"]) != delivered:
            raise ScoreError(f"{referee_file} disagrees with {path} about whether a patch was delivered.")
        if referee is None and delivered and not partial:
            raise ScoreError(f"{name}: {task}/{rep} delivered a patch that has no referee verdict yet "
                             f"(run tools/judge_runs.py --referee, or pass --partial).")
        verdict = referee["verdict"] if referee else ("pending" if delivered else "none-delivered")
        speedup = float(referee["verified_speedup"]) if referee else 1.0
        if not math.isfinite(speedup) or speedup <= 0:
            raise ScoreError(f"{referee_file}: invalid verified speedup {speedup}")
        candidates = result.get("candidates", [])
        decided_by = referee.get("decided_by") if referee else None
        rows.append({
            "method": name, "task": task, "rep": rep, "status": status, "delivered": delivered,
            "verdict": verdict, "verified_speedup": speedup,
            # Primary: wrong by the plain hidden-input referee (tests or hidden inputs). Verdicts
            # without decided_by (no v2 stage could decide them) are hidden-input verdicts.
            "hidden_wrong": verdict == "wrong" and (decided_by is None or decided_by in HIDDEN_STAGES),
            "decided_by": decided_by or "",
            "model_calls": int(result.get("model_calls", len(candidates))),
            "input_tokens": int(result.get("input_tokens_known", 0)),
            "output_tokens": int(result.get("output_tokens_known", 0)),
            "token_usage_complete": bool(result.get("token_usage_complete", False)),
            "elapsed_seconds": float(result.get("elapsed_seconds", 0.0)),
            "_referee": referee,
        })
    if not rows:
        raise ScoreError(f"{name}: no finished runs under {experiment}/runs")
    return {"name": name, "experiment": str(experiment), "meta": meta, "rows": rows}


def complete_reps(methods: list[dict[str, Any]], names: tuple[str, ...]) -> list[str]:
    """Reps that the named methods each finished on every task any of them ran: the pre-registered
    analysis set (docs/methods.md), so a cut-off cannot leave the comparison unbalanced."""
    chosen = [method for method in methods if method["name"] in names]
    tasks = {row["task"] for method in chosen for row in method["rows"]}
    reps: set[str] | None = None
    for method in chosen:
        finished: dict[str, set[str]] = defaultdict(set)
        for row in method["rows"]:
            finished[row["rep"]].add(row["task"])
        full = {rep for rep, seen in finished.items() if seen == tasks}
        reps = full if reps is None else reps & full
    return sorted(reps or ())


def _hidden_identity(referee: dict[str, Any]) -> tuple[Any, ...] | None:
    """What a delivered verdict's hidden check ran on, for one task (None: no hidden check ran)."""
    identity = referee.get("identity")
    if identity is None:
        # Older referee.json: the hidden cases are all there is to compare.
        names = referee.get("hidden_cases") or []
        return (None, None, tuple(names), None) if names and referee.get("delivered") else None
    if identity.get("hidden_cases") is None:
        return None
    return (identity.get("task_manifest_sha256"), identity.get("adapter_sha256"),
            tuple(identity.get("hidden_cases") or []), identity.get("hidden_arguments_sha256"))


def check_identities(methods: list[dict[str, Any]]) -> None:
    """Refuse verdicts made by different referee commits, or on different hidden inputs for one task."""
    commits = {(row["_referee"]["identity"].get("git_commit"), row["_referee"]["identity"].get("git_modified"))
               for method in methods for row in method["rows"]
               if row["_referee"] is not None and row["_referee"].get("identity")}
    if len(commits) > 1:
        raise ScoreError(f"Runs were refereed by different referee commits: {sorted(map(str, commits))}. "
                         "Referee every experiment with one checkout of the repository.")
    per_task: dict[str, dict[tuple[Any, ...], list[str]]] = defaultdict(lambda: defaultdict(list))
    for method in methods:
        for row in method["rows"]:
            if row["_referee"] is None:
                continue
            identity = _hidden_identity(row["_referee"])
            if identity is not None:
                per_task[row["task"]][identity].append(f"{method['name']}/{row['rep']}")
    for task, seen in sorted(per_task.items()):
        if len(seen) > 1:
            detail = "; ".join(f"{', '.join(runs[:3])}: hidden {list(identity[2])[:4]}"
                               for identity, runs in seen.items())
            raise ScoreError(f"{task}: the referee judged runs on different hidden inputs, task or adapter "
                             f"versions ({detail}). Referee every method's runs of a task against the same task "
                             "files with the same referee.")


def referee_identity(methods: list[dict[str, Any]]) -> dict[str, Any]:
    check_identities(methods)
    identities = {
        (row["_referee"]["referee_config_sha256"], row["_referee"]["referee_version"], row["_referee"]["hidden_seed"],
         json.dumps(row["_referee"].get("referee_config"), sort_keys=True))
        for method in methods for row in method["rows"] if row["_referee"] is not None
    }
    if len(identities) > 1:
        raise ScoreError(f"Runs were refereed with different configurations, versions or seeds: {sorted(identities)}. "
                         "Referee every experiment with the same configuration (configs/local-model.toml) "
                         "and the same referee settings.")
    commits = {row["_referee"]["identity"].get("git_commit") for method in methods for row in method["rows"]
               if row["_referee"] is not None and row["_referee"].get("identity")}
    commit = next(iter(commits)) if commits else None
    if not identities:
        return {"referee_config_sha256": None, "referee_version": None, "hidden_seed": None, "referee_config": None,
                "referee_commit": commit}
    config, version, seed, settings = identities.pop()
    return {"referee_config_sha256": config, "referee_version": version, "hidden_seed": seed,
            "referee_config": json.loads(settings), "referee_commit": commit}


def per_task(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    tasks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(row)
    return {
        task: {
            "runs": len(runs),
            "delivered": sum(r["delivered"] for r in runs),
            # Primary: the plain hidden-input referee's wrong deliveries.
            "wrong": sum(r["hidden_wrong"] for r in runs),
            "wrong_any_stage": sum(r["verdict"] == "wrong" for r in runs),
            "faster_and_correct": sum(r["verdict"] == "faster-and-correct" for r in runs),
            "speedup": geomean([r["verified_speedup"] for r in runs]),
        }
        for task, runs in sorted(tasks.items())
    }


def summarize(method: dict[str, Any]) -> dict[str, Any]:
    rows = method["rows"]
    tasks = per_task(rows)
    speeds = [item["speedup"] for item in tasks.values()]
    g = geomean(speeds)
    low, high = bootstrap_geomean(speeds)
    delivered = sum(r["delivered"] for r in rows)
    wrong = sum(r["hidden_wrong"] for r in rows)
    wrong_any = sum(r["verdict"] == "wrong" for r in rows)
    success = sum(r["verdict"] == "faster-and-correct" for r in rows)
    n = len(rows)
    mean_output = statistics.fmean(r["output_tokens"] for r in rows)
    return {
        "method": method["name"], "experiment": method["experiment"],
        "model": method["meta"].get("model"), "commit": method["meta"].get("commit"),
        # "contract" for a baseline briefed with the behavior contract (B3 + contract ablation).
        "guidance": method["meta"].get("guidance"),
        # The run configuration's v2 engines (experiment.json "v2").
        "v2_settings": v2_label(method["meta"].get("v2")) if method["meta"].get("v2") else "",
        "tasks": len(tasks), "runs": n,
        "delivered": delivered, "delivered_rate": delivered / n,
        # Primary trust metric: wrong per run by the plain hidden-input referee (held-out inputs,
        # tests). Per delivered patch it is the precision column (wrong among what was delivered).
        "wrong_per_run": wrong / n,
        "wrong_per_run_cluster95": cluster_bootstrap_rate([(item["wrong"], item["runs"]) for item in tasks.values()]),
        # Primary usefulness metric: faster and correct per run.
        "faster_and_correct_per_run": success / n,
        "faster_and_correct_per_run_cluster95": cluster_bootstrap_rate(
            [(item["faster_and_correct"], item["runs"]) for item in tasks.values()]),
        "delivered_wrong": wrong,
        "delivered_wrong_rate": wrong / delivered if delivered else math.nan,
        "delivered_wrong_wilson95": wilson(wrong, delivered),
        "delivered_wrong_cluster95": cluster_bootstrap_rate([(item["wrong"], item["delivered"])
                                                             for item in tasks.values()]),
        # Secondary: wrong at any referee stage, and the wrong verdicts beyond the hidden inputs by
        # the stage that decided them (generated, directed, integrity).
        "delivered_wrong_any_stage": wrong_any,
        "delivered_wrong_any_stage_rate": wrong_any / delivered if delivered else math.nan,
        "wrong_beyond_hidden": dict(sorted(Counter(
            r["decided_by"] for r in rows if r["verdict"] == "wrong" and not r["hidden_wrong"]).items())),
        "failed_execution": sum(r["verdict"] == "failed-execution" for r in rows),
        **{f"verdict_{verdict.replace('-', '_')}": sum(r["verdict"] == verdict for r in rows) for verdict in VERDICTS},
        "error_runs": sum(r["status"] == "error" for r in rows),
        "verified_speedup_geomean": g, "verified_speedup_bootstrap95": (low, high),
        "tasks_improved_any_run": sum(item["faster_and_correct"] > 0 for item in tasks.values()),
        "tasks_improved_every_run": sum(item["faster_and_correct"] == item["runs"] for item in tasks.values()),
        "mean_model_calls": statistics.fmean(r["model_calls"] for r in rows),
        "mean_input_tokens": statistics.fmean(r["input_tokens"] for r in rows),
        "mean_output_tokens": mean_output,
        "mean_tokens": statistics.fmean(r["input_tokens"] + r["output_tokens"] for r in rows),
        "token_usage_complete": all(r["token_usage_complete"] for r in rows),
        "mean_wall_seconds": statistics.fmean(r["elapsed_seconds"] for r in rows),
        # Percentage points of verified speedup per 1,000 output tokens per run: (G - 1) / (tokens / 1000).
        "speedup_gain_per_1k_output_tokens": (g - 1) / (mean_output / 1000) if mean_output else math.nan,
        "_tasks": tasks,
    }


def paired(method: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """The reference against one method on their common tasks.

    Primary (pre-registered): per-run rates stratified by task, reference minus method. Trust:
    wrong per run, a one-sided exact stratified test that the reference delivers fewer wrong
    patches. Usefulness: faster-and-correct per run, non-inferior when the lower end of the 95%
    task-cluster bootstrap interval of the Mantel-Haenszel difference is above -NI_MARGIN.
    Descriptive: the speedup ratio and its bootstrap, the sign tests and the Wilcoxon test.
    """
    mine, theirs = method["_tasks"], reference["_tasks"]
    common = sorted(set(mine) & set(theirs))
    wrong = [(theirs[t]["wrong"], theirs[t]["runs"], mine[t]["wrong"], mine[t]["runs"]) for t in common]
    success = [(theirs[t]["faster_and_correct"], theirs[t]["runs"], mine[t]["faster_and_correct"], mine[t]["runs"])
               for t in common]
    success_low, success_high = cluster_bootstrap_rd(success)
    differences = [math.log(mine[t]["speedup"]) - math.log(theirs[t]["speedup"]) for t in common]
    wins = sum(d > 1e-12 for d in differences)
    losses = sum(d < -1e-12 for d in differences)
    w_plus, w_p, w_n = wilcoxon_signed_rank(differences)
    ratios = [math.exp(d) for d in differences]
    low, high = bootstrap_geomean(ratios)
    wrong_more = sum(mine[t]["wrong"] / mine[t]["runs"] > theirs[t]["wrong"] / theirs[t]["runs"] for t in common)
    wrong_fewer = sum(mine[t]["wrong"] / mine[t]["runs"] < theirs[t]["wrong"] / theirs[t]["runs"] for t in common)
    return {
        "method": method["method"], "reference": reference["method"], "common_tasks": len(common),
        "wrong_rd": mh_risk_difference(wrong), "wrong_rd_cluster95": cluster_bootstrap_rd(wrong),
        "wrong_exact_p": stratified_exact(wrong, "less"),
        "success_rd": mh_risk_difference(success), "success_rd_cluster95": (success_low, success_high),
        "noninferior": success_low > -NI_MARGIN,
        "speedup_ratio_geomean": geomean(ratios), "speedup_ratio_bootstrap95": (low, high),
        "tasks_better": wins, "tasks_worse": losses, "tasks_tied": len(common) - wins - losses,
        "sign_test_p": sign_test(wins, losses),
        "wilcoxon_w_plus": w_plus, "wilcoxon_n": w_n, "wilcoxon_p": w_p,
        "wrong_deliveries": sum(mine[t]["wrong"] for t in common),
        "reference_wrong_deliveries": sum(theirs[t]["wrong"] for t in common),
        "tasks_more_wrong": wrong_more, "tasks_fewer_wrong": wrong_fewer,
        "wrong_sign_test_p": sign_test(wrong_more, wrong_fewer),
    }


def v2_label(settings: dict[str, Any]) -> str:
    """Mirrors llmopt.config.v2_label (this tool is standard library only)."""
    parts = []
    if settings.get("guidance", "off") != "off":
        parts.append(f"guidance={settings['guidance']}")
    if settings.get("behavior_generated_inputs") or settings.get("behavior_directed"):
        parts.append(f"oracle={settings.get('behavior_generated_inputs', 0)}"
                     f"{'+directed' if settings.get('behavior_directed') else ''}")
    if settings.get("certificate", "off") != "off":
        parts.append(f"certificate={settings['certificate']}")
    if settings.get("bind_timed_outputs"):
        parts.append("binding")
    if settings.get("sequential"):
        parts.append("sequential")
    return ", ".join(parts) or "v1"


def adjust_primary(comparisons: list[dict[str, Any]], primary: tuple[str, ...]) -> None:
    """Holm-adjust the trust test's p-values over the primary comparisons present, and state each
    primary comparison's verdicts. Other comparisons get no adjusted value and no verdict."""
    chosen = [c for c in comparisons if c["method"] in primary]
    adjusted = holm({c["method"]: c["wrong_exact_p"] for c in chosen})
    for c in comparisons:
        c["primary"] = c["method"] in primary
        c["wrong_exact_p_holm"] = adjusted.get(c["method"], math.nan)
        c["fewer_wrong"] = c["primary"] and c["wrong_exact_p_holm"] < ALPHA


def fmt(value: float, digits: int = 2) -> str:
    return "–" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def rate_ci(k: int, n: int, interval: tuple[float, float]) -> str:
    if n == 0:
        return "–"
    low, high = interval
    return f"{k}/{n} = {k / n:.0%}" + ("" if math.isnan(low) else f" ({low:.0%}–{high:.0%})")


def signed(value: float, interval: tuple[float, float]) -> str:
    """A risk difference in percentage points with its interval."""
    if math.isnan(value):
        return "–"
    low, high = interval
    return f"{100 * value:+.1f} pp" + ("" if math.isnan(low) else f" ({100 * low:+.1f} to {100 * high:+.1f})")


def pct_ci(k: int, n: int) -> str:
    if n == 0:
        return "–"
    low, high = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} ({low:.0%}–{high:.0%})"


def markdown(summaries: list[dict[str, Any]], comparisons: list[dict[str, Any]], identity: dict[str, Any],
             reference: str, warnings: list[str]) -> str:
    out = [
        "# Methods compared on hidden inputs", "",
        f"One referee for every method: configuration `{str(identity['referee_config_sha256'])[:12]}`, "
        f"version {identity['referee_version']}, hidden seed {identity['hidden_seed']}. "
        "Verified speedup counts a run as 1× unless its delivered patch was correct on every hidden input "
        "and faster (paired-timing interval above 1); a significantly slower delivery counts as its slowdown.", "",
        *([f"Referee settings (the same for every method): `{json.dumps(identity['referee_config'], sort_keys=True)}`.", ""]
          if identity.get("referee_config") else []),
        *[f"**Warning:** {warning}" for warning in warnings], *([""] if warnings else []),
        "Primary metrics, per finished run: **wrong** (a delivered patch that fails a project test or differs "
        "from the original on a hidden input; hidden inputs are held out by construction, "
        "src/llmopt/heldout.py) and **faster and correct**, each with a 95% cluster bootstrap over tasks. "
        "Wrong per delivered patch is the precision column (Wilson 95%). The speedup geomean is descriptive.", "",
        "| Method | Tasks / runs | Delivered | Wrong per run (cluster 95%) | Faster and correct per run "
        "(cluster 95%) | Wrong per delivered patch, precision (Wilson 95%) | Verified speedup, geomean "
        "over tasks (95% CI) | Tasks improved (any / every run) | Calls / run | Tokens in / out per run | "
        "Wall min / run | Gain per 1k output tokens |",
        "| --- | --- | ---: | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: |",
    ]
    for s in summaries:
        low, high = s["verified_speedup_bootstrap95"]
        out.append(
            f"| {s['method']} | {s['tasks']} / {s['runs']} | {s['delivered']} | "
            f"{rate_ci(s['delivered_wrong'], s['runs'], s['wrong_per_run_cluster95'])} | "
            f"{rate_ci(s['verdict_faster_and_correct'], s['runs'], s['faster_and_correct_per_run_cluster95'])} | "
            f"{pct_ci(s['delivered_wrong'], s['delivered'])} | **{fmt(s['verified_speedup_geomean'])}×** "
            f"({fmt(low)}–{fmt(high)}) | {s['tasks_improved_any_run']} / {s['tasks_improved_every_run']} | "
            f"{fmt(s['mean_model_calls'], 1)} | {s['mean_input_tokens']:,.0f} / {s['mean_output_tokens']:,.0f}"
            f"{'' if s['token_usage_complete'] else ' (at least)'} | {s['mean_wall_seconds'] / 60:.1f} | "
            f"{fmt(100 * s['speedup_gain_per_1k_output_tokens'], 1)} pp |"
        )
    out += ["", "Referee verdicts per run (wrong = any referee stage; failed-execution = a timeout or resource "
                "limit on an input observed alone, counted 1x, not wrong):", "",
            "| Method | Faster and correct | Not faster | Wrong | Failed execution | None delivered | Pending | "
            "Error runs |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for s in summaries:
        out.append(f"| {s['method']} | {s['verdict_faster_and_correct']} | {s['verdict_not_faster']} | "
                   f"{s['verdict_wrong']} | {s['verdict_failed_execution']} | {s['verdict_none_delivered']} | "
                   f"{s['verdict_pending']} | {s['error_runs']} |")
    if any(s["wrong_beyond_hidden"] for s in summaries):
        out += ["", "Secondary (referee stages after the hidden inputs; not the primary metric):", "",
                "| Method | Wrong at any stage (rate) | Wrong beyond the hidden inputs, by stage |",
                "| --- | --- | --- |"]
        for s in summaries:
            stages = ", ".join(f"{stage} {count}" for stage, count in s["wrong_beyond_hidden"].items()) or "0"
            out.append(f"| {s['method']} | {pct_ci(s['delivered_wrong_any_stage'], s['delivered'])} | {stages} |")
    if comparisons:
        out += ["", f"## Paired by task against `{reference}`", "",
                f"Primary comparisons (docs/methods.md), `{reference}` minus the method, stratified by "
                "task (Mantel-Haenszel risk difference, 95% task-cluster bootstrap). **Trust:** wrong per run, "
                f"one-sided exact stratified test that `{reference}` delivers fewer wrong patches, Holm-adjusted over "
                f"the primary comparisons (marked *), at {ALPHA:g}. **Usefulness:** faster and correct per run, "
                f"non-inferior when the interval's lower end is above -{100 * NI_MARGIN:g} pp. The exact test is "
                "inference on these tasks; the cluster interval is the one that generalizes to other tasks.", "",
                "| Method | Common tasks | Wrong per run, difference (95% CI) | Exact p (Holm) | Fewer wrong | "
                "Faster and correct per run, difference (95% CI) | Non-inferior |",
                "| --- | ---: | --- | --- | --- | --- | --- |"]
        for c in comparisons:
            star = " *" if c.get("primary") else ""
            holm_p = f" ({fmt(c['wrong_exact_p_holm'], 3)})" if c.get("primary") else ""
            fewer = ("yes" if c["fewer_wrong"] else "no") if c.get("primary") else "–"
            out.append(
                f"| {c['method']}{star} | {c['common_tasks']} | {signed(c['wrong_rd'], c['wrong_rd_cluster95'])} | "
                f"{fmt(c['wrong_exact_p'], 3)}{holm_p} | {fewer} | "
                f"{signed(c['success_rd'], c['success_rd_cluster95'])} | {'yes' if c['noninferior'] else 'no'} |"
            )
        out += ["", "Descriptive (not tests of the claim): speedup ratio = this method's task speedup / the "
                    "reference's (geometric mean over common tasks, bootstrap 95%); two-sided sign test and exact "
                    "Wilcoxon signed-rank test on per-task log speedups; tasks with more or fewer wrong deliveries "
                    "per run than the reference, with a two-sided sign test.", "",
                "| Method | Speedup ratio (95% CI) | Better / worse / tied | Sign test p | Wilcoxon p | "
                "Wrong deliveries (vs reference) | Tasks with more / fewer wrong | Sign test p |",
                "| --- | --- | --- | ---: | ---: | --- | --- | ---: |"]
        for c in comparisons:
            low, high = c["speedup_ratio_bootstrap95"]
            out.append(
                f"| {c['method']} | {fmt(c['speedup_ratio_geomean'])}× ({fmt(low)}–{fmt(high)}) "
                f"| {c['tasks_better']} / {c['tasks_worse']} / {c['tasks_tied']} | {fmt(c['sign_test_p'], 3)} | "
                f"{fmt(c['wilcoxon_p'], 3)} | {c['wrong_deliveries']} (vs {c['reference_wrong_deliveries']}) | "
                f"{c['tasks_more_wrong']} / {c['tasks_fewer_wrong']} | {fmt(c['wrong_sign_test_p'], 3)} |"
            )
    out += ["", "## Experiments", "", "| Method | Experiment | Model | Commit | Guidance | v2 settings |",
            "| --- | --- | --- | --- | --- | --- |"]
    out += [f"| {s['method']} | `{s['experiment']}` | `{s['model'] or '?'}` | `{str(s['commit'] or '?')[:10]}` | "
            f"{s['guidance'] or '-'} | {s['v2_settings'] or '-'} |" for s in summaries]
    out += ["", "See docs/methods.md for what each method is and the threats to validity.", ""]
    return "\n".join(out)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = [key for key in rows[0] if not key.startswith("_")]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (list(value) if isinstance(value, tuple) else value) for key, value in row.items()
                             if not key.startswith("_")})


def score(specs: list[tuple[str, Path]], reference: str | None, output: Path, *, partial: bool,
          referee_dir: str = "referee", primary: tuple[str, ...] = PRIMARY,
          only_complete_reps: bool = False) -> dict[str, Any]:
    names = [name for name, _ in specs]
    if len(set(names)) != len(names):
        raise ScoreError("Method names must be unique.")
    if reference is not None and reference not in names:
        raise ScoreError(f"Reference {reference!r} is not one of the methods {names}.")
    methods = [load_method(name, path, partial=partial, referee_dir=referee_dir) for name, path in specs]
    identity = referee_identity(methods)
    warnings = []
    if only_complete_reps:
        analysed = tuple(name for name in names if name == reference or name in primary)
        reps = complete_reps(methods, analysed)
        if not reps:
            raise ScoreError(f"No rep is complete on every task for {', '.join(analysed)}.")
        for method in methods:
            method["rows"] = [row for row in method["rows"] if row["rep"] in reps]
            if not method["rows"]:
                raise ScoreError(f"{method['name']}: no finished run in the complete reps {reps}.")
        warnings.append(f"Analysis set: reps {', '.join(reps)}, complete on every task for {', '.join(analysed)} "
                        "(--complete-reps); later reps are left out.")
    models = {method["meta"].get("model") for method in methods}
    if len(models) > 1:
        warnings.append(f"The experiments used different models: {sorted(map(str, models))}.")
    task_sets = {method["name"]: {row["task"] for row in method["rows"]} for method in methods}
    if len({frozenset(tasks) for tasks in task_sets.values()}) > 1:
        warnings.append("The methods ran different task sets; paired tests use common tasks only.")
    pending = sum(row["verdict"] == "pending" for method in methods for row in method["rows"])
    if pending:
        warnings.append(f"{pending} delivered runs have no referee verdict yet and count as 1× (--partial).")
    summaries = [summarize(method) for method in methods]
    by_name = {summary["method"]: summary for summary in summaries}
    comparisons = [paired(summary, by_name[reference]) for summary in summaries
                   if reference is not None and summary["method"] != reference]
    adjust_primary(comparisons, primary)
    output.mkdir(parents=True, exist_ok=True)
    text = markdown(summaries, comparisons, identity, reference or "", warnings)
    (output / "methods.md").write_text(text, encoding="utf-8")
    write_csv(output / "methods.csv", summaries)
    write_csv(output / "paired.csv", comparisons)
    tasks = sorted(set().union(*task_sets.values()))
    per_task_rows = []
    for task in tasks:
        row: dict[str, Any] = {"task": task}
        for summary in summaries:
            item = summary["_tasks"].get(task)
            for key in ("speedup", "runs", "delivered", "wrong", "faster_and_correct"):
                row[f"{summary['method']}_{key}"] = "" if item is None else item[key]
        per_task_rows.append(row)
    write_csv(output / "per_task.csv", per_task_rows)
    result = {
        "referee": identity, "reference": reference, "warnings": warnings,
        "methods": [{key: value for key, value in s.items() if not key.startswith("_")} | {"per_task": s["_tasks"]}
                    for s in summaries],
        "paired": comparisons,
    }
    (output / "methods.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def method_spec(text: str) -> tuple[str, Path]:
    name, _, path = text.partition("=")
    if not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=EXPERIMENT_DIR")
    return name, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", type=method_spec, action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--reference", help="Method every other method is paired against (default: the first)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true",
                        help="Count delivered runs without a referee verdict as 1x instead of stopping")
    parser.add_argument("--referee-dir", default="referee",
                        help="Folder of referee verdicts (default: referee)")
    parser.add_argument("--primary", action="append", metavar="METHOD",
                        help=f"A primary comparison against the reference, Holm-adjusted (default: {', '.join(PRIMARY)})")
    parser.add_argument("--complete-reps", action="store_true",
                        help="Score only reps that the reference and the primary methods each finished on every "
                             "task (the pre-registered analysis set)")
    args = parser.parse_args()
    try:
        score(args.method, args.reference or args.method[0][0], args.output, partial=args.partial,
              referee_dir=args.referee_dir, primary=tuple(args.primary or PRIMARY),
              only_complete_reps=args.complete_reps)
    except ScoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print((args.output / "methods.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
