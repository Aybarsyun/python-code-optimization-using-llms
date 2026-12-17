"""Judge finished runs on hidden inputs, for the evaluation's "poor changes" and "missed speedups".

Usage (from the repository root):
    python tools/judge_runs.py runs/experiments/coffe-main \\
        --suite benchmarks/coffe/function --config configs/local-model.toml \\
        --backend local --allow-unsafe-local

Expects <experiment>/runs/<task>/rep<k>/result.json and the task manifests at <suite>/<task>/task.toml.
Writes <experiment>/hidden/<task>/rep<k>/judgement.json; runs that already have one are
skipped, so the command can be repeated after an interruption. No model is called.

Use the same --suite and --config as the experiment, so the task code and acceptance limits
match. Every strategy should be judged on the same hidden inputs: they depend only on each
task's [workload.domain], which the strategy variants share with the original tasks.
See src/llmopt/judge.py for what is judged and how.

With --referee, the one referee for comparing methods (docs/methods.md) judges each run's
delivered patch instead, for pipeline and baseline experiments alike, and writes
<experiment>/referee/<task>/rep<k>/referee.json. Always pass the referee configuration,
configs/local-model.toml, whatever configuration the runs used:
    python tools/judge_runs.py runs/experiments/baseline-zero-shot --referee \\
        --suite benchmarks/coffe/function --config configs/local-model.toml \\
        --backend local --allow-unsafe-local
--shard K/N judges only every N-th run starting at the K-th (1-based), so N jobs with the same N
can judge one experiment in parallel without touching the same run.

The referee (src/llmopt/judge.py, one RefereeConfig for every method): the project's tests,
the behavior oracle on the hidden inputs and on generated and directed inputs (all reserved),
then timing on the hidden inputs and its integrity. Timing is content-keyed: a delivered patch
whose editable files were already timed with the same referee (another rep or another method)
reuses that record (``timing_from`` in referee.json) from --timing-cache, by default
<experiment>/../referee-timing, shared by the experiments of one directory. Correctness is
always checked again.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from llmopt.config import load_config, load_task
from llmopt.errors import LLMOptError
from llmopt.judge import judge_run, referee_run


def shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
        raise argparse.ArgumentTypeError("expected K/N with 1 <= K <= N, e.g. 2/4")
    return int(index), int(count)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--suite", type=Path, required=True, help="Directory of <task>/task.toml used by the runs")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backend", choices=["docker", "apptainer", "local"])
    parser.add_argument("--allow-unsafe-local", action="store_true")
    parser.add_argument("--tasks", nargs="*", help="Only these task directory names")
    parser.add_argument("--referee", action="store_true",
                        help="Referee delivered patches for a method comparison (referee/ instead of hidden/)")
    parser.add_argument("--shard", type=shard, default=(1, 1), metavar="K/N",
                        help="Judge only runs K, K+N, K+2N, ... of the sorted run list")
    parser.add_argument("--timing-cache", type=Path,
                        help="With --referee: timing records by task and delivered files "
                             "(default: <experiment>/../referee-timing)")
    parser.add_argument("--apptainer-image", help="Runner .sif for --backend apptainer")
    args = parser.parse_args()
    index, count = args.shard

    overrides: dict[str, dict[str, Any]] = {"execution": {}}
    if args.backend is not None:
        overrides["execution"]["backend"] = args.backend
    if args.apptainer_image is not None:
        overrides["execution"]["apptainer_image"] = args.apptainer_image
    timing_cache = args.timing_cache or args.experiment.resolve().parent / "referee-timing"
    config = load_config(args.config, overrides)
    results = sorted(args.experiment.glob("runs/*/rep*/result.json"))
    if not results:
        print(f"No runs/*/rep*/result.json under {args.experiment}", file=sys.stderr)
        return 1
    failures = 0
    for position, path in enumerate(results):
        if position % count != index - 1:
            continue
        run_dir = path.parent
        task_name, rep = run_dir.parent.name, run_dir.name
        if args.tasks and task_name not in args.tasks:
            continue
        if json.loads(path.read_text(encoding="utf-8")).get("status") == "interrupted":
            continue
        output = args.experiment / ("referee" if args.referee else "hidden") / task_name / rep
        done = output / ("referee.json" if args.referee else "judgement.json")
        if done.exists():
            continue
        if output.exists():
            # An earlier judgement was interrupted: keep its files aside and judge again.
            attempt = 1
            while output.with_name(f"{rep}.incomplete-{attempt}").exists():
                attempt += 1
            output.rename(output.with_name(f"{rep}.incomplete-{attempt}"))
        try:
            task = load_task(args.suite / task_name / "task.toml")
            if args.referee:
                verdict = referee_run(task, config, run_dir, output, allow_unsafe_local=args.allow_unsafe_local,
                                      timing_cache=timing_cache)
                decided = f", by {verdict.decided_by}" if verdict.decided_by else ""
                reused = f", timing from {verdict.timing_from}" if verdict.timing_from else ""
                print(f"{verdict.method:15s} {task_name}/{rep}: {verdict.verdict}{decided} "
                      f"({verdict.verified_speedup:.3f}x verified{reused})")
                continue
            judgement = judge_run(task, config, run_dir, output, allow_unsafe_local=args.allow_unsafe_local)
        except (LLMOptError, OSError, ValueError) as exc:
            failures += 1
            print(f"error   {task_name}/{rep}: {exc}", file=sys.stderr)
            continue
        flag = "POOR CHANGE ACCEPTED" if judgement.poor_change_accepted else (
            "MISSED SPEEDUP" if judgement.missed_speedup else "")
        print(f"{judgement.judged:13s} {task_name}/{rep}: {judgement.verdict or '-'} {flag}".rstrip())
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
