"""Compare context builders on the same tasks, with everything else held fixed.

For each task and seed, runs the pipeline once per context builder (default: source,
hotspot, call_graph) using identical configuration, and writes one CSV row per run plus
a per-builder summary. Only ``search.context_builder`` differs between runs. Builders
are interleaved within each (task, seed) round and rotated between rounds, so drift in
host state or model behavior does not favor whichever builder happens to run first.

Failed runs stay in the table: a run that errored or was rejected counts as a 1.0x
delivered speedup, matching ``llmopt aggregate``. Nothing here changes how a run
behaves. It calls the same ``Optimizer`` the CLI does.

Examples:
  python tools/compare_builders.py examples/ordered_dedup/task.toml \\
      --config configs/demo.toml --backend local --allow-unsafe-local \\
      --seeds 1 2 3 --output runs/compare-demo
  python tools/compare_builders.py benchmarks/coffe/function/*/task.toml \\
      --config configs/local-model.toml --seeds 1 2 3 --output runs/compare-coffe

With a replay provider every builder sees the same canned proposals, so this only
checks that the pipeline runs under each builder. Use a live model for real results.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

DEFAULT_BUILDERS = ("source", "hotspot", "call_graph")
FIELDS = [
    "task", "builder", "seed", "round", "status", "accepted_candidate", "delivered_speedup",
    "validation_low", "validation_high", "attempts", "input_tokens", "output_tokens",
    "token_usage_complete", "elapsed_seconds", "estimated_usd", "run_dir",
]


def rotated(builders: Sequence[str], index: int) -> list[str]:
    """Builders in the order they run for round ``index`` (rotated so each leads in turn)."""
    shift = index % len(builders)
    return list(builders[shift:]) + list(builders[:shift])


def build_overrides(args: argparse.Namespace, builder: str, seed: int) -> dict[str, dict[str, Any]]:
    """The config overrides for one run. Everything but the builder and seed is shared."""
    overrides: dict[str, dict[str, Any]] = {
        "execution": {}, "search": {"context_builder": builder, "seed": seed}, "provider": {},
    }
    for name, group, key in [
        ("backend", "execution", "backend"), ("provider", "provider", "kind"),
        ("model", "provider", "model"), ("base_url", "provider", "base_url"),
        ("mode", "search", "mode"), ("candidates", "search", "max_candidates"),
    ]:
        if getattr(args, name) is not None:
            overrides[group][key] = getattr(args, name)
    if args.apptainer_image is not None:
        overrides["execution"]["apptainer_image"] = str(args.apptainer_image.resolve())
    if args.replay is not None:
        overrides["provider"].update(kind="replay", replay=str(args.replay.resolve()))
    return overrides


def row_from_result(
    task: str, builder: str, seed: int, round_index: int, run_dir: Path, result: Any,
) -> dict[str, Any]:
    """One CSV row. A run only delivers a speedup when it was accepted after fresh validation."""
    delivered, low, high = 1.0, "", ""
    if result.status == "improved" and result.validation:
        interval = result.validation.speedup
        delivered, low, high = interval.estimate, interval.low, interval.high
    return {
        "task": task, "builder": builder, "seed": seed, "round": round_index,
        "status": result.status, "accepted_candidate": result.accepted_candidate or "",
        "delivered_speedup": delivered, "validation_low": low, "validation_high": high,
        "attempts": len(result.candidates), "input_tokens": result.input_tokens_known,
        "output_tokens": result.output_tokens_known,
        "token_usage_complete": result.token_usage_complete,
        "elapsed_seconds": result.elapsed_seconds,
        "estimated_usd": result.estimated_usd if result.estimated_usd is not None else "",
        "run_dir": str(run_dir),
    }


def geometric_mean(values: Sequence[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def summarize(rows: Sequence[dict[str, Any]], builders: Sequence[str]) -> list[dict[str, Any]]:
    """Per-builder totals. Every row counts, including errors and rejections."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["builder"]].append(row)
    summary = []
    for builder in builders:
        runs = grouped.get(builder, [])
        if not runs:
            continue
        speedups = [float(row["delivered_speedup"]) for row in runs]
        errors = sum(1 for row in runs if row["status"] == "error")
        known_cost = [float(row["estimated_usd"]) for row in runs if row["estimated_usd"] != ""]
        summary.append({
            "builder": builder, "runs": len(runs),
            "improved": sum(1 for row in runs if row["status"] == "improved"),
            "errors": errors,
            "geomean_delivered_speedup": geometric_mean(speedups),
            "best_delivered_speedup": max(speedups),
            "input_tokens": sum(int(row["input_tokens"]) for row in runs),
            "output_tokens": sum(int(row["output_tokens"]) for row in runs),
            "all_token_counts_complete": all(row["token_usage_complete"] in (True, "True") for row in runs),
            "estimated_usd": sum(known_cost) if known_cost else None,
            "cost_estimated_for_all_runs": len(known_cost) == len(runs),
        })
    return summary


def render_table(summary: Sequence[dict[str, Any]]) -> str:
    lines = [
        "| Builder | Runs | Improved | Errors | Geomean speedup | Best | Input tokens | Output tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary:
        lines.append(
            f"| {item['builder']} | {item['runs']} | {item['improved']} | {item['errors']} "
            f"| {item['geomean_delivered_speedup']:.3f}x | {item['best_delivered_speedup']:.3f}x "
            f"| {item['input_tokens']:,} | {item['output_tokens']:,} |"
        )
    return "\n".join(lines)


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root.add_argument("tasks", nargs="+", type=Path, help="One or more task.toml files.")
    root.add_argument("--builders", nargs="+", default=list(DEFAULT_BUILDERS), metavar="BUILDER",
                      help="context builders to compare (default: source hotspot call_graph).")
    root.add_argument("--seeds", nargs="+", type=int, default=[1], help="one round of runs per seed.")
    root.add_argument("--config", type=Path)
    root.add_argument("--output", type=Path, required=True)
    root.add_argument("--backend", choices=["docker", "apptainer", "local"])
    root.add_argument("--allow-unsafe-local", action="store_true")
    root.add_argument("--apptainer-image", type=Path)
    root.add_argument("--provider", choices=["replay", "chat-completions"])
    root.add_argument("--replay", type=Path)
    root.add_argument("--model")
    root.add_argument("--base-url")
    root.add_argument("--mode", choices=["single", "independent", "feedback", "diverse"])
    root.add_argument("--candidates", type=int)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if len(set(args.builders)) != len(args.builders):
        print("error: --builders lists the same builder twice.", file=sys.stderr)
        return 2
    if args.backend == "local" and not args.allow_unsafe_local:
        print("error: --backend local also needs --allow-unsafe-local.", file=sys.stderr)
        return 2
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"error: {args.output} already exists; choose a new output directory.", file=sys.stderr)
        return 2

    # Imported here so --help works without the package installed.
    from llmopt.config import load_config, load_task
    from llmopt.errors import LLMOptError
    from llmopt.optimizer import Optimizer

    tasks = [(path, load_task(path)) for path in args.tasks]
    rows: list[dict[str, Any]] = []
    round_index = 0
    for seed in args.seeds:
        for path, task in tasks:
            for builder in rotated(args.builders, round_index):
                run_dir = args.output / f"{task.spec.name}-{builder}-seed{seed}"
                print(f"round {round_index + 1}: {task.spec.name} / {builder} / seed {seed}", flush=True)
                try:
                    config = load_config(args.config, build_overrides(args, builder, seed))
                    result = Optimizer(
                        task, config, run_dir, allow_unsafe_local=args.allow_unsafe_local,
                    ).run()
                except (LLMOptError, OSError, ValueError) as exc:
                    print(f"error: {task.spec.name} / {builder}: {exc}", file=sys.stderr)
                    rows.append({
                        "task": task.spec.name, "builder": builder, "seed": seed, "round": round_index,
                        "status": "error", "accepted_candidate": "", "delivered_speedup": 1.0,
                        "validation_low": "", "validation_high": "", "attempts": 0, "input_tokens": 0,
                        "output_tokens": 0, "token_usage_complete": False, "elapsed_seconds": 0.0,
                        "estimated_usd": "", "run_dir": str(run_dir),
                    })
                    continue
                rows.append(row_from_result(task.spec.name, builder, seed, round_index, run_dir, result))
            round_index += 1

    write_csv(args.output / "comparison.csv", rows)
    summary = summarize(rows, args.builders)
    (args.output / "comparison.json").write_text(
        json.dumps({"builders": args.builders, "seeds": args.seeds, "summary": summary},
                   indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print("\n" + render_table(summary))
    print(f"\n{args.output / 'comparison.csv'}\n{args.output / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
