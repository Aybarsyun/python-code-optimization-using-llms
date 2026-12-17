"""Measure how often the harness reaches the wrong decision on known candidates.

Alternates two control fixtures from selftests/<example>/candidates.json, one run each
per round with a fresh seed, and reports with Wilson 95% intervals:
  false accepts  - the A/A control (identical code) exported as an improvement
  false rejects  - the positive control (a known large win) not exported, by cause

Fixtures always run in LOCAL workers with no sandbox, whatever backend the config
names. Only point this at hand-written fixtures, never at model output. Run nothing
else on the host while it measures. Example:
  python tools/calibrate_harness.py --runs 30 --config configs/demo.toml --output runs/calibration
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from llmopt.config import load_config, load_task
from llmopt.models import RunResult
from llmopt.optimizer import Optimizer
from llmopt.providers.replay import ReplayProvider

ROOT = Path(__file__).resolve().parents[1]
AA_CONTROL, POSITIVE_CONTROL = "comment-only", "valid-set-membership"


def wilson(events: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    centre = (events + z * z / 2) / (trials + z * z)
    margin = z * math.sqrt(events * (trials - events) / trials + z * z / 4) / (trials + z * z)
    return max(0.0, centre - margin), min(1.0, centre + margin)


def reasons(result: RunResult) -> list[str]:
    evaluations = [item.evaluation for item in result.candidates] + [result.validation]
    return [reason for item in evaluations if item for reason in item.reasons]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--example", default="ordered_dedup")
    parser.add_argument("--runs", type=int, default=30, help="runs per control (default 30)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "demo.toml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    manifest = ROOT / "selftests" / args.example / "candidates.json"
    if not manifest.is_file():
        parser.error(f"No self-test fixtures at {manifest}")
    fixtures = {item["name"]: item for item in json.loads(manifest.read_text(encoding="utf-8"))}
    missing = {AA_CONTROL, POSITIVE_CONTROL} - fixtures.keys()
    if missing:
        parser.error(f"{manifest} lacks control fixtures: {', '.join(sorted(missing))}")
    args.output.mkdir(parents=True, exist_ok=False)

    task = load_task(ROOT / "examples" / args.example / "task.toml")
    replays = {}
    for name in (AA_CONTROL, POSITIVE_CONTROL):
        replays[name] = args.output / f"{name}.replay.json"
        replays[name].write_text(json.dumps([fixtures[name]["proposal"]]), encoding="utf-8")
    host = {
        "started": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
        "python": sys.version, "cpu_count": os.cpu_count(),
        "load_average_start": os.getloadavg() if hasattr(os, "getloadavg") else None,
        "config": str(args.config), "runs_per_control": args.runs,
    }

    rows = []
    for index in range(args.runs):
        # Alternate controls (and their order) each round so drift in host state affects both equally.
        order = [AA_CONTROL, POSITIVE_CONTROL] if index % 2 == 0 else [POSITIVE_CONTROL, AA_CONTROL]
        for name in order:
            config = load_config(args.config, {
                "execution": {"backend": "local"},
                "search": {"mode": "single", "max_candidates": 1, "seed": 1000 + index},
            })
            run_dir = args.output / f"{name}-{index:03d}"
            result = Optimizer(
                task, config, run_dir, allow_unsafe_local=True, provider=ReplayProvider(replays[name]),
            ).run()
            candidate = result.candidates[0] if result.candidates else None
            search = candidate.evaluation if candidate else None
            rows.append({
                "fixture": name, "run": index, "status": result.status, "run_reason": result.reason,
                "candidate_status": candidate.status if candidate else "",
                "search_speedup": search.speedup.estimate if search else "",
                "search_low": search.speedup.low if search else "",
                "search_high": search.speedup.high if search else "",
                "validation_speedup": result.validation.speedup.estimate if result.validation else "",
                "reasons": " | ".join(reasons(result)),
            })
            if "environment" not in host and (run_dir / "worker-environment.json").is_file():
                host["environment"] = json.loads((run_dir / "worker-environment.json").read_text(encoding="utf-8"))
            print(f"round {index + 1}/{args.runs} {name}: {result.status}", flush=True)
    host["load_average_end"] = os.getloadavg() if hasattr(os, "getloadavg") else None

    with (args.output / "calibration.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {"host": host}
    for name, wrong in ((AA_CONTROL, "improved"), (POSITIVE_CONTROL, "unchanged")):
        runs = [row for row in rows if row["fixture"] == name]
        errors = [row for row in runs if row["status"] not in {"improved", "unchanged"}]
        decided = [row for row in runs if row not in errors]
        wrong_runs = [row for row in decided if row["status"] == wrong]
        bounds = wilson(len(wrong_runs), len(decided)) if decided else None
        causes = Counter(
            "timing noise only"
            if row["reasons"] and all("dispersion" in item for item in row["reasons"].split(" | "))
            else row["run_reason"] for row in wrong_runs
        )
        noisy_cases = Counter(
            item.split(":")[0] for row in wrong_runs for item in row["reasons"].split(" | ") if "dispersion" in item
        )
        summary[name] = {
            "wrong_outcome": wrong, "wrong": len(wrong_runs), "decided": len(decided), "errors": len(errors),
            "rate_wilson95": list(bounds) if bounds else None,
            "causes": dict(causes), "noisy_cases": dict(noisy_cases),
        }
        label = "false accepts" if name == AA_CONTROL else "false rejects"
        interval = f"95% CI {bounds[0]:.0%}-{bounds[1]:.0%}" if bounds else "95% CI unavailable"
        print(f"\n{name}: {label} {len(wrong_runs)}/{len(decided)} "
              f"({interval}), errors {len(errors)}")
        for cause, count in causes.most_common():
            print(f"  {count:3d} runs: {cause}")
        if noisy_cases:
            print("  noisy cases: " + ", ".join(f"{case} x{count}" for case, count in noisy_cases.most_common()))
    (args.output / "calibration.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"\n{args.output / 'calibration.csv'}\n{args.output / 'calibration.json'}")


if __name__ == "__main__":
    main()
