"""Simulate the meter's timing decision: false accepts and pairs used, sequential vs fixed.

Runs ``Evaluator.measure`` (validation phase, default Constraints: min_speedup 1.05) with a fake
worker whose timings depend only on (seed, case, call index, side), so the sequential and the
fixed design see identical pair data. Each repetition measures both ways; the output (one JSON
line) has the acceptance rate of each design, how often one accepts where the other does not,
and the ratio of bench calls (sequential / fixed).

Scenarios (``speedup`` is the candidate's true ratio; at 1.05 the null is exactly at the threshold):

- ``g03`` / ``g08``: log-normal noise, sigma 0.03 / 0.08, on both sides.
- ``stall``: g03 plus 5% of processes (either side) 1.5x slower.
- ``order``: g03 plus a 5% advantage for the second process of each pair.
- ``cstall``: the meter review's skewed null: 5% of the CANDIDATE's processes stall 3x; the
  typical ratio is set so the mean log-ratio equals log(speedup).
- ``ar``: the candidate's noise drifts (AR(1), rho 0.9, sd 0.04) on top of g03.

Example (the review's numbers came from 2,000 repetitions):

    TMPDIR=$(mktemp -d) python tools/simulate_timing_null.py --scenario cstall --cases 1 \\
        --pairs 20 --speedup 1.05 --reps 2000
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from llmopt.evaluator import Evaluator
from llmopt.models import BenchmarkConfig, Constraints, TaskSpec
from llmopt.storage import RunStore

SCENARIOS = ("g03", "g08", "stall", "order", "cstall", "ar")


def task(cases: int) -> TaskSpec:
    return TaskSpec.model_validate({
        "name": "simulated", "description": "fake timings",
        "project": {"root": ".", "include": ["x.py"], "editable": ["x.py"]},
        "checks": {"command": ["python", "-c", "pass"]},
        "workload": {"adapter": "workload.py",
                     "search": [{"name": f"s{i}", "params": {"n": i}} for i in range(cases)],
                     "validation": [{"name": f"case-{i}", "params": {"n": 100 + i}} for i in range(cases)]},
    })


class FakeWorker:
    def __init__(self, scenario: str, speedup: float, seed: int):
        self.scenario, self.speedup, self.seed = scenario, speedup, seed
        self.counts: dict[tuple[str, str], int] = {}
        self.positions: dict[str, int] = {}
        self.drift: dict[str, list[float]] = {}
        self.bench = 0

    def _drift(self, name: str) -> list[float]:
        if name not in self.drift:
            rng = random.Random(f"ar/{self.seed}/{name}")
            rho, sd = 0.9, 0.04
            value, series = rng.gauss(0, sd), []
            for _ in range(400):
                series.append(value)
                value = rho * value + math.sqrt(1 - rho * rho) * rng.gauss(0, sd)
            self.drift[name] = series
        return self.drift[name]

    def run(self, project: Path, action: str, payload: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        side = "o" if project.name == "original" else "c"
        if action == "memory":
            return {"peak_rss_bytes": 1_000_000}
        self.bench += 1
        name = payload["case"]["name"]
        index = self.counts.get((side, name), 0)
        self.counts[(side, name)] = index + 1
        position = self.positions.get(name, 0)
        self.positions[name] = position + 1
        rng = random.Random(f"{self.seed}/{name}/{index}/{side}")
        scenario, speedup = self.scenario, self.speedup
        sigma = 0.08 if scenario == "g08" else 0.03
        noise = math.exp(rng.gauss(0, sigma))
        typical = speedup * math.exp(0.05 * math.log(3)) if scenario == "cstall" else speedup
        seconds = (0.01 if side == "o" else 0.01 / typical) * noise
        if scenario == "stall" and rng.random() < 0.05:
            seconds *= 1.5
        if scenario == "cstall" and side == "c" and rng.random() < 0.05:
            seconds *= 3
        if scenario == "order" and position % 2 == 1:
            seconds *= 0.95
        if scenario == "ar" and side == "c":
            seconds *= math.exp(self._drift(name)[index])
        return {"seconds": seconds}


def measure(root: Path, scenario: str, cases: int, pairs: int, speedup: float, seed: int, sequential: bool,
            bootstrap: int) -> tuple[str, int, float]:
    for name in ("original", "candidate"):
        (root / name).mkdir(parents=True, exist_ok=True)
    spec = task(cases)
    worker = FakeWorker(scenario, speedup, seed)
    config = BenchmarkConfig(validation_pairs=pairs, memory_repeats=1, sequential=sequential,
                             bootstrap_samples=bootstrap)
    evaluation = Evaluator(worker, spec, config, RunStore(root / "run"), seed=seed).measure(
        root / "original", root / "candidate", spec.workload.validation, Constraints(),
        phase="validation", artifact_prefix="validation")
    return evaluation.verdict, worker.bench, evaluation.speedup.estimate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--cases", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--speedup", type=float, default=1.05)
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=5000)
    args = parser.parse_args()
    scratch = Path(tempfile.mkdtemp(prefix="llmopt-sim-"))
    accepted = {"sequential": 0, "fixed": 0, "sequential_only": 0, "fixed_only": 0}
    bench = {"sequential": 0, "fixed": 0}
    started = time.time()
    try:
        for rep in range(args.reps):
            verdicts = {}
            for design in ("sequential", "fixed"):
                root = scratch / f"{design}-{rep}"
                verdict, calls, _ = measure(root, args.scenario, args.cases, args.pairs, args.speedup,
                                            args.seed + rep, design == "sequential", args.bootstrap)
                shutil.rmtree(root)
                verdicts[design] = verdict == "pass"
                bench[design] += calls
                accepted[design] += verdicts[design]
            accepted["sequential_only"] += verdicts["sequential"] and not verdicts["fixed"]
            accepted["fixed_only"] += verdicts["fixed"] and not verdicts["sequential"]
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    print(json.dumps({
        "scenario": args.scenario, "cases": args.cases, "pairs": args.pairs, "speedup": args.speedup,
        "reps": args.reps, "accepted": accepted, "sequential_rate": accepted["sequential"] / args.reps,
        "fixed_rate": accepted["fixed"] / args.reps, "bench_ratio": bench["sequential"] / bench["fixed"],
        "seconds": round(time.time() - started, 1),
    }))


if __name__ == "__main__":
    main()
