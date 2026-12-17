"""Mutation score of the behavior checks, without a model.

Every first-order mutant (src/llmopt/mutation.py) of each COFFE original goes through the
check layers in order, and the first layer that rejects it is recorded:

1. tests     the task's own tests (fail or time out);
2. declared  the oracle on the task's declared search + validation inputs;
3. generated the oracle on N generated inputs (search phase, seed 42);
4. directed  the oracle's directed inputs (thresholds, coverage size search, largest size).

A layer rejects a mutant when the oracle confirms a behavior difference ("different") or the
mutant crashes, times out or hits a resource limit on an input the original handles
(failed_execution). Both columns are reported separately.

Survivors of every layer are classified by a stronger, independent oracle: the judge's hidden
inputs (HIDDEN_SEED) plus every size from the smallest legal one up to DENSE_MAX in every kind,
three seeds each. A survivor it kills is a non-equivalent mutant the layers missed; one it
cannot kill is either listed as equivalent in the hand audit (tools/mutation_equivalent.json,
with a reason per mutant) or reported as unaudited and, conservatively, counted as
non-equivalent. The audit file maps task -> mutant id -> {"equivalent": bool, "reason": str};
"equivalent" means the same behavior on every input the task's declared cases and domain
generator can produce. A survivor audited as non-equivalent is "missed".

Usage:
    python tools/mutation_score.py --out runs/mutations [--tasks he43-pairs-sum-to-zero]
        [--generated 200] [--max-size N] [--jobs 2] [--resume]

Runs task and mutant code in local worker processes (unsafe local mode): use a disposable,
credential-free machine. Writes mutants.csv (one row per mutant), summary.json and survivors.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmopt.budget import Deadline
from llmopt.config import load_config, load_task
from llmopt.errors import ExecutionError
from llmopt.evaluator import Evaluator
from llmopt.execution import WorkerExecutor
from llmopt.judge import HIDDEN_SEED, REFEREE_ORACLE_KINDS, hidden_cases
from llmopt.models import WorkloadCase
from llmopt.mutation import mutants
from llmopt.oracle import BehaviorEvidence, BehaviorOracle, Cases, Directed, Generated
from llmopt.paths import snapshot_project
from llmopt.storage import RunStore

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "benchmarks" / "coffe" / "function"
AUDIT = ROOT / "tools" / "mutation_equivalent.json"
LAYERS = ("tests", "declared", "generated", "directed")
DENSE_MAX = 48


@dataclass
class LayerResult:
    layer: str
    rejected: bool
    kind: str  # tests | different | failed_execution | same | incomplete:<why>
    detail: str = ""
    seconds: float = 0.0


class LayerRunner:
    """The check layers for one task: the original once, then any number of candidate versions."""

    def __init__(self, task_dir: Path, scratch: Path, *, generated: int, directed_seconds: float,
                 timeout: float, budget_seconds: float = 1800.0, max_size: int | None = None) -> None:
        self.task = load_task(task_dir / "task.toml")
        spec = self.task.spec
        self.config = load_config(None, {"execution": {"backend": "local", "timeout_seconds": timeout}})
        self.store = RunStore(scratch)
        self.original = self.store.root / "original"
        snapshot_project(self.task.project, self.original, spec.project)
        adapter = self.store.root / "workload-adapter.py"
        adapter.write_bytes(self.task.adapter.read_bytes())
        self.executor = WorkerExecutor(
            self.config.execution, self.config.benchmark, self.store, adapter, spec.project.import_roots,
            Deadline(10**6), allow_unsafe_local=True,
        )
        self.evaluator = Evaluator(self.executor, spec, self.config.benchmark, self.store, 42)
        self.domain = spec.workload.domain
        self.generated, self.directed_seconds, self.timeout = generated, directed_seconds, timeout
        # max_size caps the GENERATED sizes only (BehaviorConfig.max_size); directed inputs and
        # the classifier ignore it.
        # Oracle-only kinds as in a v2 run (search) and in the referee of this REFEREE_VERSION.
        self.search = BehaviorOracle(self.evaluator, self.original, self.domain, phase="search", seed=42,
                                     budget_seconds=budget_seconds, max_size=max_size, oracle_kinds=True)
        self.referee = BehaviorOracle(self.evaluator, self.original, self.domain, phase="referee",
                                      seed=HIDDEN_SEED, budget_seconds=budget_seconds,
                                      oracle_kinds=REFEREE_ORACLE_KINDS)
        self.declared = Cases("declared", list(spec.workload.search) + list(spec.workload.validation))
        self.count = 0

    def candidate(self, files: dict[str, str]) -> Path:
        self.count += 1
        root = self.store.root / "versions" / f"{self.count:04d}"
        shutil.copytree(self.original, root, ignore=shutil.ignore_patterns("__pycache__"))
        for relative, content in files.items():
            (root / relative).write_text(content, encoding="utf-8")
        return root

    def tests(self, project: Path) -> LayerResult:
        started = time.monotonic()
        try:
            response = self.executor.run(project, "checks", {"command": self.task.spec.checks.command},
                                         timeout=min(self.timeout, self.task.spec.checks.timeout_seconds))
        except ExecutionError as exc:
            return LayerResult("tests", True, "tests", f"checks worker failed: {str(exc)[:200]}",
                               time.monotonic() - started)
        passed = bool(response.get("passed"))
        return LayerResult("tests", not passed, "tests" if not passed else "same", "",
                           time.monotonic() - started)

    @staticmethod
    def _verdict(layer: str, evidence: BehaviorEvidence) -> LayerResult:
        if evidence.verdict == "different":
            detail = evidence.counterexamples[0].readable if evidence.counterexamples else evidence.reason
            return LayerResult(layer, True, "different", detail[:300], evidence.seconds)
        if evidence.verdict == "incomplete" and evidence.incomplete_kind == "failed_execution":
            return LayerResult(layer, True, "failed_execution", evidence.reason[:300], evidence.seconds)
        if evidence.verdict == "incomplete":
            return LayerResult(layer, False, f"incomplete:{evidence.incomplete_kind}", evidence.reason[:300],
                               evidence.seconds)
        return LayerResult(layer, False, "same", "", evidence.seconds)

    def layer(self, name: str, project: Path) -> LayerResult:
        if name == "tests":
            return self.tests(project)
        if name == "declared":
            return self._verdict(name, self.search.compare(project, self.declared))
        if name == "generated":
            return self._verdict(name, self.search.compare(project, Generated(self.generated)))
        if name == "directed":
            return self._verdict(name, self.search.compare(project, Directed(self.directed_seconds)))
        raise ValueError(name)

    def classifier_cases(self) -> list[WorkloadCase]:
        """The judge's hidden inputs plus every small size in every kind (three seeds each)."""
        assert self.domain is not None
        cases = hidden_cases(self.domain, seed=HIDDEN_SEED)
        insensitive = set(self.referee.seed_insensitive_kinds())
        top = min(self.domain.max_size, DENSE_MAX)
        for kind in self.referee.kinds:
            for size in range(self.domain.min_size, top + 1):
                for offset in range(1 if kind in insensitive else 3):
                    cases.append(self.referee._case(size, kind, HIDDEN_SEED + 1 + offset))
        return cases

    def classify(self, project: Path) -> LayerResult:
        evidence = self.referee.compare(project, Cases("classifier", self.classifier_cases()))
        return self._verdict("classifier", evidence)


def run_task(task: str, out: Path, generated: int, directed_seconds: float, timeout: float,
             audit: dict[str, dict[str, str]], max_size: int | None = None) -> list[dict[str, Any]]:
    task_dir = SUITE / task
    scratch = Path(tempfile.mkdtemp(prefix=f"mutation-{task}-")) / "run"
    runner = LayerRunner(task_dir, scratch, generated=generated, directed_seconds=directed_seconds, timeout=timeout,
                         max_size=max_size)
    editable = runner.task.spec.project.editable[0]
    source = (runner.original / editable).read_text(encoding="utf-8")
    rows: list[dict[str, Any]] = []
    insensitive = runner.search.seed_insensitive_kinds()
    for mutant in mutants(source):
        started = time.monotonic()
        project = runner.candidate({editable: mutant.source})
        killed_by, kind, detail = "", "", ""
        notes: list[str] = []
        for name in LAYERS:
            result = runner.layer(name, project)
            if result.kind.startswith("incomplete"):
                notes.append(f"{name}:{result.kind}")
            if result.rejected:
                killed_by, kind, detail = name, result.kind, result.detail
                break
        classifier = ""
        if not killed_by:
            verdict = runner.classify(project)
            classifier = verdict.kind
            detail = verdict.detail
        entry = audit.get(task, {}).get(mutant.id)
        equivalent = bool(entry and entry.get("equivalent"))
        status = status_of(killed_by, classifier, entry)
        rows.append({
            "task": task, "mutant": mutant.id, "operator": mutant.operator, "line": mutant.line,
            "original": mutant.original.strip(), "replacement": mutant.replacement, "status": status,
            "killed_by": killed_by, "kill_kind": kind, "classifier": classifier,
            "audited_equivalent": equivalent, "audit": (entry or {}).get("reason", ""), "notes": ";".join(notes),
            "seed_insensitive_kinds": " ".join(insensitive),
            "seconds": round(time.monotonic() - started, 2), "detail": detail.replace("\n", " | ")[:300],
        })
        shutil.rmtree(project, ignore_errors=True)
        print(f"{task} {mutant.id}: {status} {killed_by} {kind} {classifier}", flush=True)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    (out / "tasks" / f"{task}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    shutil.rmtree(scratch.parent, ignore_errors=True)
    return rows


def status_of(killed_by: str, classifier: str, entry: dict[str, Any] | None) -> str:
    if killed_by:
        return "killed"
    if classifier in {"different", "failed_execution"}:
        return "missed"
    if entry is None:
        return "unaudited"
    return "equivalent" if entry.get("equivalent") else "missed"


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    equivalent = sum(row["status"] == "equivalent" for row in rows)
    non_equivalent = total - equivalent
    cumulative: dict[str, Any] = {}
    killed = 0
    for layer in LAYERS:
        killed += sum(row["killed_by"] == layer for row in rows)
        cumulative[layer] = {
            "killed": killed, "rate": round(killed / non_equivalent, 4) if non_equivalent else None,
            "by_difference": sum(row["killed_by"] == layer and row["kill_kind"] == "different" for row in rows),
            "by_failed_execution": sum(row["killed_by"] == layer and row["kill_kind"] == "failed_execution"
                                       for row in rows),
        }
    return {
        "mutants": total, "equivalent_audited": equivalent, "non_equivalent": non_equivalent,
        "missed_non_equivalent": sum(row["status"] == "missed" for row in rows),
        "unaudited_survivors": sum(row["status"] == "unaudited" for row in rows),
        "cumulative": cumulative,
        "tasks": len({row["task"] for row in rows}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--generated", type=int, default=200)
    parser.add_argument("--directed-seconds", type=float, default=60.0)
    parser.add_argument("--timeout", type=float, default=30.0, help="Seconds per worker process")
    parser.add_argument("--max-size", type=int, help="Cap on generated sizes (directed inputs ignore it)")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Reuse <out>/tasks/<task>.json when present")
    args = parser.parse_args()
    audit = json.loads(AUDIT.read_text(encoding="utf-8")) if AUDIT.is_file() else {}
    audit = {task: entries for task, entries in audit.items() if not task.startswith("_")}
    tasks = args.tasks or sorted(path.name for path in SUITE.iterdir() if (path / "task.toml").is_file())
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    todo = []
    for task in tasks:
        cached = args.out / "tasks" / f"{task}.json"
        if args.resume and cached.is_file():
            loaded = json.loads(cached.read_text(encoding="utf-8"))
            for row in loaded:  # the audit may have changed since
                entry = audit.get(task, {}).get(row["mutant"])
                row["audited_equivalent"] = bool(entry and entry.get("equivalent"))
                row["status"] = status_of(row["killed_by"], row["classifier"], entry)
                row["audit"] = (entry or {}).get("reason", "")
            rows += loaded
        else:
            todo.append(task)
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = [pool.submit(run_task, task, args.out, args.generated, args.directed_seconds, args.timeout, audit,
                               args.max_size)
                   for task in todo]
        for future in futures:
            rows += future.result()
    rows.sort(key=lambda row: (row["task"], row["line"], row["mutant"]))
    with (args.out / "mutants.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(key for row in rows for key in row)), restval="")
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    summary["settings"] = {"generated": args.generated, "directed_seconds": args.directed_seconds,
                           "timeout": args.timeout, "max_size": args.max_size, "dense_max": DENSE_MAX,
                           "hidden_seed": HIDDEN_SEED}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# Surviving mutants", "", "| task | mutant | status | classifier | audit / detail |",
             "|---|---|---|---|---|"]
    for row in rows:
        if row["status"] != "killed":
            note = row.get("audit") or row["detail"][:120]
            lines.append(f"| {row['task']} | `{row['mutant']}` | {row['status']} | {row['classifier']} | {note} |")
    (args.out / "survivors.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
