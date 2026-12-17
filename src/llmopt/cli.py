from __future__ import annotations

import argparse
import json
import signal
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llmopt import __version__
from llmopt.baselines import METHODS as BASELINE_METHODS, BaselineRunner
from llmopt.budget import Deadline
from llmopt.config import LoadedTask, load_config, load_task
from llmopt.domain import check_domain, reference_modules
from llmopt.execution import WorkerExecutor
from llmopt.models import RunConfig
from llmopt.paths import snapshot_project
from llmopt.storage import RunStore
from llmopt.errors import LLMOptError
from llmopt.optimizer import Optimizer
from llmopt.reporting import aggregate_runs


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="llmopt", description="Optimize Python code and retain the evidence.")
    root.add_argument("--version", action="version", version=__version__)
    sub = root.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate", help="Validate a task manifest without executing its code.")
    validate.add_argument("task", type=Path)
    run = sub.add_parser("run", help="Run the optimization pipeline.")
    run.add_argument("task", type=Path)
    run.add_argument("--config", type=Path)
    run.add_argument("--output", type=Path)
    run.add_argument("--backend", choices=["docker", "apptainer", "local"])
    run.add_argument("--allow-unsafe-local", action="store_true")
    run.add_argument("--apptainer-image", type=Path, help="Runner .sif for --backend apptainer.")
    run.add_argument("--provider", choices=["replay", "chat-completions"])
    run.add_argument("--replay", type=Path)
    run.add_argument("--model")
    run.add_argument("--base-url")
    run.add_argument("--mode", choices=["single", "independent", "feedback", "diverse"])
    run.add_argument("--candidates", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument("--context-builder", help="source, hotspot, call_graph, or module:Attribute.")
    run.add_argument("--no-profile", action="store_true")
    baseline = sub.add_parser(
        "baseline", help="Run a vanilla-LLM baseline (no behavior harness); see docs/methods.md.",
    )
    baseline.add_argument("task", type=Path)
    baseline.add_argument("--method", required=True, choices=list(BASELINE_METHODS))
    baseline.add_argument("--config", type=Path)
    baseline.add_argument("--output", type=Path)
    baseline.add_argument("--backend", choices=["docker", "apptainer", "local"])
    baseline.add_argument("--allow-unsafe-local", action="store_true")
    baseline.add_argument("--apptainer-image", type=Path, help="Runner .sif for --backend apptainer.")
    baseline.add_argument("--provider", choices=["replay", "chat-completions"])
    baseline.add_argument("--replay", type=Path)
    baseline.add_argument("--model")
    baseline.add_argument("--base-url")
    baseline.add_argument("--seed", type=int, help="Seeds the timing order only.")
    baseline.add_argument("--coffe-prompts", type=Path, help="COFFE prompts file, for --method coffe-generate.")
    baseline.add_argument("--guidance", choices=["off", "contract"], default="off",
                          help="Ablation: brief the method with the pipeline's behavior contract (not coffe-generate).")
    domain = sub.add_parser(
        "check-domain", help="Run the original on generated inputs from the task's [workload.domain].",
    )
    domain.add_argument("task", type=Path)
    domain.add_argument("--config", type=Path)
    domain.add_argument("--output", type=Path)
    domain.add_argument("--backend", choices=["docker", "local"])
    domain.add_argument("--allow-unsafe-local", action="store_true")
    report = sub.add_parser("report", help="Print an existing report.")
    report.add_argument("run", type=Path)
    aggregate = sub.add_parser("aggregate", help="Export all supplied run results, including failures, to CSV.")
    aggregate.add_argument("results", nargs="+", type=Path)
    aggregate.add_argument("--output", type=Path, required=True)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    previous_handler = signal.getsignal(signal.SIGTERM) if hasattr(signal, "SIGTERM") else None
    if hasattr(signal, "SIGTERM"):
        def terminate(signum: int, frame: Any) -> None:
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, terminate)
    try:
        if args.command == "validate":
            task = load_task(args.task)
            print(f"Valid: {task.spec.name} ({len(task.spec.project.editable)} editable files)")
            return 0
        if args.command == "check-domain":
            return check_domain_command(args)
        if args.command == "baseline":
            return baseline_command(args)
        if args.command == "report":
            print((args.run / "report.md").read_text(encoding="utf-8"))
            return 0
        if args.command == "aggregate":
            aggregate_runs(args.results, args.output)
            print(args.output)
            return 0
        task, config = _task_and_config(args, [
            ("mode", "search", "mode"), ("candidates", "search", "max_candidates"),
            ("context_builder", "search", "context_builder"),
        ])
        output = args.output or _default_output(task.spec.name)
        result = Optimizer(
            task, config, output, allow_unsafe_local=args.allow_unsafe_local,
        ).run()
        print(json.dumps({
            "status": result.status, "reason": result.reason,
            "accepted_candidate": result.accepted_candidate, "run": str(output.resolve()),
        }, indent=2))
        if result.status == "interrupted":
            return 130
        return 2 if result.status == "error" else 0
    except (LLMOptError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGTERM, previous_handler)


def _task_and_config(
    args: argparse.Namespace, extra: list[tuple[str, str, str]],
) -> tuple[LoadedTask, RunConfig]:
    """The task and the run config with the command-line overrides shared by `run` and `baseline`."""
    overrides: dict[str, dict[str, Any]] = {"execution": {}, "search": {}, "provider": {}}
    for name, group, key in [
        ("backend", "execution", "backend"), ("provider", "provider", "kind"),
        ("model", "provider", "model"), ("base_url", "provider", "base_url"), ("seed", "search", "seed"),
        *extra,
    ]:
        if getattr(args, name) is not None:
            overrides[group][key] = getattr(args, name)
    if args.apptainer_image is not None:
        overrides["execution"]["apptainer_image"] = str(args.apptainer_image.resolve())
    if args.replay is not None:
        overrides["provider"].update(kind="replay", replay=str(args.replay.resolve()))
    if getattr(args, "no_profile", False):
        overrides["search"]["profile"] = False
    task = load_task(args.task)
    config = load_config(args.config, overrides)
    if config.execution.backend == "local":
        print("WARNING: local execution is not a security sandbox.", file=sys.stderr)
    return task, config


def _default_output(name: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path("runs") / f"{name}-{stamp}-{uuid.uuid4().hex[:6]}"


def baseline_command(args: argparse.Namespace) -> int:
    task, config = _task_and_config(args, [])
    output = args.output or _default_output(f"{task.spec.name}-{args.method}")
    result = BaselineRunner(
        task, config, output, args.method, allow_unsafe_local=args.allow_unsafe_local,
        coffe_prompts=args.coffe_prompts, guidance=args.guidance,
    ).run()
    print(json.dumps({
        "method": result.method, "status": result.status, "reason": result.reason,
        "accepted_candidate": result.accepted_candidate, "run": str(output.resolve()),
    }, indent=2))
    if result.status == "interrupted":
        return 130
    return 2 if result.status == "error" else 0


def check_domain_command(args: argparse.Namespace) -> int:
    task = load_task(args.task)
    domain = task.spec.workload.domain
    if domain is None:
        print(f"error: {args.task} declares no [workload.domain].", file=sys.stderr)
        return 2
    overrides: dict[str, dict[str, Any]] = {"execution": {}}
    if args.backend is not None:
        overrides["execution"]["backend"] = args.backend
    config = load_config(args.config, overrides)
    store = RunStore(args.output or _default_output(f"{task.spec.name}-domain"))
    original = store.root / "original"
    snapshot_project(task.project, original, task.spec.project)
    adapter = store.root / "workload-adapter.py"
    adapter.write_bytes(task.adapter.read_bytes())
    executor = WorkerExecutor(
        config.execution, config.benchmark, store, adapter, task.spec.project.import_roots,
        Deadline(config.search.max_run_seconds), allow_unsafe_local=args.allow_unsafe_local,
    )
    report = check_domain(task.spec.name, domain, executor, original, modules=reference_modules(task.spec.project))
    store.write("domain-check.json", report.model_dump())
    for item in report.checks:
        note = f" (raises {item.raises})" if item.raises else ""
        detail = f": {item.detail}" if item.detail else ""
        print(f"{item.status:16s} {item.case.name}{note}{detail}")
    print(f"{'PASSED' if report.passed else 'FAILED'}: {store.root / 'domain-check.json'}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
