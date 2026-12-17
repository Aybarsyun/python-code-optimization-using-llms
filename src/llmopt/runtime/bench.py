from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from typing import Any

import pyperf

from llmopt.runtime.common import configure_project, load_adapter, read_request


def worker_arguments(command: list[str], args: argparse.Namespace) -> None:
    command.extend(["--request", args.request])


def main() -> None:
    runner = pyperf.Runner(
        program_args=(str(Path(__file__).resolve()),), add_cmdline_args=worker_arguments,
    )
    runner.argparser.add_argument("--request", required=True)
    args = runner.parse_args()
    request = read_request(Path(args.request))
    project = configure_project(request)
    adapter = load_adapter(Path(request["adapter"]))
    operation = adapter.prepare(project, request["case"]["params"])
    if not callable(operation):
        raise TypeError("adapter.prepare must return a zero-argument callable.")

    def timed(loops: int) -> float:
        start = perf_counter()
        for _ in range(loops):
            operation()
        return perf_counter() - start

    metadata: dict[str, Any] = {"workload": request["case"]["name"], "phase": request["phase"]}
    runner.bench_time_func(request["case"]["name"], timed, metadata=metadata)


if __name__ == "__main__":
    main()
