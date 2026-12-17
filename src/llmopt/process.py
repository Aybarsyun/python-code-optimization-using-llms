from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from llmopt.errors import ExecutionError


@dataclass(frozen=True)
class ProcessResult:
    returncode: int
    elapsed_seconds: float
    stdout: str
    stderr: str


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_process(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    output_limit: int,
    stdout_path: Path,
    stderr_path: Path,
) -> ProcessResult:
    if os.name != "posix":
        raise ExecutionError("Worker supervision requires POSIX. Use Linux, macOS, or WSL2.")
    started = time.monotonic()
    process: subprocess.Popen[bytes] | None = None
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        try:
            process = subprocess.Popen(
                command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                stdout=stdout, stderr=stderr, start_new_session=True, close_fds=True,
            )
            while process.poll() is None:
                if time.monotonic() - started > timeout:
                    raise ExecutionError(f"Worker timed out after {timeout:.1f}s.", kind="timeout", timeout=timeout)
                size = os.fstat(stdout.fileno()).st_size + os.fstat(stderr.fileno()).st_size
                if size > output_limit:
                    raise ExecutionError("Worker exceeded its output limit.", kind="limit")
                time.sleep(0.02)
            size = os.fstat(stdout.fileno()).st_size + os.fstat(stderr.fileno()).st_size
            if size > output_limit:
                raise ExecutionError("Worker exceeded its output limit.", kind="limit")
            returncode = process.wait()
        except OSError as exc:
            raise ExecutionError(f"Could not start worker: {exc}") from exc
        finally:
            if process is not None:
                _kill_group(process)
    return ProcessResult(
        returncode=returncode,
        elapsed_seconds=time.monotonic() - started,
        stdout=stdout_path.read_bytes()[:output_limit].decode("utf-8", errors="replace"),
        stderr=stderr_path.read_bytes()[:output_limit].decode("utf-8", errors="replace"),
    )
