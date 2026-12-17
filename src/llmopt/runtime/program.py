"""Observe and time whole programs: bytes on stdin in, exit code, stdout and stderr out.

Every call runs the program in a fresh interpreter (``sys.executable``), the way a judge or a
shell runs it. The alternative, re-executing the module in the worker with ``sys.stdin`` and
``sys.stdout`` swapped (runpy), was rejected because it is not isolated enough to keep either
behavior or timing honest:

* programs read stdin below ``sys.stdin`` (``open(0)``, ``os.read(0, ...)``,
  ``sys.stdin.buffer``) and write below ``sys.stdout`` (``os.write(1, ...)``), which a Python
  level redirect does not capture;
* ``sys.exit``/``os._exit``, ``sys.setrecursionlimit``, ``threading.stack_size`` and signal
  handlers change or end the worker itself;
* module caches (``functools.cache`` on an imported helper, data stashed in ``sys`` or
  ``builtins``) survive from one timed call to the next, so repeats would be faster than a
  real run;
* the exit code and an uncaught exception's traceback are part of what a user sees, and only
  a real process produces them.

The price is interpreter startup, paid on every timed call by both sides. It is included in
the timings, not subtracted: it is part of running a program, it is the same for the original
and the candidate, and it makes a speedup smaller, never larger. :func:`startup_seconds`
measures it so reports can state it (docs/methods.md).

The program runs under a tiny launcher (``python -c``): it compiles the file as ``__main__``
exactly like ``python program.py`` would (``sys.argv[0]`` is the path, ``sys.path[0]`` its
directory) and wraps ``sys.excepthook`` to record the type and message of an uncaught
exception in a side file before printing the usual traceback. Observation and timing use the
same launcher, so the timed program is the observed program.

Comparison is byte for byte on stdout and on stderr, plus the exit code and the uncaught
exception. Two normalizations keep stderr from differing for reasons that are not behavior:
the program's own directory is replaced by ``<program-dir>`` (the original and a candidate run
from different snapshots), and traceback frame lines are dropped (any edit moves line
numbers); the traceback header and the final ``Type: message`` line are kept. The
observation also carries a digest of stdout's whitespace-separated tokens, so a difference
that is ONLY whitespace can be recognized from two observations alone
(:func:`describe_difference`). It is labelled, and it is still a difference.

A timeout, a death by signal (resource limits: ``RLIMIT_CPU``, ``RLIMIT_AS`` aborts, a C stack
overflow) or an uncaught ``MemoryError`` is never behavior: :func:`capture_program` raises,
the worker reports an error, and the harness treats the case as unusable (original) or as a
failed execution (candidate), never as a behavior difference.
"""
from __future__ import annotations

import hashlib
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmopt.runtime.observations import compact

# Observation keys, in the order the evaluator's first-difference search visits them (sorted).
OBSERVATION_KEYS = ("exception", "exit_code", "stderr", "stdout", "stdout_sha256", "stdout_tokens_sha256")
DEFAULT_TIMEOUT = 60.0
# A program that prints more than this is treated as a harness problem, not as behavior.
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024 * 1024

LAUNCHER = r"""
def _llmopt_launch():
    import atexit, os, sys
    report, peak, path = sys.argv[1], sys.argv[2], sys.argv[3]
    del sys.argv[:3]
    sys.path[0] = os.path.dirname(path)
    previous = sys.excepthook

    def record_peak():
        # Registered before the program runs, so it runs after the program's own exit
        # handlers. VmHWM is this process's own high-water mark since exec; ru_maxrss would
        # carry the worker's mark across exec.
        try:
            own = 0
            with open("/proc/self/status", encoding="ascii", errors="replace") as handle:
                for line in handle:
                    if line.startswith("VmHWM:"):
                        own = int(line.split()[1]) * 1024
            if own > 0:
                import resource

                children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
                with open(peak, "w", encoding="ascii") as handle:
                    handle.write(f"{own} {children}\n")
        except Exception:
            pass

    atexit.register(record_peak)

    def hook(kind, value, traceback):
        try:
            with open(report, "w", encoding="utf-8", errors="backslashreplace") as handle:
                handle.write(f"{kind.__module__}.{kind.__qualname__}\n")
                handle.write(str(value))
        except Exception:
            pass
        previous(kind, value, traceback)

    sys.excepthook = hook
    with open(path, "rb") as handle:
        code = compile(handle.read(), path, "exec")
    namespace = sys.modules["__main__"].__dict__
    del namespace["_llmopt_launch"]
    namespace["__file__"] = path
    exec(code, namespace)


_llmopt_launch()
"""


class ProgramLimitExceeded(RuntimeError):
    """The program hit a resource limit (time, memory, signal, output size): not behavior."""


@dataclass(frozen=True)
class ProgramRun:
    exit_code: int
    stdout: bytes
    stderr: bytes
    exception: dict[str, str] | None
    seconds: float
    # The program's own peak RSS in bytes (see program_peak_rss_bytes); None when the launcher
    # could not report it (the program ended with os._exit, or there is no /proc).
    peak_rss_bytes: int | None = None


# Peaks of the programs run in this process since reset_program_peaks(), for the worker's
# memory action (one entry per run; None where a run reported none).
_PEAKS: list[int | None] = []


def launcher_command(path: Path, report: Path, argv: Sequence[str] = (), peak: Path | None = None) -> list[str]:
    # -s: no user site-packages, as the worker itself. No -E/-I: PYTHONHASHSEED and the
    # worker's other controlled variables must reach the program. ``peak`` defaults to a file
    # next to ``report``.
    peak = peak if peak is not None else report.with_name(".llmopt-peak")
    return [sys.executable, "-s", "-c", LAUNCHER, str(report), str(peak), str(path), *argv]


def run_program(
    path: Path,
    stdin: bytes,
    *,
    argv: Sequence[str] = (),
    timeout: float = DEFAULT_TIMEOUT,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> ProgramRun:
    """Run ``path`` once on ``stdin`` in a fresh interpreter and a fresh empty directory.

    The working directory, HOME and TMPDIR are a new temporary directory, removed afterwards,
    so a program cannot keep a cache between calls there or write into the project snapshot
    through a relative path. Raises :class:`ProgramLimitExceeded` (or ``MemoryError``) for
    outcomes that are resource limits rather than behavior.
    """
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Program not found: {path}")
    with tempfile.TemporaryDirectory(prefix="llmopt-program-") as scratch:
        report = Path(scratch) / ".llmopt-exception"
        peak_file = Path(scratch) / ".llmopt-peak"
        workdir = Path(scratch) / "cwd"
        workdir.mkdir()
        env = dict(os.environ)
        env.update({"HOME": str(workdir), "TMPDIR": str(workdir), "PYTHONDONTWRITEBYTECODE": "1"})
        started = time.perf_counter()
        process = subprocess.Popen(
            launcher_command(path, report, argv, peak_file), cwd=workdir, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, close_fds=True,
        )
        try:
            stdout, stderr = process.communicate(stdin, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _kill(process)
            raise ProgramLimitExceeded(f"Program timed out after {timeout:g} s.") from exc
        except BaseException:
            _kill(process)
            raise
        seconds = time.perf_counter() - started
        exception = _read_report(report)
        peak = _read_peak(peak_file)
    _PEAKS.append(peak)
    if len(stdout) + len(stderr) > max_output_bytes:
        raise ProgramLimitExceeded(f"Program printed more than {max_output_bytes} bytes.")
    code = process.returncode
    if code < 0:
        name = signal.Signals(-code).name if -code in signal.valid_signals() else str(-code)
        raise ProgramLimitExceeded(f"Program was killed by signal {name} (a resource limit, not behavior).")
    if exception is not None and exception["type"] == "builtins.MemoryError":
        # As capture_call: running out of memory says nothing about behavior.
        raise MemoryError("The program raised MemoryError.")
    return ProgramRun(exit_code=code, stdout=stdout, stderr=stderr, exception=exception, seconds=seconds,
                      peak_rss_bytes=peak)


def _kill(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    process.communicate()


def _read_report(report: Path) -> dict[str, str] | None:
    try:
        text = report.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    kind, _, message = text.partition("\n")
    return {"type": kind, "message": message}


def _read_peak(path: Path) -> int | None:
    try:
        own, children = (int(item) for item in path.read_text(encoding="ascii").split())
    except (FileNotFoundError, ValueError):
        return None
    return max(own, children) if own > 0 else None


_FRAME = re.compile(r"^[ \t]")


def normalize_stderr(stderr: str, program_dir: str) -> str:
    """Drop traceback frames and the program's directory; keep everything else verbatim."""
    if program_dir:
        stderr = stderr.replace(program_dir, "<program-dir>")
    lines = stderr.splitlines(keepends=True)
    kept: list[str] = []
    in_traceback = False
    for line in lines:
        if line.rstrip("\r\n") == "Traceback (most recent call last):":
            kept.append(line)
            kept.append("  <frames omitted>\n")
            in_traceback = True
            continue
        if in_traceback and _FRAME.match(line):
            continue
        in_traceback = False
        kept.append(line)
    return "".join(kept)


def encode_stream(data: bytes) -> Any:
    """Exact JSON form of a byte stream: text when it is UTF-8, else base64 bytes."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        import base64

        return ["bytes", base64.b64encode(data).decode("ascii")]


def tokens_sha256(data: bytes) -> str:
    """Digest of the whitespace-separated tokens: equal for outputs that differ only in whitespace."""
    return hashlib.sha256(b"\x00".join(data.split())).hexdigest()


def observation_from_run(run: ProgramRun, program_dir: str, *, compact_over: int | None = None) -> dict[str, Any]:
    stderr = run.stderr.decode("utf-8", errors="backslashreplace")
    return {
        "exit_code": run.exit_code,
        "exception": run.exception,
        "stdout": compact(encode_stream(run.stdout), compact_over),
        "stderr": compact(normalize_stderr(stderr, program_dir), compact_over),
        "stdout_sha256": hashlib.sha256(run.stdout).hexdigest(),
        "stdout_tokens_sha256": tokens_sha256(run.stdout),
    }


def capture_program(
    path: Path,
    stdin: bytes | str,
    *,
    argv: Sequence[str] = (),
    timeout: float = DEFAULT_TIMEOUT,
    compact_over: int | None = None,
) -> dict[str, Any]:
    """Run a program once and return its observation (see the module docstring).

    ``compact_over`` digests stdout or stderr above that many bytes of JSON (exact equality is
    kept; only the counterexample detail shrinks), so large outputs fit the worker's limit.
    """
    data = stdin.encode("utf-8") if isinstance(stdin, str) else stdin
    from llmopt.runtime import observations

    if observations.ARGUMENTS_ONLY:
        raise observations.ArgumentsCaptured(observations.argument_digest("program", data, list(argv)))
    run = run_program(Path(path), data, argv=argv, timeout=timeout)
    return observation_from_run(run, str(Path(path).resolve().parent), compact_over=compact_over)


def prepare_program(
    path: Path,
    stdin: bytes | str,
    *,
    argv: Sequence[str] = (),
    timeout: float = DEFAULT_TIMEOUT,
) -> Callable[[], ProgramRun]:
    """The zero-argument callable the timing path repeats: one fresh process per call.

    It returns the :class:`ProgramRun` (exit code and exact stdout), so a binding check can
    digest what the timed call printed: :func:`binding_value` of the run equals
    :func:`observation_binding_value` of the program's observation on the same input.
    """
    data = stdin.encode("utf-8") if isinstance(stdin, str) else stdin
    target = Path(path).resolve()
    return lambda: run_program(target, data, argv=argv, timeout=timeout)


def binding_value(run: ProgramRun) -> dict[str, Any]:
    return {"exit_code": run.exit_code, "stdout_sha256": hashlib.sha256(run.stdout).hexdigest()}


def observation_binding_value(observation: dict[str, Any]) -> dict[str, Any]:
    return {"exit_code": observation["exit_code"], "stdout_sha256": observation["stdout_sha256"]}


def is_program_observation(value: Any) -> bool:
    return isinstance(value, dict) and set(value) == set(OBSERVATION_KEYS)


def describe_difference(expected: Any, actual: Any) -> dict[str, Any] | None:
    """Which parts of two program observations differ, and whether it is whitespace only.

    Returns None when either value is not a program observation. ``whitespace_only`` is true
    when stdout is the only part that differs and its tokens are identical: the outputs differ
    only in spaces, tabs or line breaks (a trailing space, a missing final newline). That is
    still a behavior difference; the label only says what kind.
    """
    if not (is_program_observation(expected) and is_program_observation(actual)):
        return None
    fields = [key for key in OBSERVATION_KEYS if expected[key] != actual[key]]
    visible = [key for key in fields if key not in {"stdout_sha256", "stdout_tokens_sha256"}]
    if "stdout_sha256" in fields and "stdout" not in visible:
        visible.append("stdout")
    whitespace_only = visible == ["stdout"] and "stdout_tokens_sha256" not in fields
    return {"fields": visible, "whitespace_only": whitespace_only}


def difference_label(expected: Any, actual: Any) -> str | None:
    """A short label for reports, e.g. "whitespace-only stdout difference"; None if not programs."""
    described = describe_difference(expected, actual)
    if described is None or not described["fields"]:
        return None
    if described["whitespace_only"]:
        return "whitespace-only stdout difference"
    return "differs in " + ", ".join(described["fields"])


def reset_program_peaks() -> None:
    _PEAKS.clear()


def program_peak_rss_bytes() -> int | None:
    """The largest own peak RSS of the programs run since :func:`reset_program_peaks`.

    Each program's launcher reads its own ``VmHWM`` (the high-water mark of the program's
    address space, which exec starts afresh) from /proc/self/status at exit, after the
    program's own exit handlers, and the largest ``ru_maxrss`` of the program's waited-for
    children; the larger of the two is the program's peak. None when no program ran or any
    run could not report (os._exit, no /proc): callers then fall back to
    :func:`peak_child_rss_bytes` and must say so.
    """
    if not _PEAKS or any(item is None for item in _PEAKS):
        return None
    return max(item for item in _PEAKS if item is not None)


def peak_child_rss_bytes() -> int:
    """Largest peak RSS of any waited-for child process (Linux: kB; macOS: bytes).

    An upper bound only: on Linux a child's ``ru_maxrss`` starts from the high-water mark of
    the address space it replaced at exec, which after the vfork that subprocess uses is the
    worker's own peak (Python 3.10+ uses vfork, so the program inherits the worker's mark).
    """
    import resource

    value = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def startup_seconds(samples: int = 5) -> float:
    """Median wall time of the launcher running an empty program: the fixed cost per call."""
    with tempfile.TemporaryDirectory(prefix="llmopt-startup-") as scratch:
        empty = Path(scratch) / "empty.py"
        empty.write_text("", encoding="utf-8")
        values = sorted(run_program(empty, b"").seconds for _ in range(max(1, samples)))
    return values[len(values) // 2]
