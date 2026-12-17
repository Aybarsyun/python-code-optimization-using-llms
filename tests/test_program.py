"""Whole-program observation and timing (llmopt.runtime.program).

Every test runs tiny programs (a few milliseconds each); nothing here measures speed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmopt.evaluator import Evaluator
from llmopt.models import RunConfig, WorkloadCase
from llmopt.runtime.observations import compact
from llmopt.runtime.program import (
    OBSERVATION_KEYS,
    ProgramLimitExceeded,
    binding_value,
    capture_program,
    describe_difference,
    difference_label,
    normalize_stderr,
    observation_binding_value,
    prepare_program,
    run_program,
    startup_seconds,
)
from llmopt.storage import RunStore


def program(tmp_path: Path, source: str, name: str = "program.py") -> Path:
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return path


def test_observation_has_exit_code_exception_and_separate_streams(tmp_path):
    path = program(tmp_path, "import sys\nn = int(input())\nprint(n * 2)\nprint('note', file=sys.stderr)\n")
    observation = capture_program(path, "21\n")
    assert tuple(sorted(observation)) == OBSERVATION_KEYS
    assert observation["exit_code"] == 0 and observation["exception"] is None
    assert observation["stdout"] == "42\n"
    assert observation["stderr"] == "note\n"
    json.dumps(observation, allow_nan=False)


def test_uncaught_exception_type_message_and_normalized_traceback(tmp_path):
    path = program(tmp_path, "def f(x):\n    return int(x)\n\nprint('before')\nf(input())\n")
    observation = capture_program(path, "abc\n")
    assert observation["exit_code"] == 1
    assert observation["exception"] == {
        "type": "builtins.ValueError", "message": "invalid literal for int() with base 10: 'abc'",
    }
    assert observation["stdout"] == "before\n"
    assert observation["stderr"] == (
        "Traceback (most recent call last):\n  <frames omitted>\n"
        "ValueError: invalid literal for int() with base 10: 'abc'\n"
    )


def test_same_failure_from_another_line_or_directory_is_the_same_behavior(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = program(tmp_path / "a", "x = int(input())\n")
    second = program(tmp_path / "b", "\n\n# moved\nvalue = input()\nx = int(value)\n")
    assert capture_program(first, "zz\n") == capture_program(second, "zz\n")


def test_exit_codes_and_stdin_below_sys_stdin(tmp_path):
    exits = program(tmp_path, "import sys\nsys.exit(int(open(0).read()))\n")
    assert capture_program(exits, "3")["exit_code"] == 3
    raw = program(tmp_path, "import os\nos.write(1, os.read(0, 100)[::-1])\nos._exit(5)\n", "raw.py")
    observation = capture_program(raw, b"abc")
    assert observation["stdout"] == "cba" and observation["exit_code"] == 5


def test_argv_and_script_directory_on_sys_path(tmp_path):
    program(tmp_path, "VALUE = 7\n", "helper.py")
    path = program(tmp_path, "import sys\nimport helper\nprint(sys.argv[1:], helper.VALUE, __name__)\n")
    assert capture_program(path, "", argv=["-x", "y"])["stdout"] == "['-x', 'y'] 7 __main__\n"


def test_binary_output_is_exact(tmp_path):
    path = program(tmp_path, "import sys\nsys.stdout.buffer.write(bytes([0, 255, 10]))\n")
    assert capture_program(path, "")["stdout"] == ["bytes", "AP8K"]


def test_resource_limits_raise_instead_of_becoming_behavior(tmp_path):
    with pytest.raises(ProgramLimitExceeded, match="timed out"):
        capture_program(program(tmp_path, "while True:\n    pass\n"), "", timeout=0.5)
    with pytest.raises(ProgramLimitExceeded, match="SIGKILL"):
        capture_program(program(tmp_path, "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n", "k.py"), "")
    with pytest.raises(MemoryError):
        capture_program(program(tmp_path, "raise MemoryError\n", "m.py"), "")


def test_recursion_error_is_ordinary_behavior(tmp_path):
    path = program(tmp_path, "def f(n):\n    return f(n + 1)\n\nf(0)\n")
    observation = capture_program(path, "")
    assert observation["exception"]["type"] == "builtins.RecursionError"


def test_working_directory_is_fresh_and_outside_the_project(tmp_path):
    path = program(tmp_path, "import os\nprint(os.listdir('.'))\nopen('cache.txt', 'w').write('x')\n")
    assert capture_program(path, "")["stdout"] == "[]\n"
    assert capture_program(path, "")["stdout"] == "[]\n"
    assert not (tmp_path / "cache.txt").exists()


def test_large_output_is_digested_but_still_exact(tmp_path):
    path = program(tmp_path, "print('x' * int(input()))\n")
    small = capture_program(path, "10\n", compact_over=1000)
    large = capture_program(path, "5000\n", compact_over=1000)
    larger = capture_program(path, "5001\n", compact_over=1000)
    assert small["stdout"] == "x" * 10 + "\n"
    assert large["stdout"][0] == "digest" and large["stdout"] == compact("x" * 5000 + "\n", 1000)
    assert large != larger


def test_whitespace_only_difference_is_labelled_and_still_a_difference(tmp_path):
    original = capture_program(program(tmp_path, "print(1, 2, end=' \\n')\n", "a.py"), "")
    stripped = capture_program(program(tmp_path, "print(1, 2)\n", "b.py"), "")
    other = capture_program(program(tmp_path, "print(1, 3, end=' \\n')\n", "c.py"), "")
    assert original != stripped
    assert describe_difference(original, stripped) == {"fields": ["stdout"], "whitespace_only": True}
    assert difference_label(original, stripped) == "whitespace-only stdout difference"
    assert describe_difference(original, other) == {"fields": ["stdout"], "whitespace_only": False}
    assert difference_label(original, other) == "differs in stdout"
    assert difference_label(original, original) is None
    assert describe_difference({"result": 1}, {"result": 2}) is None


def test_whitespace_label_survives_digested_output(tmp_path):
    path = program(tmp_path, "n = int(input())\nprint(' '.join(['7'] * 3000), end=' \\n' if n else '\\n')\n")
    a, b = capture_program(path, "1\n", compact_over=500), capture_program(path, "0\n", compact_over=500)
    assert a["stdout"][0] == "digest" and difference_label(a, b) == "whitespace-only stdout difference"


def test_a_stderr_or_exit_difference_is_not_whitespace_only(tmp_path):
    quiet = capture_program(program(tmp_path, "print(1)\n", "a.py"), "")
    noisy = capture_program(program(tmp_path, "import sys\nprint(1)\nprint(' ', file=sys.stderr)\n", "b.py"), "")
    failing = capture_program(program(tmp_path, "print(1)\nraise SystemExit(2)\n", "c.py"), "")
    assert describe_difference(quiet, noisy) == {"fields": ["stderr"], "whitespace_only": False}
    assert describe_difference(quiet, failing) == {"fields": ["exit_code"], "whitespace_only": False}


def test_normalize_stderr_keeps_non_traceback_lines():
    text = (
        "/p/x.py:3: UserWarning: careful\n  warnings.warn('careful')\n"
        "Traceback (most recent call last):\n  File \"/p/x.py\", line 9, in <module>\n    boom()\n"
        "    ~~~~^^\nKeyError: 3\n"
    )
    assert normalize_stderr(text, "/p") == (
        "<program-dir>/x.py:3: UserWarning: careful\n  warnings.warn('careful')\n"
        "Traceback (most recent call last):\n  <frames omitted>\nKeyError: 3\n"
    )


def test_timed_callable_runs_the_observed_program_and_binds(tmp_path):
    path = program(tmp_path, "print(sum(map(int, input().split())))\n")
    operation = prepare_program(path, "1 2 3\n")
    first, second = operation(), operation()
    assert first.stdout == second.stdout == b"6\n" and first.exit_code == 0
    assert binding_value(first) == observation_binding_value(capture_program(path, "1 2 3\n"))
    assert startup_seconds(samples=1) > 0


def test_run_program_requires_an_existing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_program(tmp_path / "missing.py", b"")


class _ProgramExecutor:
    """Runs only observe/checks for an evaluator check, with programs chosen per project."""

    def __init__(self, sources: dict[str, Path]):
        self.sources = sources

    def run(self, project, action, payload, *, timeout=None):
        if action == "checks":
            return {"passed": True}
        assert action == "observe"
        return {"observation": capture_program(self.sources[project.name], payload["case"]["params"]["stdin"])}


def test_evaluator_reason_labels_a_whitespace_only_program_difference(tmp_path, task):
    original, candidate = tmp_path / "original", tmp_path / "candidate"
    for root in (original, candidate):
        root.mkdir()
    sources = {
        "original": program(tmp_path, "print(input(), end=' \\n')\n", "o.py"),
        "candidate": program(tmp_path, "print(input())\n", "c.py"),
    }
    spec = task.spec
    evaluator = Evaluator(_ProgramExecutor(sources), spec, RunConfig().benchmark, RunStore(tmp_path / "run"), 1)
    cases = [WorkloadCase(name="one", params={"stdin": "7\n"})]
    expected = evaluator.check(original, cases, None).observations
    result = evaluator.check(candidate, cases, expected)
    assert not result.passed
    assert result.reason == "Behavior differs on: one (whitespace-only stdout difference)."


PEAK_SCRIPT = r"""
import json, sys
from pathlib import Path

from llmopt.runtime import program
from llmopt.runtime.worker import execute

blob = bytearray(300 * 1024 * 1024)  # the worker's own peak: 300 MB, touched, then freed
for index in range(0, len(blob), 4096):
    blob[index] = 1
del blob
root = Path(sys.argv[1])
run = program.run_program(root / "tiny.py", b"")
memory = execute({
    "action": "memory", "project": str(root), "import_roots": ["."], "adapter": str(root / "adapter.py"),
    "case": {"name": "c", "params": {}},
})
print(json.dumps({"run": run.peak_rss_bytes, "memory": memory, "inherited": program.peak_child_rss_bytes()}))
"""

PEAK_ADAPTER = """
from llmopt.runtime.program import binding_value, capture_program, prepare_program

MEMORY_SCOPE = "child-processes"


def prepare(project, params):
    return prepare_program(project / "tiny.py", "")


def observe(project, params):
    return capture_program(project / "tiny.py", "")
"""


@pytest.mark.integration
def test_program_memory_is_the_programs_own_peak_not_the_workers(tmp_path):
    """Regression (review rss_child.py): a child's ru_maxrss starts from the worker's
    high-water mark at exec, so a tiny program measured from a worker that once held 300 MB
    reported >= 300 MB. The launcher now reads the program's own VmHWM at exit."""
    import subprocess
    import sys

    if not Path("/proc/self/status").exists():
        pytest.skip("VmHWM needs /proc (Linux)")
    (tmp_path / "tiny.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "adapter.py").write_text(PEAK_ADAPTER, encoding="utf-8")
    completed = subprocess.run([sys.executable, "-c", PEAK_SCRIPT, str(tmp_path)], capture_output=True,
                               text=True, timeout=120, check=True, cwd=tmp_path)
    measured = json.loads(completed.stdout.strip().splitlines()[-1])
    mb = 1024 * 1024
    assert measured["inherited"] >= 290 * mb  # the bug the fallback still has on this host
    assert 1 * mb < measured["run"] < 100 * mb
    memory = measured["memory"]
    assert memory["method"] == "launcher-VmHWM-at-exit"
    assert 1 * mb < memory["peak_rss_bytes"] < 100 * mb


def test_program_peak_falls_back_and_says_so_when_the_program_reports_none(tmp_path):
    from llmopt.runtime import program as program_module

    path = program(tmp_path, "import os\nprint('x', flush=True)\nos._exit(0)\n")
    program_module.reset_program_peaks()
    run = program_module.run_program(path, b"")
    assert run.stdout == b"x\n" and run.peak_rss_bytes is None
    assert program_module.program_peak_rss_bytes() is None  # the worker then labels its fallback
    program_module.reset_program_peaks()
    assert program_module.run_program(program(tmp_path, "pass\n", "ok.py"), b"").peak_rss_bytes
    assert program_module.program_peak_rss_bytes() is not None
