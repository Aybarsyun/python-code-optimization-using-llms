import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from llmopt.budget import Deadline
from llmopt.errors import BudgetExceeded, ConfigurationError, ExecutionError
from llmopt.execution import (
    WorkerExecutor, apptainer_command, apptainer_environment, docker_command, worker_environment,
)
from llmopt.models import BenchmarkConfig, ExecutionConfig
from llmopt.process import run_process
from llmopt.storage import RunStore, atomic_json


def test_worker_environment_does_not_inherit_secrets(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setenv("PYTHONPATH", "/malicious")
    monkeypatch.setenv("LD_PRELOAD", "/malicious.so")
    environment = worker_environment(tmp_path)
    assert "OPENAI_API_KEY" not in environment
    assert "PYTHONPATH" not in environment
    assert "LD_PRELOAD" not in environment
    assert environment["PYTHONHASHSEED"] == "0"


def test_docker_command_defense_flags(tmp_path):
    command = docker_command(
        ExecutionConfig(), name="safe-name", project=tmp_path / "source",
        control=tmp_path / "control", output=tmp_path / "output", action="observe",
        arguments=["/control/request.json"],
    )
    assert "--network=none" in command
    assert "--read-only" in command
    assert "--cap-drop=ALL" in command
    assert "--security-opt=no-new-privileges" in command
    assert "--user=65532:65532" in command
    assert "--pull=never" in command
    assert all("docker.sock" not in argument for argument in command)
    assert "--privileged" not in command
    assert any("target=/project,readonly" in item for item in command)


def test_unsafe_local_requires_acknowledgement(tmp_path, task):
    with pytest.raises(ConfigurationError, match="NOT a security sandbox"):
        WorkerExecutor(
            ExecutionConfig(backend="local"), BenchmarkConfig(), RunStore(tmp_path / "run"),
            task.adapter, ["."], Deadline(20),
        )


def test_deadline():
    now = [0.0]
    deadline = Deadline(2, lambda: now[0])
    assert deadline.remaining(1) == 1
    now[0] = 3
    with pytest.raises(BudgetExceeded):
        deadline.remaining()


def execute(code, tmp_path, timeout=3, output_limit=10000):
    return run_process(
        [sys.executable, "-c", code], cwd=tmp_path, env=worker_environment(tmp_path),
        timeout=timeout, output_limit=output_limit,
        stdout_path=tmp_path / "stdout", stderr_path=tmp_path / "stderr",
    )


def test_process_output(tmp_path):
    result = execute('print("ok")', tmp_path)
    assert result.returncode == 0
    assert result.stdout.strip() == "ok"


def test_timeout_kills_worker(tmp_path):
    with pytest.raises(ExecutionError, match="timed out"):
        execute("import time; time.sleep(5)", tmp_path, timeout=0.1)


def test_output_limit(tmp_path):
    with pytest.raises(ExecutionError, match="output limit"):
        execute('print("x" * 100000)', tmp_path, output_limit=1000)


def test_nonzero_exit_returned(tmp_path):
    assert execute("raise SystemExit(7)", tmp_path).returncode == 7


def test_atomic_json_and_store_collision(tmp_path):
    store = RunStore(tmp_path / "run")
    store.write("nested/result.json", {"value": 1})
    assert json.loads((store.root / "nested/result.json").read_text()) == {"value": 1}
    with pytest.raises(ConfigurationError):
        RunStore(tmp_path / "run")
    with pytest.raises(ValueError):
        atomic_json(tmp_path / "bad.json", {"x": float("nan")})


def apptainer_config(tmp_path, **update):
    image = tmp_path / "runner.sif"
    image.write_bytes(b"not a real image")
    return ExecutionConfig(backend="apptainer", apptainer_image=str(image), **update)


def test_apptainer_command_contains_the_worker(tmp_path):
    config = apptainer_config(tmp_path)
    command = apptainer_command(
        config, executable="/usr/bin/apptainer", project=tmp_path / "source",
        control=tmp_path / "control", output=tmp_path / "output", action="observe",
        arguments=["/control/request.json"],
    )
    assert command[:2] == ["/usr/bin/apptainer", "exec"]
    for flag in ("--containall", "--cleanenv", "--no-home"):
        assert flag in command
    assert command[command.index("--network") + 1] == "none"
    binds = [command[index + 1] for index, item in enumerate(command) if item == "--bind"]
    assert binds == [
        f"{tmp_path / 'source'}:/project:ro", f"{tmp_path / 'control'}:/control:ro",
        f"{tmp_path / 'output'}:/out:rw",
    ]
    assert "PYTHONHASHSEED=0" in command
    assert command[-7:-1] == [config.apptainer_image, "python", "-s", "-B", "-m", "llmopt.runtime.worker"]
    assert command[-1] == "/control/request.json"
    assert "--nv" not in command and "--writable" not in command


def test_apptainer_network_isolation_can_be_disabled(tmp_path):
    config = apptainer_config(tmp_path, apptainer_network_none=False)
    command = apptainer_command(
        config, executable="apptainer", project=tmp_path, control=tmp_path, output=tmp_path,
        action="bench", arguments=[],
    )
    assert "--network" not in command


def test_apptainer_rejects_ambiguous_bind_paths(tmp_path):
    with pytest.raises(ConfigurationError, match="commas or colons"):
        apptainer_command(
            apptainer_config(tmp_path), executable="apptainer", project=tmp_path / "a:b",
            control=tmp_path, output=tmp_path, action="observe", arguments=[],
        )


def test_apptainer_backend_requires_an_image(monkeypatch, tmp_path, task):
    monkeypatch.setattr("llmopt.execution.shutil.which", lambda name: f"/usr/bin/{name}")
    with pytest.raises(ConfigurationError, match="apptainer_image"):
        WorkerExecutor(
            ExecutionConfig(backend="apptainer"), BenchmarkConfig(), RunStore(tmp_path / "run"),
            task.adapter, ["."], Deadline(20),
        )


def test_apptainer_client_environment_drops_injected_variables(monkeypatch):
    monkeypatch.setenv("APPTAINERENV_LD_PRELOAD", "/evil.so")
    monkeypatch.setenv("SINGULARITYENV_SECRET", "x")
    monkeypatch.setenv("APPTAINER_CACHEDIR", "/scratch/cache")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    # Bind settings would mount host directories into the worker that runs model code.
    monkeypatch.setenv("APPTAINER_BIND", "/scratch/me:/scratch/me")
    monkeypatch.setenv("SINGULARITY_BINDPATH", "/depot")
    environment = apptainer_environment()
    assert environment["APPTAINER_CACHEDIR"] == "/scratch/cache"
    assert "APPTAINER_BIND" not in environment and "SINGULARITY_BINDPATH" not in environment
    assert "APPTAINERENV_LD_PRELOAD" not in environment
    assert "SINGULARITYENV_SECRET" not in environment
    assert "OPENAI_API_KEY" not in environment


def test_apptainer_executor_checks_client_and_image(monkeypatch, tmp_path, task):
    monkeypatch.setattr("llmopt.execution.shutil.which", lambda name: None)
    with pytest.raises(ConfigurationError, match="Apptainer not found"):
        WorkerExecutor(
            apptainer_config(tmp_path), BenchmarkConfig(), RunStore(tmp_path / "run"),
            task.adapter, ["."], Deadline(20),
        )
    monkeypatch.setattr("llmopt.execution.shutil.which", lambda name: f"/usr/bin/{name}")
    missing = ExecutionConfig(backend="apptainer", apptainer_image=str(tmp_path / "missing.sif"))
    with pytest.raises(ConfigurationError, match="not found"):
        WorkerExecutor(missing, BenchmarkConfig(), RunStore(tmp_path / "run2"), task.adapter, ["."], Deadline(20))


def test_apptainer_executor_runs_workers_with_container_paths(monkeypatch, tmp_path, task):
    monkeypatch.setattr("llmopt.execution.shutil.which", lambda name: f"/usr/bin/{name}")
    seen = {}

    def fake_run_process(command, *, cwd, env, timeout, output_limit, stdout_path, stderr_path):
        seen["command"], seen["env"] = command, env
        control = Path(command[command.index("--bind") + 3].split(":")[0])
        output = Path(command[command.index("--bind") + 5].split(":")[0])
        seen["request"] = json.loads((control / "request.json").read_text())
        atomic_json(output / "result.json", {"ok": True, "data": {"python": "3.12"}})
        stdout_path.write_text("")
        stderr_path.write_text("")
        return SimpleNamespace(returncode=0, stdout="", stderr="", elapsed_seconds=0.1)

    monkeypatch.setattr("llmopt.execution.run_process", fake_run_process)
    config = apptainer_config(tmp_path)
    executor = WorkerExecutor(
        config, BenchmarkConfig(), RunStore(tmp_path / "run"), task.adapter, ["."], Deadline(20),
    )
    assert executor.image_id is not None and executor.image_id.startswith("sha256:")
    result = executor.run(tmp_path, "environment", {})
    assert result["python"] == "3.12"
    assert seen["command"][0] == "/usr/bin/apptainer"
    assert seen["request"]["project"] == "/project"
    assert seen["request"]["adapter"] == "/control/adapter.py"
    assert seen["request"]["output"] == "/out"
    assert "OPENAI_API_KEY" not in seen["env"]
