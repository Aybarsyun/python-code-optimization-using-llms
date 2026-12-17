from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any, Protocol, cast


from llmopt.budget import Deadline
from llmopt.errors import ConfigurationError, ExecutionError
from llmopt.models import BenchmarkConfig, ExecutionConfig
from llmopt.process import run_process
from llmopt.runtime.common import HASH_ENV
from llmopt.storage import RunStore, atomic_json


class Executor(Protocol):
    def run(
        self, project: Path, action: str, payload: dict[str, Any], *, timeout: float | None = None,
    ) -> dict[str, Any]: ...


def hash_environment(hash_seed: int | None = None) -> dict[str, str]:
    """The fixed worker environment, with PYTHONHASHSEED overridden when ``hash_seed`` is set."""
    if hash_seed is None:
        return dict(HASH_ENV)
    if isinstance(hash_seed, bool) or not isinstance(hash_seed, int) or not 0 <= hash_seed <= 4_294_967_295:
        raise ConfigurationError("hash_seed must be an integer in [0, 4294967295].")
    return {**HASH_ENV, "PYTHONHASHSEED": str(hash_seed)}


def worker_environment(home: Path, hash_seed: int | None = None) -> dict[str, str]:
    return {
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home), "TMPDIR": str(home), "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
        **hash_environment(hash_seed),
    }


def docker_command(
    config: ExecutionConfig,
    *,
    name: str,
    project: Path,
    control: Path,
    output: Path,
    action: str,
    arguments: list[str],
    pyperf_engine: bool = False,
    hash_seed: int | None = None,
) -> list[str]:
    for path in (project, control, output):
        if "," in str(path):
            raise ConfigurationError("Docker bind paths cannot contain commas.")
    command = [
        "docker", "run", "--rm", "--pull=never", "--name", name,
        "--network=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--user=65532:65532",
        f"--pids-limit={config.pids_limit}", f"--memory={config.memory_mb}m",
        f"--memory-swap={config.memory_mb}m", f"--cpus={config.cpus}",
        "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=128m,mode=1777",
        "--workdir=/tmp", "--log-driver=none", "--entrypoint=python",
        "--mount", f"type=bind,source={project},target=/project,readonly",
        "--mount", f"type=bind,source={control},target=/control,readonly",
        "--mount", f"type=bind,source={output},target=/out",
        "--env=HOME=/tmp", "--env=TMPDIR=/tmp",
    ]
    for key, value in hash_environment(hash_seed).items():
        command.append(f"--env={key}={value}")
    if config.cpu_affinity:
        command.append(f"--cpuset-cpus={config.cpu_affinity}")
    module = "llmopt.runtime.bench" if action == "bench" and pyperf_engine else "llmopt.runtime.worker"
    return [*command, config.image, "-s", "-B", "-m", module, *arguments]


def apptainer_command(
    config: ExecutionConfig,
    *,
    executable: str,
    project: Path,
    control: Path,
    output: Path,
    action: str,
    arguments: list[str],
    pyperf_engine: bool = False,
    hash_seed: int | None = None,
) -> list[str]:
    """Run one worker in a contained Apptainer instance of the runner image.

    --containall gives fresh /dev, /tmp and home, plus PID/IPC namespaces, and implies
    --cleanenv. Only the snapshot (read-only), control files (read-only) and the job's
    output directory are bound. Memory, CPU time and core pinning are applied by the
    worker itself from the request limits, as with the local backend.
    """
    if config.apptainer_image is None:
        raise ConfigurationError("The apptainer backend requires execution.apptainer_image.")
    for path in (project, control, output):
        if "," in str(path) or ":" in str(path):
            raise ConfigurationError("Apptainer bind paths cannot contain commas or colons.")
    command = [
        executable, "exec", "--containall", "--cleanenv", "--no-home", "--pwd", "/tmp",
        "--bind", f"{project}:/project:ro",
        "--bind", f"{control}:/control:ro",
        "--bind", f"{output}:/out:rw",
    ]
    if config.apptainer_network_none:
        command += ["--net", "--network", "none"]
    environment = {"HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
                   **hash_environment(hash_seed)}
    for key, value in environment.items():
        command += ["--env", f"{key}={value}"]
    module = "llmopt.runtime.bench" if action == "bench" and pyperf_engine else "llmopt.runtime.worker"
    return [*command, config.apptainer_image, "python", "-s", "-B", "-m", module, *arguments]


def apptainer_environment() -> dict[str, str]:
    """Environment for the apptainer client itself, not the container.

    Keeps only the client's cache and temp directories. Everything else is dropped:
    APPTAINERENV_*/SINGULARITYENV_* would inject values into the container even under
    --cleanenv, and APPTAINER_BIND / *_BINDPATH would mount host directories (read-write by
    default) into a worker that runs model-written code.
    """
    allowed = {"PATH", "HOME", "USER", "LANG"} | {
        f"{prefix}_{name}" for prefix in ("APPTAINER", "SINGULARITY") for name in ("CACHEDIR", "TMPDIR")
    }
    return {key: value for key, value in os.environ.items() if key in allowed}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def _reported_kind(result_path: Path, limit: int) -> str:
    """The failure kind a failed worker wrote (``runtime/worker.py``): "limit", else "crash"."""
    try:
        if result_path.is_file() and not result_path.is_symlink() and result_path.stat().st_size <= limit:
            reported = json.loads(result_path.read_text(encoding="utf-8"))
            if isinstance(reported, dict) and reported.get("kind") == "limit":
                return "limit"
    except (OSError, ValueError):
        pass
    return "crash"


class WorkerExecutor:
    def __init__(
        self,
        config: ExecutionConfig,
        benchmark: BenchmarkConfig,
        store: RunStore,
        adapter: Path,
        import_roots: list[str],
        deadline: Deadline,
        *,
        allow_unsafe_local: bool = False,
    ) -> None:
        self.config, self.benchmark, self.store = config, benchmark, store
        self.adapter, self.import_roots, self.deadline = adapter, import_roots, deadline
        self.jobs = 0
        self.image_id: str | None = None
        self.apptainer: str | None = None
        if benchmark.engine == "pyperf" and importlib.util.find_spec("pyperf") is None:
            raise ConfigurationError("The pyperf engine requires: pip install '.[pyperf]'")
        if os.name != "posix":
            raise ConfigurationError("Use Linux, macOS, or WSL2 for this baseline.")
        if config.backend == "local" and not allow_unsafe_local:
            raise ConfigurationError(
                "Local execution is NOT a security sandbox. Pass --allow-unsafe-local only for "
                "reviewed code on a disposable, credential-free machine, or use Docker."
            )
        if config.backend == "docker":
            if not shutil.which("docker"):
                raise ConfigurationError("Docker not found. Build the runner image first; see README.")
            try:
                result = subprocess.run(
                    ["docker", "image", "inspect", "--format", "{{.Id}}", config.image],
                    capture_output=True, text=True, timeout=15, check=True,
                )
                self.image_id = result.stdout.strip()
            except (OSError, subprocess.SubprocessError) as exc:
                raise ConfigurationError(
                    f"Cannot inspect {config.image!r}. Start Docker and build the runner image."
                ) from exc
        if config.backend == "apptainer":
            self.apptainer = shutil.which("apptainer") or shutil.which("singularity")
            if not self.apptainer:
                raise ConfigurationError("Apptainer not found on PATH; see README.md.")
            if not config.apptainer_image:
                raise ConfigurationError(
                    "The apptainer backend requires execution.apptainer_image or --apptainer-image."
                )
            image = Path(config.apptainer_image)
            if not image.is_file():
                raise ConfigurationError(
                    f"Runner image {str(image)!r} not found. Build it from apptainer/llmopt-runner.def."
                )
            # Record exactly which image ran, as image_id does for Docker.
            self.image_id = file_sha256(image)

    def run(
        self, project: Path, action: str, payload: dict[str, Any], *, timeout: float | None = None,
        hash_seed: int | None = None,
    ) -> dict[str, Any]:
        """Run one worker job. ``hash_seed`` overrides PYTHONHASHSEED (default 0) for it."""
        hash_environment(hash_seed)  # validate before creating the job directory
        self.jobs += 1
        job = self.store.root / "jobs" / f"{self.jobs:05d}-{action}"
        control, output, home = job / "control", job / "output", job / "home"
        for path in (control, output, home):
            path.mkdir(parents=True)
        os.chmod(output, 0o777)
        shutil.copyfile(self.adapter, control / "adapter.py")
        os.chmod(control / "adapter.py", 0o444)
        docker = self.config.backend == "docker"
        # Both container backends see the same /project, /control and /out layout.
        contained = docker or self.config.backend == "apptainer"
        effective_timeout = self.deadline.remaining(timeout or self.config.timeout_seconds)
        pyperf_engine = self.benchmark.engine == "pyperf"
        request = {
            "action": action, "project": "/project" if contained else str(project),
            "adapter": "/control/adapter.py" if contained else str(control / "adapter.py"),
            "output": "/out" if contained else str(output), "import_roots": self.import_roots,
            "limits": {**self.config.model_dump(), "timeout_seconds": effective_timeout},
            "benchmark": self.benchmark.model_dump(),
            **payload,
        }
        atomic_json(control / "request.json", request)
        os.chmod(control / "request.json", 0o444)
        request_path = "/control/request.json" if contained else str(control / "request.json")
        arguments = [request_path]
        if action == "bench" and pyperf_engine:
            destination = "/out/benchmark.json" if contained else str(output / "benchmark.json")
            arguments = [
                "--request", request_path, "--processes", "1",
                "--values", str(self.benchmark.values_per_process),
                "--warmups", str(self.benchmark.warmups),
                "--min-time", str(self.benchmark.min_time_seconds),
                "--output", destination, "--quiet",
                "--inherit-environ", ",".join(HASH_ENV),
            ]
        name = f"llmopt-{uuid.uuid4().hex}"
        if docker:
            command = docker_command(
                self.config.model_copy(update={"image": self.image_id or self.config.image}),
                name=name, project=project, control=control,
                output=output, action=action, arguments=arguments, pyperf_engine=pyperf_engine,
                **({"hash_seed": hash_seed} if hash_seed is not None else {}),
            )
            environment = dict(os.environ)
        elif self.config.backend == "apptainer":
            assert self.apptainer is not None
            command = apptainer_command(
                self.config, executable=self.apptainer, project=project, control=control,
                output=output, action=action, arguments=arguments, pyperf_engine=pyperf_engine,
                **({"hash_seed": hash_seed} if hash_seed is not None else {}),
            )
            environment = apptainer_environment()
        else:
            module = "llmopt.runtime.bench" if action == "bench" and pyperf_engine else "llmopt.runtime.worker"
            command = [self.config.python or sys.executable, "-s", "-B", "-m", module, *arguments]
            environment = worker_environment(home, hash_seed)
        self.store.event("worker.started", job=job.name, action=action,
                         **({"hash_seed": hash_seed} if hash_seed is not None else {}))
        try:
            completed = run_process(
                command, cwd=home, env=environment, timeout=effective_timeout,
                output_limit=self.config.output_limit_bytes,
                stdout_path=job / "stdout.log", stderr_path=job / "stderr.log",
            )
        finally:
            if docker:
                try:
                    subprocess.run(
                        ["docker", "rm", "--force", name], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, timeout=10, check=False,
                    )
                except (OSError, subprocess.SubprocessError):
                    pass
        self.store.event(
            "worker.finished", job=job.name, returncode=completed.returncode,
            elapsed_seconds=completed.elapsed_seconds,
        )
        result_path = output / ("benchmark.json" if action == "bench" and pyperf_engine else "result.json")
        if completed.returncode:
            detail = (completed.stderr or completed.stdout)[-4000:]
            code = completed.returncode
            # A kill by a signal (container backends report 128 + n) is a resource limit (memory,
            # CPU time); otherwise the worker's own classification of the exception that ended it.
            signal = -code if code < 0 else code - 128 if contained and code > 128 else None
            kind = "limit" if signal is not None else _reported_kind(result_path, self.config.output_limit_bytes)
            raise ExecutionError(f"{action} worker failed ({code}): {detail}", kind=kind, signal=signal)
        if result_path.is_symlink() or not result_path.is_file():
            raise ExecutionError(f"Missing or invalid worker output in {job.name}.", kind="crash")
        if result_path.stat().st_size > self.config.output_limit_bytes:
            raise ExecutionError("Worker result exceeds output limit.", kind="limit")
        try:
            if action == "bench" and pyperf_engine:
                import pyperf

                benchmark = pyperf.Benchmark.load(str(result_path))
                values = list(benchmark.get_values())
                if len(values) != self.benchmark.values_per_process:
                    raise ExecutionError("Unexpected number of pyperf measurement values.")
                return {
                    "seconds": statistics.median(values), "values": values,
                    "metadata": benchmark.get_metadata(),
                    "artifact": str(result_path.relative_to(self.store.root)),
                }
            response = json.loads(result_path.read_text(encoding="utf-8"))
            if not isinstance(response, dict):
                raise ExecutionError("Expected a worker result object.")
            if response.get("ok") is not True:
                raise ExecutionError(str(response.get("error", "Unknown worker error")),
                                     kind="limit" if response.get("kind") == "limit" else "crash")
            if not isinstance(response.get("data"), dict):
                raise ExecutionError("Expected a worker data object.")
            data = cast(dict[str, Any], response["data"])
            data["job"] = str(job.relative_to(self.store.root))
            if action == "bench":
                data["artifact"] = str(result_path.relative_to(self.store.root))
            if action == "checks":
                data["stdout"] = completed.stdout[-4000:]
                data["stderr"] = completed.stderr[-4000:]
            return data
        except (ValueError, KeyError, TypeError) as exc:
            raise ExecutionError(f"Invalid worker result in {job.name}: {exc}") from exc
