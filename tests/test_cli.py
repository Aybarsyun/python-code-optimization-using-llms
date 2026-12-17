import json

import pytest

from llmopt.cli import main
from llmopt.models import RunResult
from llmopt.reporting import aggregate_runs
from llmopt.storage import atomic_json


def test_validate_command(task, capsys):
    assert main(["validate", str(task.manifest)]) == 0
    assert "Valid:" in capsys.readouterr().out


def test_validate_missing_file(tmp_path, capsys):
    assert main(["validate", str(tmp_path / "missing.toml")]) == 2
    assert "error:" in capsys.readouterr().err


def test_report_command(tmp_path, capsys):
    (tmp_path / "report.md").write_text("# Result\nunchanged\n")
    assert main(["report", str(tmp_path)]) == 0
    assert "unchanged" in capsys.readouterr().out


def test_report_missing_file(tmp_path, capsys):
    assert main(["report", str(tmp_path)]) == 2
    assert "error:" in capsys.readouterr().err


def test_aggregate_preserves_failures(tmp_path, capsys):
    paths = []
    for status in ("unchanged", "error", "interrupted"):
        path = tmp_path / status / "result.json"
        result = RunResult(task=status, status=status, reason="fixture", elapsed_seconds=1)
        atomic_json(path, result.model_dump())
        paths.append(str(path))
    destination = tmp_path / "summary.csv"
    assert main(["aggregate", *paths, "--output", str(destination)]) == 0
    assert destination.read_text().count("\n") == 4
    for status in ("unchanged", "error", "interrupted"):
        assert status in destination.read_text()


@pytest.mark.parametrize("status,exit_code", [("unchanged", 0), ("error", 2), ("interrupted", 130)])
@pytest.mark.parametrize("mode", ["independent", "diverse"])
def test_run_flags_and_exit_codes(task, tmp_path, monkeypatch, capsys, status, exit_code, mode):
    captured = {}

    class StubOptimizer:
        def __init__(self, task, config, output, **kwargs):
            captured.update(config=config, output=output, **kwargs)

        def run(self):
            return RunResult(task="test", status=status, reason="fixture", elapsed_seconds=1)

    monkeypatch.setattr("llmopt.cli.Optimizer", StubOptimizer)
    output = tmp_path / "run"
    code = main([
        "run", str(task.manifest), "--backend", "local", "--allow-unsafe-local",
        "--provider", "chat-completions", "--model", "test-model",
        "--base-url", "http://localhost:8000/v1", "--mode", mode,
        "--candidates", "2", "--seed", "7", "--no-profile", "--output", str(output),
    ])
    assert code == exit_code
    assert captured["allow_unsafe_local"]
    config = captured["config"]
    assert config.provider.model == "test-model"
    assert config.search.mode == mode
    assert config.search.max_candidates == 2
    assert config.search.seed == 7
    assert not config.search.profile
    streams = capsys.readouterr()
    assert "not a security sandbox" in streams.err
    assert json.loads(streams.out)["status"] == status


def test_run_invalid_candidate_count(task, capsys):
    assert main(["run", str(task.manifest), "--candidates", "0"]) == 2
    assert "error:" in capsys.readouterr().err


def test_aggregate_missing_result_fails(tmp_path):
    with pytest.raises(OSError):
        aggregate_runs([tmp_path / "missing.json"], tmp_path / "summary.csv")
    assert not (tmp_path / "summary.csv").exists()
