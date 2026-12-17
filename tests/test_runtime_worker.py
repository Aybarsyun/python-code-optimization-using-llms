from pathlib import Path
from types import SimpleNamespace

import pytest

from llmopt.runtime.worker import execute


@pytest.fixture
def work_request(tmp_path):
    return {
        "action": "observe", "project": str(tmp_path), "import_roots": ["."],
        "adapter": str(tmp_path / "adapter.py"), "case": {"params": {"n": 2}},
    }


def test_observer_receives_task_parameters(work_request, monkeypatch):
    monkeypatch.setattr("llmopt.runtime.worker.configure_project", lambda _: Path(work_request["project"]))
    adapter = SimpleNamespace(observe=lambda project, params: [str(project), params])
    monkeypatch.setattr("llmopt.runtime.worker.load_adapter", lambda _: adapter)
    assert execute(work_request)["observation"][1] == {"n": 2}


def test_invalid_prepare_is_rejected(work_request, monkeypatch):
    monkeypatch.setattr("llmopt.runtime.worker.configure_project", lambda _: Path(work_request["project"]))
    monkeypatch.setattr("llmopt.runtime.worker.load_adapter", lambda _: SimpleNamespace(prepare=lambda *_: 1))
    with pytest.raises(TypeError, match="zero-argument callable"):
        execute({**work_request, "action": "bench"})


def test_memory_worker_records_method(work_request, monkeypatch):
    monkeypatch.setattr("llmopt.runtime.worker.configure_project", lambda _: Path(work_request["project"]))
    monkeypatch.setattr("llmopt.runtime.worker.load_adapter", lambda _: SimpleNamespace(prepare=lambda *_: lambda: [1]))
    result = execute({**work_request, "action": "memory"})
    assert result["peak_rss_bytes"] > 0
    assert result["method"] in {"proc-status-VmHWM", "getrusage-ru_maxrss"}
    assert "excludes child" in result["scope"]
