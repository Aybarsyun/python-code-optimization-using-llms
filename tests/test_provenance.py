import json

import httpx

from llmopt.models import ProviderConfig
from llmopt.provenance import SLURM_KEYS, host_record, source_revision
from llmopt.providers.chat import ChatCompletionsProvider, describe_model_directory


def local_provider(handler, base_url="http://127.0.0.1:8000/v1"):
    config = ProviderConfig(kind="chat-completions", model="org/model-31B", base_url=base_url)
    return ChatCompletionsProvider(config, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_describe_records_the_served_model_and_server_version(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "config.json").write_text('{"layers": 1}')
    (weights / "model.safetensors").write_bytes(b"\0" * 64)

    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [
                {"id": "other", "root": "/elsewhere"},
                {"id": "org/model-31B", "root": str(weights), "max_model_len": 16384, "owned_by": "vllm"},
            ]})
        if request.url.path == "/version":
            return httpx.Response(200, json={"version": "0.19.1"})
        return httpx.Response(404)

    record = local_provider(handler).describe()
    assert record["model"]["id"] == "org/model-31B"
    assert record["model"]["max_model_len"] == 16384
    assert record["models_listed"] == 2
    assert record["server_version"] == "0.19.1"
    files = {item["name"]: item for item in record["weights"]["files"]}
    assert files["config.json"]["sha256"] and files["model.safetensors"]["bytes"] == 64


def test_describe_never_raises_when_the_server_is_unreachable():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    record = local_provider(handler).describe()
    assert record["model"] is None
    assert "ConnectError" in record["models_error"]
    assert record["server_version"] is None


def test_large_weight_files_are_sized_but_not_hashed(tmp_path, monkeypatch):
    monkeypatch.setattr("llmopt.providers.chat.SMALL_FILE_BYTES", 10)
    (tmp_path / "small.json").write_text("{}")
    (tmp_path / "big.safetensors").write_bytes(b"\0" * 100)
    files = {item["name"]: item for item in describe_model_directory(tmp_path)["files"]}
    assert "sha256" in files["small.json"]
    assert "sha256" not in files["big.safetensors"]


def test_host_record_keeps_only_listed_slurm_variables(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "example-batch")
    monkeypatch.setenv("SLURM_SECRET_TOKEN", "do-not-record")
    record = host_record()
    assert record["slurm"] == {"SLURM_JOB_ID": "123", "SLURM_JOB_PARTITION": "example-batch"}
    assert set(record["slurm"]) <= set(SLURM_KEYS)
    assert record["hostname"]


def test_source_revision_outside_a_repository_is_none(tmp_path):
    assert source_revision(tmp_path) is None


def test_run_writes_host_provenance(task, config, tmp_path, good_proposal):
    from conftest import FakeExecutor, FakeProvider
    from llmopt.optimizer import Optimizer

    Optimizer(
        task, config, tmp_path / "run", executor=FakeExecutor(), provider=FakeProvider([good_proposal]),
    ).run()
    host = json.loads((tmp_path / "run/host.json").read_text())
    for key in ("hostname", "host_cpu_affinity", "slurm", "llmopt_source"):
        assert key in host
    # Fake providers have no describe(); no model-server record is invented.
    assert not (tmp_path / "run/model-server.json").exists()
