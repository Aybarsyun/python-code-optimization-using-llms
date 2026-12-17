import json

import httpx
import pytest

from llmopt.errors import ConfigurationError, ProviderError
from llmopt.models import ProviderConfig
from llmopt.providers.base import messages, proposal_schema
from llmopt.providers.chat import ChatCompletionsProvider
from llmopt.providers.replay import ReplayProvider


def response_body(content='{"rationale":"x","edits":[]}', finish="stop"):
    return {
        "model": "test-model", "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 31, "completion_tokens": 17},
    }


def provider(monkeypatch, handler, **overrides):
    monkeypatch.setenv("TEST_API_KEY", "secret-value")
    config = ProviderConfig(kind="chat-completions", model="test-model", api_key_env="TEST_API_KEY", **overrides)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return ChatCompletionsProvider(config, client=client)


def test_http_payload_and_usage(monkeypatch):
    captured = []

    def handler(request):
        captured.append(request)
        return httpx.Response(200, json=response_body(), headers={"x-request-id": "req-1"})

    model = provider(monkeypatch, handler)
    reply = model.generate({"files": []}, [], timeout=10)
    payload = json.loads(captured[0].content)
    assert captured[0].headers["authorization"] == "Bearer secret-value"
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert json.loads(payload["messages"][1]["content"])["response_schema"] == proposal_schema()
    assert "temperature" not in payload
    assert reply.input_tokens == 31
    assert reply.output_tokens == 17
    assert reply.request_id == "req-1"
    assert "secret-value" not in reply.model_dump_json()


def test_retry_transient_failure(monkeypatch):
    responses = [httpx.Response(503), httpx.Response(200, json=response_body())]
    monkeypatch.setattr("llmopt.providers.chat.time.sleep", lambda _: None)
    model = provider(monkeypatch, lambda _: responses.pop(0), retries=1)
    result = model.generate({}, [], timeout=10)
    assert result.transport_attempts == 2
    assert result.error is None


def test_nonretryable_failure(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(401, text="secret-value")

    result = provider(monkeypatch, handler).generate({}, [], timeout=10)
    assert len(calls) == 1
    assert "HTTP 401" in result.error
    assert "secret-value" not in result.model_dump_json()


def test_incomplete_response_retains_usage(monkeypatch):
    model = provider(monkeypatch, lambda _: httpx.Response(200, json=response_body(finish="length")))
    result = model.generate({}, [], timeout=10)
    assert result.error
    assert result.input_tokens == 31


def test_transport_failure_has_unknown_usage(monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("timeout", request=request)

    result = provider(monkeypatch, handler, retries=0).generate({}, [], timeout=1)
    assert result.error
    assert result.input_tokens is None


def test_json_mode_and_alternate_token_parameter(monkeypatch):
    captured = []

    def handler(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json=response_body())

    model = provider(monkeypatch, handler, response_format="json_object", token_parameter="max_tokens")
    model.generate({}, [], timeout=10)
    assert captured[0]["response_format"] == {"type": "json_object"}
    assert "max_tokens" in captured[0]
    assert "max_completion_tokens" not in captured[0]
    prompt = json.loads(captured[0]["messages"][1]["content"])
    assert prompt["response_schema"] == proposal_schema()
    assert prompt["response_schema"]["required"] == ["rationale", "edits"]
    assert captured[0]["messages"] == messages({}, [])


def test_invalid_provider_json(monkeypatch):
    model = provider(monkeypatch, lambda _: httpx.Response(200, text="not json"))
    with pytest.raises(ProviderError):
        model.generate({}, [], timeout=10)


@pytest.mark.parametrize("url", [
    "http://example.com/v1", "ftp://example.com/v1", "https://key:secret@example.com/v1",
    "https://example.com/v1?key=secret", "https://example.com/v1#secret",
])
def test_invalid_endpoint_rejected(url):
    with pytest.raises(ConfigurationError):
        ChatCompletionsProvider(ProviderConfig(kind="chat-completions", model="m", base_url=url))


def test_loopback_does_not_require_key(monkeypatch):
    monkeypatch.delenv("MISSING", raising=False)
    model = ChatCompletionsProvider(ProviderConfig(
        kind="chat-completions", model="local", base_url="http://127.0.0.1:8000/v1", api_key_env="MISSING",
    ))
    model.close()


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("MISSING", raising=False)
    with pytest.raises(ConfigurationError, match="Missing environment"):
        ChatCompletionsProvider(ProviderConfig(kind="chat-completions", model="m", api_key_env="MISSING"))


def test_replay_exhaustion(tmp_path):
    path = tmp_path / "replay.json"
    path.write_text('[{"rationale":"fixture","edits":[]}]')
    model = ReplayProvider(path)
    assert model.generate({}, [], timeout=1).model == "replay/manual-fixtures"
    with pytest.raises(ProviderError, match="exhausted"):
        model.generate({}, [], timeout=1)


def test_empty_replay_rejected(tmp_path):
    path = tmp_path / "replay.json"
    path.write_text("[]")
    with pytest.raises(ConfigurationError):
        ReplayProvider(path)


@pytest.mark.parametrize("body", [
    [], None, {"choices": []}, {"choices": [None]},
    {"choices": [{"message": "not-an-object"}]},
    {"choices": [{"message": {"content": []}, "finish_reason": "stop"}], "usage": [1]},
])
def test_malformed_response_shapes_are_provider_errors(monkeypatch, body):
    model = provider(monkeypatch, lambda _: httpx.Response(200, json=body))
    with pytest.raises(ProviderError, match="invalid Chat Completions response"):
        model.generate({}, [], timeout=10)


def test_client_error_keeps_the_servers_reason_without_the_key(monkeypatch):
    body = {"error": {"message": "This model's maximum context length is 16384 tokens (key secret-value)"}}
    result = provider(monkeypatch, lambda _: httpx.Response(400, json=body)).generate({}, [], timeout=10)
    assert "HTTP 400" in result.error and "maximum context length is 16384" in result.error
    assert "secret-value" not in result.model_dump_json()


@pytest.mark.parametrize("failure", [
    httpx.ReadTimeout("generation outran the timeout"),
    httpx.ConnectError("connection refused"),
    httpx.DecodingError("malformed gzip body"),
])
def test_transport_failures_name_their_cause_and_never_escape(monkeypatch, failure):
    def handler(request):
        raise failure

    monkeypatch.setattr("llmopt.providers.chat.time.sleep", lambda _: None)  # retry backoff
    result = provider(monkeypatch, handler).generate({}, [], timeout=10)
    assert result.text == ""
    assert type(failure).__name__ in result.error


def test_reasoning_only_reply_is_an_error_not_an_empty_proposal(monkeypatch):
    body = response_body(content=None)
    body["choices"][0]["message"]["reasoning_content"] = "Let me think about the loop..."
    result = provider(monkeypatch, lambda _: httpx.Response(200, json=body)).generate({}, [], timeout=10)
    assert result.error == "Completion has no content (reasoning only, 30 characters)."
    assert result.input_tokens == 31


def test_lone_surrogate_in_a_reply_cannot_break_run_storage(monkeypatch):
    raw = json.dumps(response_body(content="x")).replace('"x"', '"bad \\ud800 text"')
    result = provider(monkeypatch, lambda _: httpx.Response(200, content=raw.encode())).generate({}, [], timeout=10)
    result.text.encode("utf-8")
    assert result.text == "bad ? text"
