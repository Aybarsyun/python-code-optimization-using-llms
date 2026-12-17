from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from llmopt.errors import ConfigurationError, ProviderError
from llmopt.models import ModelReply, ProviderConfig
from llmopt.providers.base import messages, proposal_schema


SMALL_FILE_BYTES = 50_000_000


def _redact(text: str, secret: str | None) -> str:
    return text.replace(secret, "[redacted]") if secret else text


def _body_excerpt(body: bytes | bytearray, status: int, secret: str | None, limit: int = 500) -> str:
    """The start of an error response body, e.g. vLLM's reason for a 400.

    Never for authentication failures, and with the API key removed: a server may echo it.
    """
    if status in (401, 403):
        return ""
    text = bytes(body[:limit * 4]).decode("utf-8", errors="replace").strip()
    text = _redact(text, secret)
    return f" Response: {text[:limit]}" if text else ""


def describe_model_directory(root: Path) -> dict[str, Any]:
    """Names and sizes of model files, with SHA-256 for files under 50 MB."""
    files = []
    for path in sorted(item for item in root.iterdir() if item.is_file()):
        size = path.stat().st_size
        entry: dict[str, Any] = {"name": path.name, "bytes": size}
        if size <= SMALL_FILE_BYTES:
            entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        files.append(entry)
    return {"path": str(root), "files": files, "total_bytes": sum(item["bytes"] for item in files)}


class ChatCompletionsProvider:
    def __init__(self, config: ProviderConfig, client: httpx.Client | None = None) -> None:
        self.config = config
        try:
            parsed = urlparse(config.base_url)
            # urllib delays port validation until this property is read. Also
            # validate with the parser that the HTTP transport actually uses.
            _ = parsed.port
            url = httpx.URL(config.base_url)
            local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        except (ValueError, httpx.InvalidURL) as exc:
            raise ConfigurationError("Set a valid provider.base_url, including its host and port.") from exc
        if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
            raise ConfigurationError("Provider URLs require HTTPS, except loopback HTTP endpoints.")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ConfigurationError("Provider base_url must not contain credentials, queries, or fragments.")
        if not parsed.hostname or not url.host or not config.model:
            raise ConfigurationError("Set provider.model and a valid provider.base_url.")
        self.key = os.environ.get(config.api_key_env)
        if not self.key and not local:
            raise ConfigurationError(f"Missing environment variable: {config.api_key_env}")
        self.client = client or httpx.Client(timeout=config.timeout_seconds, trust_env=False)
        self.owns_client = client is None

    def generate(
        self, context: dict[str, Any], feedback: list[dict[str, Any]], *, timeout: float,
    ) -> ModelReply:
        return self.complete(messages(context, feedback), timeout=timeout)

    def complete(
        self, request_messages: list[dict[str, str]], *, timeout: float, structured: bool = True,
    ) -> ModelReply:
        """Send prepared messages. ``structured`` asks for the configured JSON proposal format;
        without it the reply is free text (the COFFE generation baseline). Same token limit,
        timeout and retries either way."""
        started = time.monotonic()
        payload: dict[str, Any] = {
            "model": self.config.model, "messages": request_messages,
            self.config.token_parameter: self.config.max_output_tokens,
        }
        if structured and self.config.response_format == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "optimization_patch", "strict": True, "schema": proposal_schema()},
            }
        elif structured:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        error = "Provider request failed."
        attempts = 0
        for attempt in range(self.config.retries + 1):
            remaining = min(timeout, self.config.timeout_seconds) - (time.monotonic() - started)
            if remaining <= 0:
                break
            attempts += 1
            try:
                with self.client.stream(
                    "POST", f"{self.config.base_url.rstrip('/')}/chat/completions",
                    json=payload, headers=headers, timeout=remaining, follow_redirects=False,
                ) as response:
                    chunks = bytearray()
                    for chunk in response.iter_bytes():
                        if time.monotonic() - started > min(timeout, self.config.timeout_seconds):
                            raise ProviderError("Provider response exceeded the request time budget.")
                        chunks.extend(chunk)
                        if len(chunks) > 2_000_000:
                            raise ProviderError("Provider response exceeds the 2 MB limit.")
                    status = response.status_code
                    request_id = response.headers.get("x-request-id")
                    if status == 429 or status >= 500:
                        error = (f"Provider returned HTTP {status}; usage for failed requests is unknown."
                                 f"{_body_excerpt(chunks, status, self.key)}")
                        retry_after = response.headers.get("retry-after", "")
                    elif status >= 300:
                        return ModelReply(
                            text="", model=self.config.model or "unknown", request_id=request_id,
                            transport_attempts=attempts, elapsed_seconds=time.monotonic() - started,
                            error=(f"Provider returned HTTP {status}; inspect model and endpoint settings."
                                   f"{_body_excerpt(chunks, status, self.key)}"),
                        )
                    else:
                        return self._parse(bytes(chunks), request_id, attempts, started)
            except httpx.HTTPError as exc:
                # Timeouts, connection failures and undecodable bodies alike. The exception type
                # tells a generation that outran the timeout from a server that is not running.
                error = ("Provider transport failed; usage for unsuccessful requests is unknown. "
                         f"{type(exc).__name__}: {_redact(str(exc)[:300], self.key)}")
                retry_after = ""
            if attempt < self.config.retries:
                remaining = min(timeout, self.config.timeout_seconds) - (time.monotonic() - started)
                delay = min(float(retry_after), 10) if retry_after.replace(".", "", 1).isdigit() else 2**attempt
                if remaining <= delay:
                    break
                time.sleep(delay)
        if attempts == 0:
            raise ProviderError("Provider request time budget expired before a request could be sent.")
        return ModelReply(
            text="", model=self.config.model or "unknown", error=error,
            transport_attempts=attempts, elapsed_seconds=time.monotonic() - started,
        )

    def describe(self) -> dict[str, Any]:
        """Best-effort record of what the server is serving, for run provenance.

        Reads the OpenAI-compatible model list and, for loopback servers, vLLM's
        /version. A local model directory is summarized by file names and sizes, with
        hashes only for small files (configs, tokenizers, shard indexes): hashing tens of
        GB of weights at every run start would cost minutes. Never raises.
        """
        record: dict[str, Any] = {"base_url": self.config.base_url, "configured_model": self.config.model}
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        try:
            response = self.client.get(
                f"{self.config.base_url.rstrip('/')}/models", headers=headers, timeout=10,
                follow_redirects=False,
            )
            response.raise_for_status()
            listed = response.json().get("data", [])
            entries = [item for item in listed if isinstance(item, dict) and item.get("id") == self.config.model]
            record["models_listed"] = len(listed)
            record["model"] = {
                key: entries[0].get(key) for key in ("id", "root", "parent", "owned_by", "max_model_len")
            } if entries else None
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            record["model"] = None
            record["models_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        parsed = urlparse(self.config.base_url)
        if parsed.hostname in {"localhost", "127.0.0.1", "::1"}:
            try:
                response = self.client.get(
                    f"{parsed.scheme}://{parsed.netloc}/version", timeout=5, follow_redirects=False,
                )
                if response.status_code == 200:
                    record["server_version"] = response.json().get("version")
            except (httpx.HTTPError, ValueError, AttributeError):
                record["server_version"] = None
            root = (record.get("model") or {}).get("root")
            if isinstance(root, str) and Path(root).is_dir():
                record["weights"] = describe_model_directory(Path(root))
        return record

    def _parse(self, raw: bytes, request_id: str | None, attempts: int, started: float) -> ModelReply:
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError("Expected a response object.")
            choices = body.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ValueError("Expected a nonempty choices array.")
            choice = choices[0]
            message = choice.get("message")
            if not isinstance(message, dict):
                raise ValueError("Expected a message object.")
            content = message.get("content") or ""
            if not isinstance(content, str):
                raise ValueError("Non-text completion.")
            # JSON escapes can decode to lone surrogates, which no UTF-8 file can store.
            content = content.encode("utf-8", "replace").decode("utf-8")
            usage = body.get("usage") or {}
            if not isinstance(usage, dict):
                raise ValueError("Expected a token usage object.")
            model = body.get("model", self.config.model)
            if not isinstance(model, str) or not model:
                raise ValueError("Expected a nonempty model name.")
            reason = choice.get("finish_reason")
            error = None
            if message.get("refusal"):
                error = "Model refused the optimization request."
            elif reason != "stop":
                error = f"Completion was not complete (finish_reason={reason!r})."
            elif not content.strip():
                # A reasoning parser can move the whole reply into reasoning_content; say so
                # instead of letting it look like a malformed proposal.
                reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
                error = ("Completion has no content"
                         + (f" (reasoning only, {len(reasoning)} characters)." if isinstance(reasoning, str)
                            and reasoning else "."))
            return ModelReply(
                text=content, model=model,
                input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                request_id=request_id, transport_attempts=attempts,
                elapsed_seconds=time.monotonic() - started, error=error,
            )
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise ProviderError("Provider returned an invalid Chat Completions response.") from exc

    def close(self) -> None:
        if self.owns_client:
            self.client.close()
