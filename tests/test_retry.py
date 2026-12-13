"""Remote-adapter retry semantics: 429 -> success, exhaustion, bad requests (E5/E6, AC-09/10)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pega_bench.adapters.base import AdapterError
from pega_bench.adapters import openai_compat
from pega_bench.adapters.openai_compat import OpenAICompatAdapter, classify_error


class FakeRateLimit(Exception):
    status_code = 429


class FakeServerError(Exception):
    status_code = 503


class FakeBadRequest(Exception):
    status_code = 400


class FakeTimeout(Exception):
    pass


def ok_response(text=" B"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=1),
    )


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.completions = SimpleNamespace(create=self._create)
        self.chat = SimpleNamespace(completions=self.completions)
        self.calls = 0

    def _create(self, **kwargs):
        action = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(action, Exception):
            raise action
        return action


def build(script, **kwargs):
    adapter = OpenAICompatAdapter(
        key="remote",
        model="m",
        base_url="https://example.test/v1",
        timeout_s=5,
        max_retries=kwargs.pop("max_retries", 3),
        request_budget=kwargs.pop("request_budget", 100),
    )
    adapter._client = FakeClient(script)
    return adapter


def test_two_429_then_success_uses_three_attempts(monkeypatch):
    monkeypatch.setattr(openai_compat.time, "sleep", lambda *_: None)
    adapter = build([FakeRateLimit("429"), FakeRateLimit("429"), ok_response()])
    result = adapter.generate("prompt", 8)
    assert result.text == "B"
    assert adapter._client.calls == 3
    assert adapter.calls == 3


def test_exhausted_retries_raise_rate_limited(monkeypatch):
    monkeypatch.setattr(openai_compat.time, "sleep", lambda *_: None)
    adapter = build([FakeRateLimit("429")], max_retries=2)
    with pytest.raises(AdapterError) as excinfo:
        adapter.generate("prompt", 8)
    assert excinfo.value.error_type == "rate_limited"
    assert adapter._client.calls == 3  # 1 initial + 2 retries, never more


def test_client_error_is_not_retried(monkeypatch):
    monkeypatch.setattr(openai_compat.time, "sleep", lambda *_: None)
    adapter = build([FakeBadRequest("400")])
    with pytest.raises(AdapterError) as excinfo:
        adapter.generate("prompt", 8)
    assert excinfo.value.error_type == "http_error"
    assert adapter._client.calls == 1


def test_server_error_is_retried(monkeypatch):
    monkeypatch.setattr(openai_compat.time, "sleep", lambda *_: None)
    adapter = build([FakeServerError("503"), ok_response("A")])
    assert adapter.generate("prompt", 8).text == "A"
    assert adapter._client.calls == 2


def test_budget_exhaustion_raises_before_calling_out():
    adapter = build([ok_response()], request_budget=0)
    with pytest.raises(AdapterError) as excinfo:
        adapter.generate("prompt", 8)
    assert excinfo.value.error_type == "budget_exhausted"
    assert adapter._client.calls == 0


def test_timeout_is_classified_as_retryable():
    assert classify_error(FakeTimeout()) == ("timeout", True)


def test_unknown_error_is_not_retryable():
    assert classify_error(RuntimeError("?")) == ("adapter_error", False)


def test_empty_content_is_returned_as_empty_string_not_an_exception():
    adapter = build([ok_response(None)])
    assert adapter.generate("prompt", 8).text == ""
