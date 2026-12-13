"""Backend-specific inference settings for the cloud adapter (Step 3)."""

from __future__ import annotations

from types import SimpleNamespace

from pega_bench.adapters.openai_compat import OpenAICompatAdapter


class FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        usage = SimpleNamespace(
            prompt_tokens=100, completion_tokens=3, total_tokens=950,
            completion_tokens_details=None,
        )
        msg = SimpleNamespace(content=" B ")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)], usage=usage, model="gemini-x-001"
        )


def make(**kw):
    a = OpenAICompatAdapter(key="g", model="gemini-x", base_url="http://x", **kw)
    a._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    return a


def test_thinking_tokens_model_version_and_settings_are_recorded():
    a = make(max_tokens=2048, reasoning_effort="low")
    out = a.generate("q", 8)
    assert out.text == "B" and out.tokens_in == 100 and out.tokens_out == 3
    assert out.tokens_thinking == 847  # total - prompt - completion
    assert out.model_version == "gemini-x-001"
    sent = a._client.chat.completions.kwargs
    assert sent["reasoning_effort"] == "low" and sent["temperature"] == 0.0
    assert a.metadata["max_tokens_override"] == 2048


def test_reasoning_effort_is_omitted_when_unset_and_identity_differs():
    a, b = make(), make(max_tokens=2048, reasoning_effort="low")
    a.generate("q", 8)
    assert "reasoning_effort" not in a._client.chat.completions.kwargs
    assert a.metadata["requested_revision"] != b.metadata["requested_revision"]
