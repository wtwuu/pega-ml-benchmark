"""OpenAI-compatible remote adapter (Gemini free tier, OpenRouter, Groq, ...).

Retry/backoff/budget live here and nowhere else: a local inference failure is
deterministic, retrying it would only burn wall-clock (SPEC §8, R1-3).
"""

from __future__ import annotations

import os
import time

from pega_bench.adapters.base import (
    AdapterError,
    AdapterUnavailable,
    GenResult,
    ModelAdapter,
    ScoreResult,
)


def classify_error(exc: Exception) -> tuple[str, bool]:
    """Map an SDK/transport exception to (error_type, retryable).

    Deliberately name/attribute based rather than `isinstance`-based: the free-tier
    SDKs differ in exception hierarchies and we do not want a retry policy that breaks
    when a vendor bumps a major version.
    """
    name = type(exc).__name__.lower()
    status = getattr(exc, "status_code", None)
    if status == 429 or "ratelimit" in name:
        return "rate_limited", True
    if "timeout" in name:
        return "timeout", True
    if isinstance(status, int):
        return "http_error", 500 <= status < 600
    if "connection" in name or "apiconnection" in name:
        return "http_error", True
    return "adapter_error", False


class OpenAICompatAdapter(ModelAdapter):
    backend = "openai_compat"
    scoring_mode = "generate"
    supports_logprob = False

    def __init__(
        self,
        key: str,
        model: str,
        base_url: str,
        api_key_env: str = "GEMINI_API_KEY",
        timeout_s: float = 60.0,
        max_retries: int = 3,
        request_budget: int = 500,
        offline: bool = False,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        min_interval_s: float = 0.0,
    ):
        self.key = key
        self.model = model
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.request_budget = request_budget
        self.offline = offline
        self.calls = 0
        # Backend-specific inference settings. `max_tokens` overrides decoding.max_tokens for
        # this model only (reasoning models spend the budget on thinking); recorded in metadata
        # and in the cache identity so they can never be replayed under other settings.
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.min_interval_s = float(min_interval_s)
        self._last_call = 0.0
        self.metadata = {
            "model_id": model,
            "base_url": base_url,
            "max_tokens_override": max_tokens,
            "reasoning_effort": reasoning_effort,
            "min_interval_s": self.min_interval_s,
            "requested_revision": f"{model};max_tokens={max_tokens};reasoning={reasoning_effort}",
        }

    def prepare(self) -> None:
        if self.offline:
            raise AdapterUnavailable("offline mode: remote adapters disabled")
        if not os.environ.get(self.api_key_env):
            raise AdapterUnavailable(
                f"{self.api_key_env} not set — adapter skipped by design"
            )
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise AdapterUnavailable(f"openai package missing: {exc}") from exc
        self._client = OpenAI(
            api_key=os.environ[self.api_key_env],
            base_url=self.base_url,
            timeout=self.timeout_s,
            max_retries=0,  # we own the policy
        )

    def score_choices(self, prompt: str, choices: list[str]) -> ScoreResult | None:
        return None  # remote endpoints do not expose logprobs

    def generate(self, prompt: str, max_tokens: int) -> GenResult:
        if getattr(self, "_client", None) is None:
            raise AdapterError("adapter_error", "adapter not prepared")

        last_error: AdapterError | None = None
        for attempt in range(1, self.max_retries + 2):
            if self.calls >= self.request_budget:
                raise AdapterError(
                    "budget_exhausted",
                    f"request budget {self.request_budget} exhausted",
                )
            self.calls += 1
            self.last_attempts = attempt
            wait = self.min_interval_s - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            try:
                kwargs = {}
                if self.reasoning_effort:
                    kwargs["reasoning_effort"] = self.reasoning_effort
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=max_tokens,
                    **kwargs,
                )
                text = (resp.choices[0].message.content or "").strip()
                usage = getattr(resp, "usage", None)
                tin = int(getattr(usage, "prompt_tokens", 0) or 0)
                tout = int(getattr(usage, "completion_tokens", 0) or 0)
                total = int(getattr(usage, "total_tokens", 0) or 0)
                details = getattr(usage, "completion_tokens_details", None)
                thinking = int(getattr(details, "reasoning_tokens", 0) or 0)
                if not thinking and total:
                    thinking = max(total - tin - tout, 0)
                return GenResult(
                    text=text, tokens_in=tin, tokens_out=tout, tokens_thinking=thinking,
                    model_version=getattr(resp, "model", None),
                )
            except Exception as exc:  # classified, never swallowed
                error_type, retryable = classify_error(exc)
                last_error = AdapterError(error_type, str(exc), retryable=retryable)
                if not retryable:
                    break
                time.sleep(min(2 ** (attempt - 1), 8) + 0.1 * attempt)

        raise last_error or AdapterError("adapter_error", "unknown remote failure")
