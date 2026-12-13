"""Adapter contract shared by every backend (SPEC §6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ScoringMode = Literal["logprob", "generate"]

ERROR_TYPES = (
    "timeout",
    "rate_limited",
    "http_error",
    "empty_response",
    "adapter_error",
    "budget_exhausted",
    "context_overflow",
)


class AdapterUnavailable(Exception):
    """Adapter cannot run in this environment.

    `fatal=False` (missing API key, offline-disabled remote) => the runner marks the
    model `skipped` and continues (SPEC §8). `fatal=True` (missing or corrupt local
    weights) => preflight failure, exit 4 (E14).
    """

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


class AdapterAborted(Exception):
    """Persistent OOM: abort this model only, keep the run going (E15)."""

class AdapterError(Exception):
    """Inference-level failure. Retryability is a property of the transport."""

    def __init__(self, error_type: str, message: str, retryable: bool = False):
        if error_type not in ERROR_TYPES:
            raise ValueError(f"unknown error_type: {error_type}")
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.retryable = retryable


@dataclass
class GenResult:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_thinking: int = 0          # reasoning tokens billed outside the visible answer
    model_version: str | None = None  # what the endpoint says actually served the request


@dataclass
class ScoreResult:
    scores: list[float]
    tokens_in: int = 0
    margin: float | None = None
    token_ids: list[int] = field(default_factory=list)


class ModelAdapter:
    """Base class. Subclasses must set `key`, `backend`, `scoring_mode`."""

    key: str = "base"
    backend: str = "base"
    scoring_mode: ScoringMode = "generate"
    supports_logprob: bool = False
    metadata: dict[str, Any] = {}
    last_attempts: int = 1  # transport attempts for the most recent item

    # -- lifecycle ---------------------------------------------------------
    def prepare(self) -> None:  # pragma: no cover - trivial
        return None

    def close(self) -> None:  # pragma: no cover - trivial
        return None

    # -- capabilities ------------------------------------------------------
    def score_choices(self, prompt: str, choices: list[str]) -> ScoreResult | None:
        return None

    def generate(self, prompt: str, max_tokens: int) -> GenResult:  # pragma: no cover
        raise NotImplementedError

    # -- helpers -----------------------------------------------------------
    def effective_mode(self) -> ScoringMode:
        return "logprob" if self.supports_logprob and self.scoring_mode == "logprob" else "generate"

    def record_metadata(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "backend": self.backend,
            "scoring_mode": self.scoring_mode,
            "supports_logprob": self.supports_logprob,
            "effective_mode": self.effective_mode(),
            **self.metadata,
        }
