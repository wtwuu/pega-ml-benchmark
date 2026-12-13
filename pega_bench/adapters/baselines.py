"""Synthetic baselines: they exist to prove the metric maths, not to model anything."""

from __future__ import annotations

import hashlib

from pega_bench.adapters.base import GenResult, ModelAdapter, ScoreResult

LETTERS = ["A", "B", "C", "D"]


class RandomBaselineAdapter(ModelAdapter):
    """Uniform random choice, seeded — the sanity floor (SPEC §6)."""

    backend = "synthetic"
    scoring_mode = "synthetic"
    supports_logprob = False

    def __init__(self, key: str = "random_baseline", seed: int = 20261213):
        self.key = key
        self.seed = seed
        # The seed is part of the cache identity, so changing it cannot reuse old answers.
        self.metadata = {
            "synthetic": True,
            "seed": seed,
            "distribution": "uniform",
            "requested_revision": f"seed-{seed}",
        }

    def prepare(self) -> None:
        return None

    def _answer(self, prompt: str) -> str:
        """Deterministic per (seed, question): resume and cache can never shift the draw.

        A stateful RNG made the answer depend on *how many* items had been processed,
        so an interrupted run resumed to a different random sequence (E8).
        """
        digest = hashlib.sha256(f"{self.seed}:{prompt}".encode()).digest()
        return LETTERS[digest[0] % 4]

    def score_choices(self, prompt, choices) -> ScoreResult | None:
        # Uniform over four letters == uniform softmax over fixed ids.
        return ScoreResult(scores=[0.25, 0.25, 0.25, 0.25], margin=0.0)

    def generate(self, prompt: str, max_tokens: int) -> GenResult:
        return GenResult(text=self._answer(prompt), tokens_in=0, tokens_out=1)


class MajorityBaselineAdapter(ModelAdapter):
    """Always answers one letter, chosen from the dev split (weak floor).

    The letter is decided upstream from dev labels and passed in; this adapter never
    reads the evaluation sample, so test labels cannot leak into the baseline.
    """

    backend = "synthetic"
    scoring_mode = "synthetic"
    supports_logprob = False

    def __init__(
        self,
        key: str = "majority_baseline",
        letter: str = "A",
        source_split: str = "config",
        label_counts: dict | None = None,
    ):
        self.key = key
        self.letter = letter.upper()
        self.source_split = source_split
        self.label_counts = dict(label_counts) if label_counts else None
        self.metadata = {
            "synthetic": True,
            "letter": self.letter,
            "selected_letter": self.letter,
            "source_split": source_split,
            "label_counts": self.label_counts,
        }

    def generate(self, prompt: str, max_tokens: int) -> GenResult:
        return GenResult(text=self.letter, tokens_in=0, tokens_out=1)
