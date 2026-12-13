"""Adapter registry: config entry -> adapter instance."""

from __future__ import annotations

from pega_bench.adapters.base import AdapterUnavailable, ModelAdapter
from pega_bench.adapters.baselines import MajorityBaselineAdapter, RandomBaselineAdapter
from pega_bench.adapters.local_hf import LocalHFAdapter
from pega_bench.adapters.mlx_lm import MLXLMAdapter
from pega_bench.adapters.openai_compat import OpenAICompatAdapter

__all__ = [
    "AdapterUnavailable",
    "ModelAdapter",
    "MajorityBaselineAdapter",
    "RandomBaselineAdapter",
    "LocalHFAdapter",
    "MLXLMAdapter",
    "OpenAICompatAdapter",
    "build_adapter",
]


def build_adapter(
    spec: dict,
    cfg: dict,
    sample: dict | None = None,
    dev_label_counts: dict | None = None,
) -> ModelAdapter:
    backend = spec["backend"]
    key = spec["key"]
    runtime = cfg["runtime"]

    if backend == "local_hf":
        return LocalHFAdapter(
            key=key,
            model_id=spec["model_id"],
            revision=spec.get("revision"),
            device=runtime.get("device", "auto"),
            max_prompt_tokens=int(runtime.get("max_prompt_tokens", 4096)),
            scoring_mode=spec.get("scoring_mode", "logprob"),
            offline=bool(runtime.get("offline")),
        )

    if backend == "mlx_lm":
        return MLXLMAdapter(
            key=key,
            model_id=spec["model_id"],
            revision=spec.get("revision"),
            max_prompt_tokens=int(runtime.get("max_prompt_tokens", 4096)),
            offline=bool(runtime.get("offline")),
        )

    if backend == "random":
        return RandomBaselineAdapter(key=key, seed=int(spec.get("seed", 20261213)))

    if backend == "majority":
        letter = spec.get("letter")
        if letter:
            return MajorityBaselineAdapter(key=key, letter=letter, source_split="config")
        source = spec.get("source_split", "dev")
        if source != "dev":
            raise ValueError(f"majority baseline source_split must be 'dev', got {source!r}")
        if not dev_label_counts or not sum(int(v) for v in dev_label_counts.values()):
            raise ValueError(
                "majority baseline needs dev-split label counts; "
                "refusing to infer a letter from the evaluation sample"
            )
        counts = {k: int(v) for k, v in dev_label_counts.items()}
        letter = max(sorted(counts), key=lambda k: counts[k])
        return MajorityBaselineAdapter(
            key=key, letter=letter, source_split="dev", label_counts=counts
        )

    if backend == "openai_compat":
        return OpenAICompatAdapter(
            key=key,
            model=spec["model"],
            base_url=spec["base_url"],
            api_key_env=spec.get("api_key_env", "GEMINI_API_KEY"),
            timeout_s=float(runtime.get("timeout_s", 60)),
            max_retries=int(runtime.get("max_retries", 3)),
            request_budget=int(runtime.get("request_budget", 500)),
            offline=bool(runtime.get("offline")),
            max_tokens=spec.get("max_tokens"),
            reasoning_effort=spec.get("reasoning_effort"),
            min_interval_s=float(spec.get("min_interval_s", 0)),
        )

    raise ValueError(f"unknown backend: {backend}")
