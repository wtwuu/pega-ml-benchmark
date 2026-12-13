"""MLX-LM adapter (Apple-silicon, 4-bit quantised weights). Generation mode only.

Uses the same chat template, greedy decoding and token cap as the local_hf adapter; the
runner's parser and prompt are unchanged. Backend/device/quantisation differ from the CPU
fp32 transformers models, so latency is NOT comparable on parameter count alone.
"""

from __future__ import annotations

import gc
import re
from typing import Any

from pega_bench.adapters.base import (
    AdapterError,
    AdapterUnavailable,
    GenResult,
    ModelAdapter,
)


class MLXLMAdapter(ModelAdapter):
    backend = "mlx_lm"
    scoring_mode = "generate"

    def __init__(
        self,
        key: str,
        model_id: str,
        revision: str | None = None,
        max_prompt_tokens: int = 4096,
        offline: bool = False,
    ):
        self.key = key
        self.model_id = model_id
        self.revision = revision
        self.offline = offline
        self.max_prompt_tokens = max_prompt_tokens
        self.supports_logprob = False
        self.metadata = {"model_id": model_id, "requested_revision": revision}
        self._model = None
        self._tokenizer = None
        self.peak_memory_gb = 0.0

    def prepare(self) -> None:
        try:
            import mlx.core as mx
            import mlx_lm
        except ImportError as exc:
            raise AdapterUnavailable(f"mlx-lm unavailable: {exc}", fatal=True) from exc
        import time

        t0 = time.time()
        quant = None
        try:
            target = self.model_id
            if self.offline:  # never touch the network: resolve the pinned snapshot locally
                from huggingface_hub import snapshot_download

                target = snapshot_download(self.model_id, revision=self.revision, local_files_only=True)
            quant = _quantization(target)
            self._model, self._tokenizer = mlx_lm.load(target, revision=self.revision)
        except Exception as exc:
            raise AdapterUnavailable(f"cannot load {self.model_id}: {exc}", fatal=True) from exc
        load_s = round(time.time() - t0, 2)
        self.metadata.update(
            {
                "resolved_revision": self.revision or "main",
                "device": str(mx.default_device()),
                "dtype": f"{quant} (MLX)" if quant else "unverified quantisation (MLX)",
                "quantization": quant,
                "mlx_lm_version": mlx_lm.__version__,
                "mlx_version": getattr(mx, "__version__", None) or _pkg_version("mlx"),
                "load_time_s": load_s,
                "chat_template_id": "chatml" if getattr(self._tokenizer, "chat_template", None) else "raw",
            }
        )

    def render(self, prompt: str) -> str:
        assert self._tokenizer is not None
        if getattr(self._tokenizer, "chat_template", None):
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        return prompt

    def generate(self, prompt: str, max_tokens: int) -> GenResult:
        if self._model is None:
            raise AdapterError("adapter_error", "adapter not prepared")
        from mlx_lm import stream_generate

        text = self.render(prompt)
        ids = self._tokenizer.encode(text)
        if len(ids) > self.max_prompt_tokens:
            raise AdapterError(
                "context_overflow", f"prompt has {len(ids)} tokens > max {self.max_prompt_tokens}"
            )
        try:
            parts: list[str] = []
            n_out = 0
            for resp in stream_generate(self._model, self._tokenizer, ids, max_tokens=max_tokens):
                parts.append(resp.text)
                n_out = resp.generation_tokens
                self.peak_memory_gb = max(self.peak_memory_gb, float(resp.peak_memory))
            self.metadata["peak_memory_gb"] = round(self.peak_memory_gb, 3)
            return GenResult(text="".join(parts), tokens_in=len(ids), tokens_out=int(n_out))
        except Exception as exc:
            raise AdapterError("adapter_error", str(exc)) from exc

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:  # pragma: no cover
            pass

    def record_metadata(self) -> dict[str, Any]:
        return super().record_metadata()


def _quantization(path: str) -> str | None:
    """Read the actual quantisation from the model's config.json (e.g. '4-bit, group 64')."""
    import json
    from pathlib import Path

    cfg = Path(path) / "config.json"
    if not cfg.is_file():
        return None
    q = json.loads(cfg.read_text()).get("quantization")
    return f"{q['bits']}-bit, group {q.get('group_size')}" if q and "bits" in q else None


def _pkg_version(name: str) -> str | None:
    try:
        import importlib.metadata as m

        return m.version(name)
    except Exception:  # pragma: no cover
        return None
