"""Local HuggingFace causal-LM adapter: logprob scoring with generation fallback."""

from __future__ import annotations

import gc
from typing import Any

from pega_bench.adapters.base import (
    AdapterAborted,
    AdapterError,
    AdapterUnavailable,
    GenResult,
    ModelAdapter,
    ScoreResult,
)

LETTERS = ["A", "B", "C", "D"]


class LocalHFAdapter(ModelAdapter):
    backend = "local_hf"
    scoring_mode = "logprob"

    def __init__(
        self,
        key: str,
        model_id: str,
        revision: str | None = None,
        device: str = "auto",
        max_prompt_tokens: int = 4096,
        scoring_mode: str = "logprob",
        offline: bool = False,
    ):
        self.key = key
        self.offline = offline
        self.scoring_mode = scoring_mode
        self.model_id = model_id
        self.revision = revision
        self.requested_device = device
        self.max_prompt_tokens = max_prompt_tokens
        self.supports_logprob = False
        self.metadata = {
            "model_id": model_id,
            "requested_revision": revision,
        }
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._device = "cpu"
        self._dtype_name = "float32"
        self._letter_ids: list[int] | None = None
        self._letter_form: str | None = None
        self._fallback_reason: str | None = None

    # ------------------------------------------------------------------ setup
    def _pick_device(self, torch) -> str:
        """CPU by default.

        On this machine (torch 2.15 + macOS M-series) any MPS forward pass raises
        an Objective-C `MPSNDArray arrayViewWithShape:strides:` exception that
        terminates the process — it cannot be caught in Python, so it would kill
        a run mid-way. MPS therefore stays opt-in (`--device mps`) and CPU is the
        documented default. See docs/env.md §2.
        """
        if self.requested_device == "mps":
            return "mps" if torch.backends.mps.is_available() else "cpu"
        return "cpu"

    def prepare(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise AdapterUnavailable(
                f"transformers/torch unavailable: {exc}", fatal=True
            ) from exc

        self._torch = torch
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, revision=self.revision, token=False,
                local_files_only=self.offline,
            )
            self._load_model()
        except OSError as exc:
            raise AdapterUnavailable(
                f"cannot load {self.model_id}: {exc}", fatal=True
            ) from exc

        self._resolve_letter_tokens()
        resolved = getattr(self._model.config, "_commit_hash", None)
        self.metadata.update(
            {
                "resolved_revision": resolved or self.revision or "main",
                "device": self._device,
                "dtype": self._dtype_name,
                "num_parameters": int(sum(p.numel() for p in self._model.parameters())),
                "chat_template_id": self.metadata.get("chat_template_id", "raw"),
                "letter_token_form": self._letter_form,
                "fallback_reason": self._fallback_reason,
            }
        )

    def _load_model(self) -> None:
        from transformers import AutoModelForCausalLM

        torch = self._torch
        self._device = self._pick_device(torch)
        dtype = torch.float16 if self._device == "mps" else torch.float32
        self._dtype_name = "float16" if self._device == "mps" else "float32"
        kwargs = {"revision": self.revision, "local_files_only": self.offline}
        try:  # transformers >=5 renamed torch_dtype -> dtype
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id, dtype=dtype, token=False, **kwargs
            )
        except TypeError:  # pragma: no cover - older transformers
            model = AutoModelForCausalLM.from_pretrained(
                self.model_id, torch_dtype=dtype, token=False, **kwargs
            )
        model.to(self._device)
        model.eval()
        self._model = model
        template = getattr(self._tokenizer, "chat_template", None)
        self.metadata["chat_template_id"] = "chatml" if template else "raw"

    def _reload_on_cpu(self, reason: str) -> None:
        """OOM / NaN recovery: unload and come back on cpu/fp32 (SPEC §8)."""
        if self._device == "cpu" and self._dtype_name == "float32":
            # Fallback already active and the item still OOMs => persistent OOM.
            raise AdapterAborted("persistent OOM on cpu/float32")
        self.close(keep_tokenizer=True)
        self._torch = self._torch or __import__("torch")
        self.requested_device = "cpu"
        self._load_model()
        self._fallback_reason = reason
        self.metadata["fallback_reason"] = reason
        self._resolve_letter_tokens()

    def _resolve_letter_tokens(self) -> None:
        """Pin the continuation form; require single-token letters (SPEC §6)."""
        assert self._tokenizer is not None
        for form, candidates in (
            ("leading_space", [f" {c}" for c in LETTERS]),
            ("bare", list(LETTERS)),
        ):
            ids = [
                self._tokenizer.encode(c, add_special_tokens=False) for c in candidates
            ]
            if all(len(seq) == 1 for seq in ids):
                self._letter_ids = [seq[0] for seq in ids]
                self._letter_form = form
                self.supports_logprob = True
                return
        self._letter_ids = None
        self._letter_form = None
        self.supports_logprob = False

    # ------------------------------------------------------------------ render
    def render(self, prompt: str) -> str:
        assert self._tokenizer is not None
        template = getattr(self._tokenizer, "chat_template", None)
        if template:
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    def _encode(self, text: str):
        assert self._tokenizer is not None and self._torch is not None
        inputs = self._tokenizer(text, return_tensors="pt")
        n_tokens = int(inputs["input_ids"].shape[1])
        if n_tokens > self.max_prompt_tokens:
            raise AdapterError(
                "context_overflow",
                f"prompt has {n_tokens} tokens > max {self.max_prompt_tokens}",
            )
        return {k: v.to(self._device) for k, v in inputs.items()}, n_tokens

    # ------------------------------------------------------------------ scoring
    def score_choices(self, prompt: str, choices: list[str]) -> ScoreResult | None:
        if not self.supports_logprob or self._model is None:
            return None
        torch = self._torch
        text = self.render(prompt)
        try:
            inputs, n_tokens = self._encode(text)
            with torch.no_grad():
                logits = self._model(**inputs).logits[0, -1]
            letter_logits = torch.stack(
                [logits[i] for i in self._letter_ids]  # type: ignore[index]
            ).float()
            probs = torch.softmax(letter_logits, dim=-1)
            scores = [float(p) for p in probs]
            ordered = sorted(scores, reverse=True)
            margin = ordered[0] - ordered[1]
            if any(s != s for s in scores):  # NaN guard
                raise RuntimeError("NaN scores on mps")
            return ScoreResult(
                scores=scores, tokens_in=n_tokens, margin=margin, token_ids=list(self._letter_ids or [])
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() or "NaN" in str(exc):
                self._reload_on_cpu("mps_oom_cpu" if "memory" in str(exc).lower() else "mps_nan_cpu")
                return self.score_choices(prompt, choices)
            raise AdapterError("adapter_error", str(exc)) from exc

    # ------------------------------------------------------------------ generate
    def generate(self, prompt: str, max_tokens: int) -> GenResult:
        if self._model is None:
            raise AdapterError("adapter_error", "adapter not prepared")
        torch = self._torch
        text = self.render(prompt)
        try:
            inputs, n_tokens = self._encode(text)
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            new_ids = out[0][n_tokens:]
            return GenResult(
                text=self._tokenizer.decode(new_ids, skip_special_tokens=True),
                tokens_in=n_tokens,
                tokens_out=int(new_ids.shape[0]),
            )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                self._reload_on_cpu("mps_oom_cpu")
                return self.generate(prompt, max_tokens)
            raise AdapterError("adapter_error", str(exc)) from exc

    # ------------------------------------------------------------------ teardown
    def close(self, keep_tokenizer: bool = False) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        try:
            if self._torch is not None and hasattr(self._torch, "mps"):
                self._torch.mps.empty_cache()
        except Exception:  # pragma: no cover - platform specific
            pass
        if not keep_tokenizer:
            self._tokenizer = None

    def record_metadata(self) -> dict[str, Any]:
        meta = super().record_metadata()
        meta.update(
            {
                "fallback_reason": self._fallback_reason,
                "supports_logprob": self.supports_logprob,
            }
        )
        return meta
