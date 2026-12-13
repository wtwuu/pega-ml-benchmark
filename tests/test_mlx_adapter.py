"""MLX adapter contract tests (no weights, no mlx-lm needed: the module is faked)."""

from __future__ import annotations

import sys
import types

import pytest

from pega_bench import metrics as M
from pega_bench.adapters import build_adapter
from pega_bench.adapters.base import AdapterError, AdapterUnavailable, ModelAdapter
from pega_bench.adapters.mlx_lm import MLXLMAdapter

REV = "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed"


class _Tok:
    chat_template = "x"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "<chat>" + msgs[0]["content"]

    def encode(self, text):
        return list(range(len(text.split())))


def _fake_mlx(monkeypatch, answer="B", fail_load=False):
    mx = types.ModuleType("mlx.core")
    mx.default_device = lambda: "Device(gpu, 0)"
    mx.clear_cache = lambda: None
    pkg = types.ModuleType("mlx")
    pkg.core = mx
    lm = types.ModuleType("mlx_lm")
    lm.__version__ = "0.0-test"
    calls = {}

    def load(model_id, revision=None):
        if fail_load:
            raise OSError("no weights")
        calls["load"] = (model_id, revision)
        return object(), _Tok()

    class R:
        def __init__(self, text, n):
            self.text, self.generation_tokens, self.peak_memory = text, n, 4.2

    def stream_generate(model, tok, ids, max_tokens=256):
        calls["max_tokens"] = max_tokens
        calls["ids"] = ids
        yield R(answer, 1)

    lm.load, lm.stream_generate = load, stream_generate
    monkeypatch.setitem(sys.modules, "mlx", pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", lm)
    return calls


def _cfg(offline=False):
    return {"runtime": {"max_prompt_tokens": 50, "offline": offline}}


def _spec(**kw):
    d = {"key": "q", "backend": "mlx_lm", "model_id": "mlx-community/x", "revision": REV}
    d.update(kw)
    return d


def test_registry_builds_adapter_and_follows_interface():
    a = build_adapter(_spec(), _cfg())
    assert isinstance(a, MLXLMAdapter) and isinstance(a, ModelAdapter)
    assert a.effective_mode() == "generate" and a.supports_logprob is False
    assert a.score_choices("p", list("ABCD")) is None


def test_prepare_pins_revision_and_records_backend_metadata(monkeypatch):
    calls = _fake_mlx(monkeypatch)
    a = build_adapter(_spec(), _cfg())
    a.prepare()
    assert calls["load"] == ("mlx-community/x", REV)
    meta = a.record_metadata()
    assert meta["backend"] == "mlx_lm" and meta["resolved_revision"] == REV
    assert meta["mlx_lm_version"] == "0.0-test" and meta["dtype"].startswith("unverified")
    assert meta["load_time_s"] >= 0


def test_generate_uses_chat_template_and_token_cap(monkeypatch):
    calls = _fake_mlx(monkeypatch, answer="B")
    a = build_adapter(_spec(), _cfg())
    a.prepare()
    out = a.generate("Question here", 8)
    assert out.text == "B" and out.tokens_out == 1 and out.tokens_in == len(calls["ids"])
    assert calls["max_tokens"] == 8
    assert a.metadata["peak_memory_gb"] == 4.2


def test_context_overflow_and_unprepared(monkeypatch):
    _fake_mlx(monkeypatch)
    a = build_adapter(_spec(), _cfg())
    with pytest.raises(AdapterError):
        a.generate("x", 8)
    a.prepare()
    with pytest.raises(AdapterError) as e:
        a.generate("w " * 100, 8)
    assert e.value.error_type == "context_overflow"


def test_load_failure_is_fatal_unavailable(monkeypatch):
    _fake_mlx(monkeypatch, fail_load=True)
    a = build_adapter(_spec(), _cfg())
    with pytest.raises(AdapterUnavailable) as e:
        a.prepare()
    assert e.value.fatal


def test_close_releases_model(monkeypatch):
    _fake_mlx(monkeypatch)
    a = build_adapter(_spec(), _cfg())
    a.prepare()
    a.close()
    assert a._model is None and a._tokenizer is None


def test_synthetic_baselines_have_no_parse_rate():
    def rec(key, prov):
        return {"model_key": key, "subject": "s", "gold": "A", "pred": "A", "status": "ok",
                "scoring_mode": "generate", "provenance": prov, "question_id": "q",
                "latency_ms": 0.0, "cache_hit": False, "tokens_in": 0, "tokens_out": 1}

    s = M.summarize([rec("random_baseline", "random;seed=1")])
    assert s["models"]["random_baseline"]["parse_rate_applicable"] is False
    s = M.summarize([rec("m", "mlx_lm;x@" + REV)])
    assert s["models"]["m"]["parse_rate_applicable"] is True


def test_offline_resolves_local_snapshot_and_reads_quantization(monkeypatch, tmp_path):
    import json

    calls = _fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64}}))
    seen = {}

    def fake_snapshot(repo, revision=None, local_files_only=False):
        seen.update(repo=repo, revision=revision, local=local_files_only)
        return str(tmp_path)

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = fake_snapshot
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    a = build_adapter(_spec(), _cfg(offline=True))
    a.prepare()
    assert seen == {"repo": "mlx-community/x", "revision": REV, "local": True}
    assert calls["load"][0] == str(tmp_path)
    assert a.metadata["quantization"] == "4-bit, group 64"


def test_offline_missing_snapshot_is_fatal_unavailable(monkeypatch):
    _fake_mlx(monkeypatch)
    hub = types.ModuleType("huggingface_hub")

    def boom(*a, **k):
        raise OSError("not cached")

    hub.snapshot_download = boom
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    a = build_adapter(_spec(), _cfg(offline=True))
    with pytest.raises(AdapterUnavailable) as e:
        a.prepare()
    assert e.value.fatal
