"""Cache behaviour: hit/miss, invalidation, corrupt entries (E10, E11, AC-13)."""

from __future__ import annotations

import json

from pega_bench.cache import ResponseCache, cache_key

BASE = dict(
    model_key="m",
    model_revision="abc",
    scoring_mode="logprob",
    prompt_id="zs_v1",
    chat_template_id="chatml",
    prompt="Q?",
    decoding={"temperature": 0.0, "top_p": 1.0, "max_tokens": 8},
    max_tokens=8,
)


def key(**overrides):
    return cache_key(**{**BASE, **overrides})


def test_roundtrip(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.set("logprob", "k1", {"kind": "score", "scores": [0, 0, 1, 0]})
    assert cache.get("logprob", "k1")["kind"] == "score"


def test_temperature_and_revision_change_the_key():
    assert key() != key(decoding={"temperature": 0.7, "top_p": 1.0, "max_tokens": 8})
    assert key() != key(model_revision="def")
    assert key() != key(prompt="other")


def test_prompt_and_template_change_the_key():
    assert key() != key(prompt_id="fs5_v1")
    assert key() != key(chat_template_id="raw")


def test_corrupt_entry_is_a_miss_not_a_crash(tmp_path):
    cache = ResponseCache(tmp_path)
    cache.set("logprob", "k1", {"kind": "score"})
    path = cache.path_for("logprob", "k1")
    path.write_text("{not json")
    assert cache.get("logprob", "k1") is None


def test_missing_entry_is_a_miss(tmp_path):
    assert ResponseCache(tmp_path).get("logprob", "nope") is None


def test_key_is_stable_for_same_inputs():
    assert key() == key()
    assert json.dumps({"a": 1}, sort_keys=True)
