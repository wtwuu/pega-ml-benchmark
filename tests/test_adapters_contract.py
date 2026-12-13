"""Adapter contract suite: every backend must satisfy this (SPEC §6)."""

from __future__ import annotations

import pytest

from pega_bench.adapters.baselines import MajorityBaselineAdapter, RandomBaselineAdapter
from pega_bench.adapters.base import AdapterUnavailable, ModelAdapter

ADAPTERS = [
    lambda: RandomBaselineAdapter(seed=1),
    lambda: MajorityBaselineAdapter(letter="C"),
]


@pytest.mark.parametrize("factory", ADAPTERS)
def test_declares_identity(factory):
    adapter = factory()
    assert isinstance(adapter, ModelAdapter)
    assert adapter.key
    assert adapter.backend == "synthetic"
    assert adapter.scoring_mode == "synthetic"


@pytest.mark.parametrize("factory", ADAPTERS)
def test_generate_returns_a_single_valid_letter(factory):
    adapter = factory()
    adapter.prepare()
    result = adapter.generate("prompt", 8)
    assert result.text in {"A", "B", "C", "D"}


@pytest.mark.parametrize("factory", ADAPTERS)
def test_metadata_is_serialisable(factory):
    meta = factory().record_metadata()
    assert meta["key"] and "effective_mode" in meta
    import json

    json.dumps(meta)


def test_majority_returns_the_configured_letter():
    adapter = MajorityBaselineAdapter(letter="b")
    assert adapter.generate("x", 8).text == "B"


def test_random_baseline_is_seeded_and_reproducible():
    a = RandomBaselineAdapter(seed=42)
    b = RandomBaselineAdapter(seed=42)
    a.prepare()
    b.prepare()
    assert [a.generate("p", 1).text for _ in range(5)] == [
        b.generate("p", 1).text for _ in range(5)
    ]


def test_local_adapter_with_unavailable_weights_raises_unavailable():
    from pega_bench.adapters.local_hf import LocalHFAdapter

    adapter = LocalHFAdapter(key="x", model_id="definitely/not-a-real-model-xyz")
    with pytest.raises(AdapterUnavailable):
        adapter.prepare()
