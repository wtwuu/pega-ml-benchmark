"""Sampling determinism and stratification (AC-02, AC-03)."""

from __future__ import annotations

from pega_bench.sampler import build_sample, subject_index, subject_weights

from tests.conftest import FakeDataset, make_rows


def test_same_seed_same_manifest_digest(fake_dataset):
    a = build_sample(fake_dataset, k_per_subject=2, seed=11, split="test")
    b = build_sample(fake_dataset, k_per_subject=2, seed=11, split="test")
    assert a["sha256"] == b["sha256"]
    assert a["items"] == b["items"]


def test_different_seed_changes_sample(fake_dataset):
    a = build_sample(fake_dataset, k_per_subject=2, seed=11, split="test")
    b = build_sample(fake_dataset, k_per_subject=2, seed=12, split="test")
    assert a["sha256"] != b["sha256"]


def test_equal_per_subject_and_full_subject_coverage(fake_dataset):
    sample = build_sample(fake_dataset, k_per_subject=2, seed=5, split="test")
    assert sample["sample_size"] == 2 * sample["subjects"]
    counts = {}
    for item in sample["items"]:
        counts[item["subject"]] = counts.get(item["subject"], 0) + 1
    assert set(counts.values()) == {2}
    assert sample["subjects"] == len(subject_index(fake_dataset))


def test_k_larger_than_available_is_clamped_not_crashing():
    ds = FakeDataset(make_rows(subjects=("only",), per_subject=2))
    sample = build_sample(ds, k_per_subject=10, seed=1, split="test")
    assert sample["sample_size"] == 2


def test_question_ids_are_unique():
    ds = FakeDataset(make_rows(subjects=("a", "b"), per_subject=3))
    sample = build_sample(ds, k_per_subject=3, seed=3, split="test")
    ids = [item["question_id"] for item in sample["items"]]
    assert len(ids) == len(set(ids))


def test_subject_weights_sum_to_one(fake_dataset):
    weights = subject_weights(fake_dataset)
    assert sum(weights.values()) == 1.0
    assert set(weights) == {"math", "law", "physics"}
