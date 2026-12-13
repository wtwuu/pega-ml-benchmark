"""Shared fixtures: a fake MMLU dataset so tests never touch the network."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pega_bench.config import DEFAULTS  # noqa: E402
from pega_bench.sampler import build_sample  # noqa: E402


class FakeDataset:
    """Minimal stand-in for a `datasets.Dataset` with the MMLU schema."""

    column_names = ["question", "subject", "choices", "answer"]

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        if isinstance(key, str):
            if key not in self.column_names:
                raise KeyError(key)
            return [row[key] for row in self.rows]
        return self.rows[key]


def make_rows(subjects=("math", "law", "physics"), per_subject=4):
    rows = []
    for subject in subjects:
        for i in range(per_subject):
            answer = i % 4
            rows.append(
                {
                    "question": f"{subject} question {i}?",
                    "subject": subject,
                    "choices": ["w", "x", "y", "z"],
                    "answer": answer,
                }
            )
    return rows


@pytest.fixture
def fake_dataset():
    return FakeDataset(make_rows())


@pytest.fixture
def tiny_sample(fake_dataset):
    return build_sample(fake_dataset, k_per_subject=1, seed=7, split="test")


def make_cfg(tmp_path, models=None, k=1, **runtime_overrides):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["paths"] = {"runs": str(tmp_path / "runs"), "cache": str(tmp_path / "cache")}
    cfg["sample"].update({"k_per_subject": k, "seed": 7})
    cfg["runtime"].update(runtime_overrides)
    cfg["models"] = models or [
        {"key": "fake", "backend": "local_hf", "model_id": "fake/model", "revision": "0123456789abcdef0123456789abcdef01234567"}
    ]
    return cfg
