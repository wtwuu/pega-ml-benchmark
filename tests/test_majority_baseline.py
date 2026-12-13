"""Majority baseline provenance: dev split decides the letter, never test labels (R5-5)."""

from __future__ import annotations

import json

import pytest

from pega_bench.adapters import build_adapter

DEV_COUNTS = {"A": 67, "B": 69, "C": 71, "D": 78}  # cais/mmlu dev, all config


def make_adapter(sample):
    cfg = {"runtime": {}}
    spec = {"key": "majority_baseline", "backend": "majority", "source_split": "dev"}
    return build_adapter(spec, cfg, sample, dev_label_counts=DEV_COUNTS)


def test_majority_letter_and_provenance_come_from_dev():
    adapter = make_adapter({"items": [{"gold": "A"}] * 12})
    assert adapter.letter == "D"  # dev mode, not the sample's A
    assert adapter.metadata["source_split"] == "dev"
    assert adapter.metadata["selected_letter"] == "D"
    assert adapter.metadata["label_counts"] == DEV_COUNTS


def test_changing_test_sample_labels_cannot_change_the_letter():
    """The regression: test gold labels are not an input to the baseline."""
    first = make_adapter({"items": [{"gold": "A"}] * 285})
    second = make_adapter({"items": [{"gold": "C"}] * 285})
    third = make_adapter({"items": [{"gold": "B"}] * 285})
    assert first.letter == second.letter == third.letter == "D"


def test_majority_refuses_to_fall_back_to_test_labels():
    cfg = {"runtime": {}}
    with pytest.raises(ValueError, match="dev-split label counts"):
        build_adapter(
            {"key": "majority_baseline", "backend": "majority", "source_split": "dev"},
            cfg,
            {"items": [{"gold": "A"}]},
        )


def test_explicit_letter_is_still_allowed_and_labelled_as_config():
    cfg = {"runtime": {}}
    adapter = build_adapter(
        {"key": "majority_baseline", "backend": "majority", "letter": "b"}, cfg
    )
    assert adapter.letter == "B"
    assert adapter.metadata["source_split"] == "config"


def test_changed_letter_does_not_replay_stale_cache(tmp_path, fake_dataset, tiny_sample, monkeypatch):
    """v1 run cached letter B; a dev-derived D must be re-inferred, not served from cache."""
    from pega_bench.adapters.baselines import MajorityBaselineAdapter
    from pega_bench.runner import Runner
    from tests.conftest import make_cfg

    from pega_bench import runner as runner_mod

    requested = []

    def fake_load_split(cfg, offline=False, split=None):  # no network / no HF cache needed
        requested.append(split)
        return type("D", (), {"__getitem__": lambda self, k: [0, 1, 2, 3, 3]})()

    monkeypatch.setattr(runner_mod, "load_split", fake_load_split)
    cfg = make_cfg(tmp_path, models=[{"key": "majority_baseline", "backend": "majority"}])
    preds = {}
    for letter, split in (("B", "test"), ("D", "dev")):
        build = lambda spec, cfg, sample, L=letter, S=split: MajorityBaselineAdapter(
            letter=L, source_split=S
        )
        cfg["sample"]["k_per_subject"] = 1 + (letter == "D")  # distinct run_id, shared cache
        runner = Runner(cfg, dataset=fake_dataset, sample=tiny_sample, adapter_factory=build)
        runner.preflight()
        runner.run()
        lines = (runner.run_dir / "predictions.jsonl").read_text().splitlines()
        preds[letter] = {json.loads(x)["pred"] for x in lines if x}
    assert preds["B"] == {"B"} and preds["D"] == {"D"}
    assert requested == ["dev", "dev"]
