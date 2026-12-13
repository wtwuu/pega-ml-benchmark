"""R6 #2/#3/#5: resume provenance, true legacy cache key, empty dev split."""

from __future__ import annotations

import json

import pytest

from pega_bench import runner as runner_mod
from pega_bench.adapters.base import GenResult, ModelAdapter
from pega_bench.config import ConfigError
from pega_bench.cache import ResponseCache, cache_key
from pega_bench.prompts import build_prompt
from pega_bench.runner import EXIT_CONFIG, EXIT_OK, Runner
from pega_bench.sampler import DatasetError

from tests.conftest import make_cfg

MAJ = {"key": "majority_baseline", "backend": "majority", "source_split": "dev"}


def patch_dev(monkeypatch, answers):
    class Dev:
        def __getitem__(self, k):
            return list(answers)

    monkeypatch.setattr(runner_mod, "load_split", lambda cfg, offline=False, split=None: Dev())


def make_runner(tmp_path, dataset, sample, **kw):
    cfg = make_cfg(tmp_path, models=[dict(MAJ)], **kw)
    r = Runner(cfg, dataset=dataset, sample=sample)
    r.preflight()
    return r


def rows(r):
    return [json.loads(x) for x in (r.run_dir / "predictions.jsonl").read_text().splitlines() if x]


def test_legacy_cache_key_is_not_read_by_fixed_majority(tmp_path, fake_dataset, tiny_sample, monkeypatch):
    """Seed the cache with the *pre-fix* key (no revision for synthetic models), letter B."""
    patch_dev(monkeypatch, [3, 3, 3, 0, 1])  # dev mode = D
    r = make_runner(tmp_path, fake_dataset, tiny_sample)
    cache = ResponseCache(r.root / r.cfg["paths"]["cache"])
    for item in tiny_sample["items"]:
        row = fake_dataset[item["row_index"]]
        prompt = build_prompt(r.cfg["prompt"], {
            "question": row["question"], "choices": list(row["choices"]), "subject": item["subject"],
        })
        legacy = cache_key(
            model_key="majority_baseline", model_revision=None, scoring_mode="generate",
            prompt_id=r.cfg["prompt"]["id"], chat_template_id=None, prompt=prompt,
            decoding=r.cfg["decoding"], max_tokens=int(r.cfg["decoding"].get("max_tokens", 8)),
        )
        cache.set("generate", legacy, {"kind": "gen", "text": "B", "tokens_in": 0, "tokens_out": 1, "latency_ms": 0})
    assert r.run()["exit_code"] == EXIT_OK
    got = rows(r)
    assert {p["pred"] for p in got} == {"D"}
    assert not any(p["cache_hit"] for p in got)


def snapshot(run_dir):
    return {f.name: f.read_bytes() for f in sorted(run_dir.iterdir()) if f.is_file()}


def test_resume_refuses_predictions_without_provenance_and_touches_nothing(
    tmp_path, fake_dataset, tiny_sample, monkeypatch
):
    patch_dev(monkeypatch, [3, 3, 0])
    first = make_runner(tmp_path, fake_dataset, tiny_sample)
    first.run()
    path = first.run_dir / "predictions.jsonl"
    legacy = [json.loads(x) for x in path.read_text().splitlines()]
    for rec in legacy:
        rec.pop("provenance")
        rec["pred"] = "B"  # the stale-v1 shape: config says D, rows say B
    path.write_text("".join(json.dumps(x) + "\n" for x in legacy))
    before = snapshot(first.run_dir)
    with pytest.raises(ConfigError, match="RESUME_PROVENANCE_MISMATCH"):
        make_runner(tmp_path, fake_dataset, tiny_sample).run()
    assert snapshot(first.run_dir) == before  # predictions, metrics, manifest, config: byte-equal


def test_refusal_does_not_quarantine_a_truncated_line(tmp_path, fake_dataset, tiny_sample, monkeypatch):
    patch_dev(monkeypatch, [3, 3, 0])
    first = make_runner(tmp_path, fake_dataset, tiny_sample)
    first.run()
    path = first.run_dir / "predictions.jsonl"
    path.write_text(
        "".join(
            json.dumps({k: v for k, v in json.loads(x).items() if k != "provenance"}) + "\n"
            for x in path.read_text().splitlines()
        )
        + '{"model_key": "majority_ba'  # truncated trailing line
    )
    before = snapshot(first.run_dir)
    with pytest.raises(ConfigError):
        make_runner(tmp_path, fake_dataset, tiny_sample).run()
    assert snapshot(first.run_dir) == before
    assert not (first.run_dir / "predictions.jsonl.bad").exists()


def test_resume_refuses_changed_letter_provenance(tmp_path, fake_dataset, tiny_sample, monkeypatch):
    patch_dev(monkeypatch, [3, 3, 0])
    first = make_runner(tmp_path, fake_dataset, tiny_sample)
    first.run()
    before = snapshot(first.run_dir)
    patch_dev(monkeypatch, [1, 1, 0])  # dev mode now B: same run_id, different source
    with pytest.raises(ConfigError, match="RESUME_PROVENANCE_MISMATCH"):
        make_runner(tmp_path, fake_dataset, tiny_sample).run()
    assert snapshot(first.run_dir) == before


def test_resume_accepts_matching_provenance(tmp_path, fake_dataset, tiny_sample, monkeypatch):
    patch_dev(monkeypatch, [3, 3, 0])
    make_runner(tmp_path, fake_dataset, tiny_sample).run()
    assert make_runner(tmp_path, fake_dataset, tiny_sample).run()["exit_code"] == EXIT_OK


def test_force_targets_the_same_run_dir_and_discards(tmp_path, fake_dataset, tiny_sample, monkeypatch):
    patch_dev(monkeypatch, [3, 3, 0])
    first = make_runner(tmp_path, fake_dataset, tiny_sample)
    first.run()
    patch_dev(monkeypatch, [1, 1, 0])
    forced = make_runner(tmp_path, fake_dataset, tiny_sample, force=True)
    assert forced.run_id == first.run_id and forced.run_dir == first.run_dir
    assert forced.run()["exit_code"] == EXIT_OK
    assert {x["pred"] for x in rows(forced)} == {"B"}


class Fake(ModelAdapter):
    backend = "fake"
    scoring_mode = "generate"

    def __init__(self):
        self.key = "fake"

    def generate(self, prompt, max_tokens):
        return GenResult(text="A")


def unpinned_cfg(tmp_path):
    cfg = make_cfg(tmp_path, models=[
        {"key": "pinned", "backend": "local_hf", "model_id": "p/m", "revision": "a" * 40},
        {"key": "fake", "backend": "local_hf", "model_id": "fake/model"},  # unpinned, last
    ])
    return cfg


def fake_factory(spec, cfg, sample):
    a = Fake()
    a.key = spec["key"]
    return a


def test_resuming_an_unpinned_local_model_is_refused_before_any_write(tmp_path, fake_dataset, tiny_sample):
    cfg = unpinned_cfg(tmp_path)
    r1 = Runner(cfg, dataset=fake_dataset, sample=tiny_sample, adapter_factory=fake_factory)
    r1.preflight()
    r1.run()
    pred = r1.run_dir / "predictions.jsonl"
    pred.write_text("".join(pred.read_text().splitlines(keepends=True)[:-1]))  # leave work pending
    before = snapshot(r1.run_dir)
    r2 = Runner(cfg, dataset=fake_dataset, sample=tiny_sample, adapter_factory=fake_factory)
    with pytest.raises(ConfigError, match="not pinned"):
        r2.preflight()
    with pytest.raises(ConfigError, match="not pinned"):
        r2.run()
    assert snapshot(r1.run_dir) == before  # every file, incl. manifest and config


def test_complete_legacy_unpinned_run_is_refused(tmp_path, fake_dataset, tiny_sample):
    cfg = unpinned_cfg(tmp_path)
    r1 = Runner(cfg, dataset=fake_dataset, sample=tiny_sample, adapter_factory=fake_factory)
    r1.preflight()
    r1.run()
    pred = r1.run_dir / "predictions.jsonl"
    pred.write_text("".join(
        json.dumps({k: v for k, v in json.loads(x).items() if k != "provenance"}) + "\n"
        for x in pred.read_text().splitlines()
    ))
    before = snapshot(r1.run_dir)
    with pytest.raises(ConfigError, match="no provenance"):
        Runner(cfg, dataset=fake_dataset, sample=tiny_sample, adapter_factory=fake_factory).run()
    assert snapshot(r1.run_dir) == before


def test_preflight_refusal_does_not_backfill_sample_manifest(tmp_path, fake_dataset):
    """Real sample manifest (not injected) lacking a fingerprint must stay byte-identical."""
    cfg = make_cfg(tmp_path)
    r1 = Runner(cfg, dataset=fake_dataset, adapter_factory=fake_factory)
    r1.preflight()
    r1.run()
    pred = r1.run_dir / "predictions.jsonl"
    pred.write_text("".join(
        json.dumps({k: v for k, v in json.loads(x).items() if k != "provenance"}) + "\n"
        for x in pred.read_text().splitlines()
    ))
    before = snapshot(r1.run_dir)
    assert "dataset_fingerprint" in json.loads(before["sample_manifest.json"])
    fake_dataset._fingerprint = "fp-now-available"  # would trigger the back-fill
    mf = r1.run_dir / "sample_manifest.json"
    m = json.loads(mf.read_text())
    m["dataset_fingerprint"] = None
    mf.write_text(json.dumps(m, indent=2, sort_keys=True))
    before = snapshot(r1.run_dir)
    with pytest.raises(ConfigError, match="no provenance"):
        Runner(cfg, dataset=fake_dataset, adapter_factory=fake_factory).preflight()
    assert snapshot(r1.run_dir) == before


def test_cli_force_override_keeps_the_same_run_id(tmp_path):
    from types import SimpleNamespace

    from pega_bench.cli import _overrides_from_args
    from pega_bench.config import compute_run_id, load_config

    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(open("configs/demo.yaml").read().replace("force: true", "force: false"))

    def load(force):
        return load_config(str(cfg_file), _overrides_from_args(SimpleNamespace(force=force)))

    plain, forced = load(None), load(True)
    assert not plain["runtime"].get("force") and forced["runtime"]["force"] is True
    assert compute_run_id(plain) == compute_run_id(forced)


def test_branch_name_revision_is_not_treated_as_pinned(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path, models=[{"key": "fake", "backend": "local_hf", "model_id": "m", "revision": "main"}])
    r1 = Runner(cfg, dataset=fake_dataset, sample=tiny_sample, adapter_factory=fake_factory)
    r1.preflight()
    r1.run()
    before = snapshot(r1.run_dir)
    with pytest.raises(ConfigError, match="not pinned"):
        Runner(cfg, dataset=fake_dataset, sample=tiny_sample, adapter_factory=fake_factory).preflight()
    assert snapshot(r1.run_dir) == before


def test_empty_dev_split_is_an_error_not_letter_a(tmp_path, fake_dataset, tiny_sample, monkeypatch):
    patch_dev(monkeypatch, [])
    cfg = make_cfg(tmp_path, models=[dict(MAJ)])
    with pytest.raises(DatasetError, match="dev split is empty"):
        Runner(cfg, dataset=fake_dataset, sample=tiny_sample).preflight()


def test_adapter_rejects_all_zero_dev_counts():
    from pega_bench.adapters import build_adapter

    with pytest.raises(ValueError, match="dev-split label counts"):
        build_adapter(dict(MAJ), {"runtime": {}}, None, dev_label_counts={"A": 0, "B": 0, "C": 0, "D": 0})


@pytest.mark.parametrize("bad", [None, "x", 7, -1, True])
def test_invalid_dev_labels_are_dataset_errors(tmp_path, fake_dataset, tiny_sample, monkeypatch, bad):
    patch_dev(monkeypatch, [0, bad])
    with pytest.raises(DatasetError, match="invalid answer index"):
        Runner(make_cfg(tmp_path, models=[dict(MAJ)]), dataset=fake_dataset, sample=tiny_sample).preflight()
