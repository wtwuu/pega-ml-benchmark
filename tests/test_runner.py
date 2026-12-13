"""Runner failure paths, resume and budget semantics (E1/E2/E8/E9/E16, AC-07/08/11/12/27)."""

from __future__ import annotations

import json

import pytest

from pega_bench.adapters.base import AdapterError, GenResult, ModelAdapter
from pega_bench.runner import (
    EXIT_EMPTY_DATASET,
    EXIT_NO_USABLE,
    EXIT_OK,
    Runner,
    read_predictions,
)

from tests.conftest import make_cfg


class AlwaysFails(ModelAdapter):
    backend = "fake"
    scoring_mode = "generate"

    def __init__(self, key="failing", error="adapter_error"):
        self.key = key
        self.answer = None
        self.error = error

    def generate(self, prompt, max_tokens):
        raise AdapterError(self.error, "boom")


class Stub(ModelAdapter):
    backend = "fake"
    scoring_mode = "generate"

    def __init__(self, key="stub", letter="A", interrupt_at=None):
        self.key = key
        self.letter = letter
        self.interrupt_at = interrupt_at
        self.calls = 0

    def generate(self, prompt, max_tokens):
        self.calls += 1
        if self.interrupt_at and self.calls >= self.interrupt_at:
            raise KeyboardInterrupt
        return GenResult(text=self.letter)


def factory(adapter_cls, **kwargs):
    def build(spec, cfg, sample):
        return adapter_cls(**kwargs)

    return build


def run(cfg, fake_dataset, sample, adapter_factory):
    runner = Runner(cfg, dataset=fake_dataset, sample=sample, adapter_factory=adapter_factory)
    runner.preflight()
    return runner, runner.run()


def read_rows(run_dir):
    return [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text().splitlines() if line]


def test_empty_dataset_exits_2_with_null_metrics(tmp_path, fake_dataset):
    cfg = make_cfg(tmp_path)
    sample = {"items": [], "sample_size": 0, "sha256": "deadbeef", "k_per_subject": 1}
    runner, result = run(cfg, fake_dataset, sample, factory(Stub))
    assert result["exit_code"] == EXIT_EMPTY_DATASET
    metrics = json.loads((runner.run_dir / "metrics.json").read_text())
    assert metrics["models"] == {}
    manifest = json.loads((runner.run_dir / "manifest.json").read_text())
    assert manifest["status"] == "incomplete"


def test_all_items_failing_exits_3_with_zero_coverage(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path)
    runner, result = run(cfg, fake_dataset, tiny_sample, factory(AlwaysFails, error="timeout"))
    assert result["exit_code"] == EXIT_NO_USABLE
    m = result["summary"]["models"]["failing"]
    assert m["coverage"] == 0.0
    assert m["overall_accuracy"] == 0.0
    assert m["conditional_accuracy"] is None
    assert m["n_ok"] + m["n_unparseable"] + m["n_error"] == m["n_total"] == 3


def test_context_overflow_is_recorded_not_truncated(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path)
    runner, result = run(cfg, fake_dataset, tiny_sample, factory(AlwaysFails, error="context_overflow"))
    rows = read_rows(runner.run_dir)
    assert {r["error_type"] for r in rows} == {"context_overflow"}
    assert all(r["status"] == "error" for r in rows)


def test_interrupt_then_resume_has_no_duplicates(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run(cfg, fake_dataset, tiny_sample, factory(Stub, interrupt_at=2))

    partial = read_predictions((tmp_path / "runs" / _run_id(cfg)) / "predictions.jsonl")[0]
    assert len(partial) == 1

    runner, result = run(cfg, fake_dataset, tiny_sample, factory(Stub))
    assert result["exit_code"] == EXIT_OK
    rows = read_rows(runner.run_dir)
    keys = [(r["model_key"], r["question_id"]) for r in rows]
    assert len(keys) == len(set(keys))
    assert len({r["question_id"] for r in rows}) == 3

    manifest = json.loads((runner.run_dir / "manifest.json").read_text())
    assert len(manifest["sessions"]) == 2
    assert manifest["status"] == "complete"


def test_budget_exhaustion_pads_remaining_and_is_retried_on_resume(
    tmp_path, fake_dataset, tiny_sample
):
    cfg = make_cfg(tmp_path, request_budget=1)

    class BudgetOnce(ModelAdapter):
        backend = "fake"
        scoring_mode = "generate"
        key = "budget"

        def __init__(self):
            self.spent = False

        def generate(self, prompt, max_tokens):
            if not self.spent:
                self.spent = True
                raise AdapterError("budget_exhausted", "no budget")
            return GenResult(text="A")

    spent = {"flag": False}

    def build(spec, cfg, sample):
        adapter = BudgetOnce()
        if spent["flag"]:
            adapter.spent = True  # the budget is available again on the next session
        spent["flag"] = True
        return adapter

    runner, first = run(cfg, fake_dataset, tiny_sample, build)
    assert first["exit_code"] == EXIT_NO_USABLE
    rows = read_rows(runner.run_dir)
    assert len(rows) == 3
    assert sum(r["error_type"] == "budget_exhausted" for r in rows) == 3

    runner2, second = run(cfg, fake_dataset, tiny_sample, build)
    rows2 = read_rows(runner2.run_dir)
    assert second["exit_code"] == EXIT_OK
    assert len([r for r in rows2 if r["status"] == "ok"]) == 3


def test_cached_rerun_makes_no_inference_calls(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path)
    adapter_holder = {}

    def build(spec, cfg, sample):
        adapter_holder["a"] = Stub()
        return adapter_holder["a"]

    runner, _ = run(cfg, fake_dataset, tiny_sample, build)
    assert adapter_holder["a"].calls == 3

    # Second session: predictions are gone (fresh worker), cache must serve the answers.
    (runner.run_dir / "predictions.jsonl").unlink()
    runner2, result = run(cfg, fake_dataset, tiny_sample, build)
    assert adapter_holder["a"].calls == 0, "cache hit must not call the model"
    rows = read_rows(runner2.run_dir)
    assert all(r["cache_hit"] for r in rows)
    assert json.loads((runner2.run_dir / "metrics.json").read_text())


def test_unknown_model_key_is_a_config_error(tmp_path, fake_dataset, tiny_sample):
    from pega_bench.cli import _filter_models
    from pega_bench.config import ConfigError

    cfg = make_cfg(tmp_path)
    with pytest.raises(ConfigError):
        _filter_models(cfg, "does-not-exist")


def _run_id(cfg):
    from pega_bench.config import compute_run_id

    return compute_run_id(cfg)
