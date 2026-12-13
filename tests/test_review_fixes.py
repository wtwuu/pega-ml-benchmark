"""Regression tests for the R2/R3 review findings (see docs/ai_log/reviews/).

Each test names the finding it pins, so a future refactor that reintroduces the
defect fails with a pointer to the review rather than a mysterious assertion.
"""

from __future__ import annotations

import json

import pytest

from pega_bench.adapters.base import (
    AdapterAborted,
    AdapterError,
    AdapterUnavailable,
    GenResult,
    ModelAdapter,
    ScoreResult,
)
from pega_bench.adapters.baselines import RandomBaselineAdapter
from pega_bench.prompts import extract_letter
from pega_bench.runner import (
    EXIT_CONFIG,
    EXIT_NO_USABLE,
    EXIT_OK,
    Runner,
    read_predictions,
)
from pega_bench.sampler import DatasetError, load_or_create_manifest

from tests.conftest import FakeDataset, make_cfg, make_rows


class Letter(ModelAdapter):
    backend = "fake"
    scoring_mode = "generate"

    def __init__(self, key="stub", letter="A", attempts=1, interrupt_at=None):
        self.key = key
        self.letter = letter
        self.last_attempts = attempts
        self.interrupt_at = interrupt_at
        self.calls = 0

    def generate(self, prompt, max_tokens):
        self.calls += 1
        if self.interrupt_at and self.calls >= self.interrupt_at:
            raise KeyboardInterrupt
        return GenResult(text=self.letter)


class Scorer(ModelAdapter):
    backend = "fake"
    scoring_mode = "logprob"
    supports_logprob = True

    def __init__(self, scores):
        self.key = "scorer"
        self.scores = scores

    def score_choices(self, prompt, choices):
        return ScoreResult(scores=self.scores, margin=None)


def factory(adapter_cls, **kwargs):
    def build(spec, cfg, sample):
        return adapter_cls(**kwargs)

    return build


def run(cfg, fake_dataset, sample, adapter_factory):
    runner = Runner(cfg, dataset=fake_dataset, sample=sample, adapter_factory=adapter_factory)
    runner.preflight()
    return runner, runner.run()


def rows_of(run_dir):
    text = (run_dir / "predictions.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------- R2-1 (BLOCKER)
def test_truncated_trailing_line_is_rewritten_not_spliced(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        run(cfg, fake_dataset, tiny_sample, factory(Letter, interrupt_at=2))

    from pega_bench.config import compute_run_id

    run_dir = tmp_path / "runs" / compute_run_id(cfg)
    pred = run_dir / "predictions.jsonl"
    with pred.open("a", encoding="utf-8") as fh:
        fh.write('{"model_key": "stub", "question_id": "test/')  # kill -9 mid-write

    runner, result = run(cfg, fake_dataset, tiny_sample, factory(Letter))
    assert result["exit_code"] == EXIT_OK
    rows = rows_of(runner.run_dir)  # every line must parse after the rewrite
    assert len(rows) == 3
    assert (run_dir / "predictions.jsonl.bad").exists()
    manifest = json.loads((runner.run_dir / "manifest.json").read_text())
    assert any("quarantined" in w for w in manifest["warnings"])


# ---------------------------------------------------------------- R2-2
def test_all_models_skipped_is_exit_3_not_a_false_success(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path, models=[
        {"key": "a", "backend": "local_hf", "model_id": "x"},
        {"key": "b", "backend": "local_hf", "model_id": "y"},
    ])

    def build(spec, cfg, sample):
        raise AdapterUnavailable(f"{spec['key']} missing key")

    runner, result = run(cfg, fake_dataset, tiny_sample, build)
    assert result["exit_code"] == EXIT_NO_USABLE
    assert result["reason"] == "NO_USABLE_PREDICTIONS"
    manifest = json.loads((runner.run_dir / "manifest.json").read_text())
    assert manifest["status"] == "incomplete"


def test_fatal_adapter_unavailable_is_exit_4_preflight(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path)

    def build(spec, cfg, sample):
        raise AdapterUnavailable("corrupt weights", fatal=True)

    runner, result = run(cfg, fake_dataset, tiny_sample, build)
    assert result["exit_code"] == EXIT_CONFIG
    assert result["reason"] == "MODEL_UNAVAILABLE"
    manifest = json.loads((runner.run_dir / "manifest.json").read_text())
    assert manifest["status"] == "incomplete"


# ---------------------------------------------------------------- R2-8 (E5)
def test_transport_attempts_reach_the_prediction_record(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path)
    runner, _ = run(cfg, fake_dataset, tiny_sample, factory(Letter, attempts=3))
    assert {r["attempts"] for r in rows_of(runner.run_dir)} == {3}
    summary = json.loads((runner.run_dir / "metrics.json").read_text())
    assert summary["models"]["stub"]["attempts_mean"] == 3.0


# ---------------------------------------------------------------- R2-3
def test_random_baseline_is_a_pure_function_of_seed_and_prompt():
    a, b = RandomBaselineAdapter(seed=7), RandomBaselineAdapter(seed=7)
    first = [a.generate(p, 1).text for p in ("q1", "q2", "q3")]
    shuffled = [b.generate(p, 1).text for p in ("q3", "q1", "q2")]
    assert (first[0], first[1], first[2]) == (shuffled[1], shuffled[2], shuffled[0])
    assert a.generate("q1", 1).text == first[0]


def test_random_baseline_seed_is_part_of_its_cache_identity():
    assert RandomBaselineAdapter(seed=1).metadata["requested_revision"] != (
        RandomBaselineAdapter(seed=2).metadata["requested_revision"]
    )


# ---------------------------------------------------------------- R2-4
def test_unrounded_scores_do_not_collapse_into_a_tie(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path)
    runner, _ = run(
        cfg, fake_dataset, tiny_sample,
        lambda spec, cfg, sample: Scorer([0.5, 0.5000004, 0.1, 0.1]),
    )
    assert {r["pred"] for r in rows_of(runner.run_dir)} == {"B"}


# ---------------------------------------------------------------- R2-5 (E3/E4)
@pytest.mark.parametrize(
    "text,expected",
    [
        ("Answer: Because the sky is blue", None),
        ("The answer is A.", "A"),
        ("Answer: B. Option C is wrong.", None),
        ("answer: (D)", "D"),
    ],
)
def test_marked_answer_needs_a_boundary_and_no_conflict(text, expected):
    assert extract_letter(text)[0] == expected


# ---------------------------------------------------------------- R2-12 (E10)
def test_cache_rerun_keeps_recorded_latency(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path)
    runner, _ = run(cfg, fake_dataset, tiny_sample, factory(Letter))
    before = json.loads((runner.run_dir / "metrics.json").read_text())["models"]["stub"]

    (runner.run_dir / "predictions.jsonl").unlink()
    runner2, _ = run(cfg, fake_dataset, tiny_sample, factory(Letter))
    after = json.loads((runner2.run_dir / "metrics.json").read_text())["models"]["stub"]

    assert after["cache_hit_rate"] == 1.0
    assert after["latency_ms_measured"]["n"] == 0
    assert after["latency_ms_recorded"] == before["latency_ms_recorded"]
    assert after["overall_accuracy"] == before["overall_accuracy"]


# ---------------------------------------------------------------- R2-9
def test_offline_mode_disables_remote_adapters(tmp_path):
    from pega_bench.adapters import build_adapter

    cfg = make_cfg(tmp_path, offline=True)
    spec = {
        "key": "remote",
        "backend": "openai_compat",
        "model": "m",
        "base_url": "https://example.test/v1",
        "api_key_env": "SOME_UNSET_KEY_FOR_TEST",
    }
    adapter = build_adapter(spec, cfg)
    with pytest.raises(AdapterUnavailable) as excinfo:
        adapter.prepare()
    assert excinfo.value.fatal is False


def test_offline_flag_reaches_the_local_adapter(tmp_path):
    from pega_bench.adapters import build_adapter

    cfg = make_cfg(tmp_path, offline=True)
    adapter = build_adapter(
        {"key": "local", "backend": "local_hf", "model_id": "x"}, cfg
    )
    assert adapter.offline is True


# ---------------------------------------------------------------- R2-6
def test_dataset_fingerprint_change_refuses_to_reuse_the_sample(tmp_path):
    ds = FakeDataset(make_rows())
    ds._fingerprint = "aaa"
    cfg = make_cfg(tmp_path)
    path = tmp_path / "sample_manifest.json"
    first = load_or_create_manifest(cfg, ds, path)
    assert first["dataset_fingerprint"] == "aaa"

    ds._fingerprint = "bbb"
    with pytest.raises(DatasetError):
        load_or_create_manifest(cfg, ds, path)


# ---------------------------------------------------------------- R2-10 (E15)
def test_persistent_oom_aborts_one_model_and_continues(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path, models=[
        {"key": "broken", "backend": "local_hf", "model_id": "x"},
        {"key": "healthy", "backend": "local_hf", "model_id": "y"},
    ])

    class Oom(ModelAdapter):
        backend = "fake"
        scoring_mode = "generate"

        def __init__(self, key):
            self.key = key

        def generate(self, prompt, max_tokens):
            if self.key == "broken":
                raise AdapterAborted("persistent OOM")
            return GenResult(text="A")

    runner, result = run(cfg, fake_dataset, tiny_sample, lambda spec, cfg, sample: Oom(spec["key"]))
    assert result["exit_code"] == EXIT_OK
    rows = rows_of(runner.run_dir)
    broken = [r for r in rows if r["model_key"] == "broken"]
    assert len(broken) == 3
    assert {r["error_type"] for r in broken} == {"adapter_error"}
    assert all(r["parse_reason"] == "oom_aborted" for r in broken)
    healthy = [r for r in rows if r["model_key"] == "healthy"]
    assert len(healthy) == 3 and all(r["status"] == "ok" for r in healthy)
    manifest = json.loads((runner.run_dir / "manifest.json").read_text())
    assert manifest["models"]["broken"]["status"] == "aborted"


# ---------------------------------------------------------------- R2-11
def test_fallback_generation_is_recorded_with_the_mode_actually_used(
    tmp_path, fake_dataset, tiny_sample
):
    cfg = make_cfg(tmp_path)

    class Fallback(ModelAdapter):
        backend = "fake"
        scoring_mode = "logprob"
        supports_logprob = True

        def __init__(self):
            self.key = "fallback"

        def score_choices(self, prompt, choices):
            return None  # capability advertised, not delivered

        def generate(self, prompt, max_tokens):
            return GenResult(text="A")

    runner, _ = run(cfg, fake_dataset, tiny_sample, lambda *a: Fallback())
    assert {r["scoring_mode"] for r in rows_of(runner.run_dir)} == {"generate"}


def test_error_record_uses_the_adapter_attempt_count(tmp_path, fake_dataset, tiny_sample):
    cfg = make_cfg(tmp_path)

    class Failing(ModelAdapter):
        backend = "fake"
        scoring_mode = "generate"

        def __init__(self):
            self.key = "failing"
            self.last_attempts = 4

        def generate(self, prompt, max_tokens):
            raise AdapterError("rate_limited", "boom", retryable=True)

    runner, _ = run(cfg, fake_dataset, tiny_sample, lambda *a: Failing())
    assert {r["attempts"] for r in rows_of(runner.run_dir)} == {4}


# ---------------------------------------------------------------- R2-7 (documented)
def test_partial_read_quarantine_is_idempotent(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"model_key": "m", "question_id": "q"}\n{"broken": \n')
    records, warnings = read_predictions(path)
    assert ("m", "q") in records
    assert len(warnings) == 1
    # second read: bad bytes are gone, nothing is quarantined twice
    records2, warnings2 = read_predictions(path)
    assert records2.keys() == records.keys()
    assert warnings2 == []
