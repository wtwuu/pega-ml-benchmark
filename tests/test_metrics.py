"""Metric definitions: AC-14 (partition invariant) and AC-15 (golden values)."""

from __future__ import annotations

import pytest

from pega_bench import metrics as M


def rec(model, qid, status, pred=None, gold="A", subject="math", **kw):
    base = {
        "model_key": model,
        "question_id": qid,
        "subject": subject,
        "gold": gold,
        "pred": pred,
        "status": status,
        "scoring_mode": "generate",
        "latency_ms": kw.pop("latency_ms", 100.0),
        "wall_ms": 100.0,
        "attempts": 1,
        "cache_hit": False,
        "score_margin": None,
        "error_type": kw.pop("error_type", None),
    }
    base.update(kw)
    return base


def test_golden_8_items_5_correct_is_exactly_0625():
    records = [
        rec("m", f"q{i}", M.STATUS_OK, pred="A" if i < 5 else "B") for i in range(8)
    ]
    summary = M.summarize_model(records, with_ci=False)
    assert summary["overall_accuracy"] == 0.625
    assert summary["conditional_accuracy"] == 0.625
    assert summary["coverage"] == 1.0


def test_status_partition_invariant_holds():
    records = [
        rec("m", "q1", M.STATUS_OK, pred="A"),
        rec("m", "q2", M.STATUS_UNPARSEABLE),
        rec("m", "q3", M.STATUS_ERROR, error_type="timeout"),
        rec("m", "q4", M.STATUS_ERROR, error_type="rate_limited"),
    ]
    summary = M.summarize(list(records))
    M.check_invariant(summary)
    m = summary["models"]["m"]
    assert (m["n_ok"], m["n_unparseable"], m["n_error"], m["n_total"]) == (1, 1, 2, 4)


def test_failures_count_as_incorrect_for_overall_but_not_conditional():
    records = [
        rec("m", "q1", M.STATUS_OK, pred="A"),
        rec("m", "q2", M.STATUS_ERROR, error_type="timeout"),
        rec("m", "q3", M.STATUS_UNPARSEABLE),
    ]
    m = M.summarize_model(records, with_ci=False)
    assert m["overall_accuracy"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["conditional_accuracy"] == 1.0
    assert m["coverage"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["parse_rate"] == pytest.approx(0.5)


def test_all_failed_gives_zero_coverage_and_null_conditional():
    records = [rec("m", f"q{i}", M.STATUS_ERROR, error_type="timeout") for i in range(3)]
    m = M.summarize_model(records, with_ci=False)
    assert m["coverage"] == 0.0
    assert m["overall_accuracy"] == 0.0
    assert m["conditional_accuracy"] is None
    assert m["parse_rate"] is None  # zero denominator must not be 0.0
    assert m["error_types"] == {"timeout": 3}


def test_macro_equals_micro_under_equal_per_subject_sampling():
    records = []
    for subject in ("math", "law", "physics"):
        records.append(rec("m", f"{subject}-a", M.STATUS_OK, pred="A", subject=subject))
        records.append(rec("m", f"{subject}-b", M.STATUS_OK, pred="B", subject=subject))
    m = M.summarize_model(records, with_ci=False)
    assert m["overall_accuracy"] == m["macro_overall_accuracy"]
    assert abs(m["overall_accuracy"] - m["macro_overall_accuracy"]) < 1e-9


def test_weighted_accuracy_uses_supplied_weights():
    records = [
        rec("m", "a", M.STATUS_OK, pred="A", subject="big"),
        rec("m", "b", M.STATUS_OK, pred="B", subject="small"),
    ]
    m = M.summarize_model(records, subject_weights={"big": 0.9, "small": 0.1}, with_ci=False)
    assert m["weighted_accuracy"] == pytest.approx(0.9)


def test_logprob_mode_marks_parse_rate_not_applicable():
    records = [rec("m", "q1", M.STATUS_OK, pred="A", scoring_mode="logprob")]
    m = M.summarize_model(records, with_ci=False)
    assert m["parse_rate_applicable"] is False


def test_cache_hits_do_not_count_towards_measured_latency():
    records = [
        rec("m", "q1", M.STATUS_OK, pred="A", latency_ms=200.0),
        rec("m", "q2", M.STATUS_OK, pred="A", latency_ms=None, cache_hit=True),
    ]
    m = M.summarize_model(records, with_ci=False)
    assert m["latency_ms_measured"]["n"] == 1
    assert m["latency_ms_measured"]["mean"] == 200.0
    assert m["cache_hit_rate"] == 0.5


def test_bootstrap_ci_is_reproducible_and_ordered():
    records = []
    for subject in ("a", "b", "c", "d"):
        for i in range(2):
            records.append(rec("m", f"{subject}{i}", M.STATUS_OK, pred="A", subject=subject))
    first = M.summarize_model(records, seed=1)
    second = M.summarize_model(records, seed=1)
    assert first["ci95_macro"] == second["ci95_macro"]
    ci = first["ci95_macro"]
    assert ci["low"] <= ci["high"]
    assert ci["method"] == "stratified_bootstrap_over_subjects"
