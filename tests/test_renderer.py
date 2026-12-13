"""Renderer guarantees: numbers come from metrics.json, incomplete runs are refused (AC-17, AC-28)."""

from __future__ import annotations

import json

import pytest

from pega_bench.report import render


def make_run(tmp_path, *, status="complete", models=None):
    run_dir = tmp_path / "runs" / "abc123"
    run_dir.mkdir(parents=True)
    metrics = {
        "run_id": "abc123",
        "sample_sha256": "f" * 64,
        "sample_size_declared": 2,
        "k_per_subject": 1,
        "models": models
        or {
            "m1": {
                "n_total": 2,
                "n_ok": 2,
                "n_unparseable": 0,
                "n_error": 0,
                "n_correct": 1,
                "coverage": 1.0,
                "parse_rate": 1.0,
                "parse_rate_applicable": True,
                "overall_accuracy": 0.5,
                "conditional_accuracy": 0.5,
                "macro_overall_accuracy": 0.5,
                "weighted_accuracy": 0.5,
                "error_types": {},
                "tie_count": 0,
                "latency_ms_measured": {"mean": 100.0, "median": 100.0, "p95": 100.0, "n": 2},
                "latency_ms_total": {"mean": 100.0, "median": 100.0, "p95": 100.0, "n": 2},
                "attempts_mean": 1.0,
                "cache_hit_rate": 0.0,
                "per_subject": {"a": 0.5},
                "ci95_macro": {"low": 0.1, "high": 0.9, "iters": 1000, "method": "x"},
            }
        },
    }
    manifest = {
        "run_id": "abc123",
        "status": status,
        "reason": None if status == "complete" else "NO_USABLE_PREDICTIONS",
        "git": {"commit": "deadbeef"},
        "versions": {"python": "3.11.18", "torch": "2.15.0"},
        "device": "cpu",
        "sessions": [{"wall_s": 12.5}],
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics))
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    return run_dir


def test_refuses_incomplete_run(tmp_path):
    run_dir = make_run(tmp_path, status="incomplete")
    assert render.build_report(run_dir) == 4
    assert not (run_dir / "report.html").exists()


def test_accepts_complete_run_and_writes_both_documents(tmp_path):
    run_dir = make_run(tmp_path)
    assert render.build_report(run_dir) == 0
    report = (run_dir / "report.html").read_text()
    slides = (run_dir / "slides.html").read_text()
    assert "Automated Benchmark Pipeline for MMLU" in report
    assert "0.500" in report
    assert "slide" in slides


def test_numbers_assertion_catches_a_silent_drift():
    with pytest.raises(SystemExit):
        render.assert_numbers("<html>0.4</html>", ["0.5"])


def test_expected_values_include_accuracy_coverage_n_and_ci(tmp_path):
    run_dir = make_run(tmp_path)
    summary = json.loads((run_dir / "metrics.json").read_text())
    values = render.expected_values(summary)
    for required in ("0.500", "1.000", "2", "0.100", "0.900"):
        assert required in values


def test_empty_models_section_renders_without_crashing(tmp_path):
    run_dir = make_run(tmp_path, models={})
    assert render.build_report(run_dir) == 0


def test_value_binding_catches_swapped_model_rows(tmp_path):
    """R4-2: a value that exists but sits in the wrong model's row must fail."""
    run_dir = make_run(tmp_path)
    summary = json.loads((run_dir / "metrics.json").read_text())
    html_text = render.build_html(run_dir, summary, json.loads((run_dir / "manifest.json").read_text()))
    render.assert_table_binding(html_text, summary)  # baseline passes

    swapped = json.loads(json.dumps(summary))
    swapped["models"]["m1"]["overall_accuracy"] = 0.25
    with pytest.raises(SystemExit):
        render.assert_table_binding(html_text, swapped)


def test_parse_rate_is_na_where_extraction_does_not_apply(tmp_path):
    run_dir = make_run(tmp_path)
    summary = json.loads((run_dir / "metrics.json").read_text())
    summary["models"]["m1"]["scoring_mode"] = "synthetic"
    summary["models"]["m1"]["parse_rate_applicable"] = False
    manifest = json.loads((run_dir / "manifest.json").read_text())
    html_text = render.build_html(run_dir, summary, manifest)
    assert "<td>n/a</td>" in html_text
    assert "Parse rate is <span class=\"mono\">n/a</span>" in html_text


def test_seed_is_labelled_from_the_sample_manifest(tmp_path):
    run_dir = make_run(tmp_path)
    (run_dir / "sample_manifest.json").write_text(json.dumps({"seed": 424242}))
    summary = json.loads((run_dir / "metrics.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    html_text = render.build_html(run_dir, summary, manifest)
    assert "424242" in html_text
    assert "sampling seed" in html_text


def test_render_refuses_a_broken_status_partition(tmp_path):
    run_dir = make_run(tmp_path)
    summary = json.loads((run_dir / "metrics.json").read_text())
    summary["models"]["m1"]["n_total"] = 3  # 2 records, impossible
    (run_dir / "metrics.json").write_text(json.dumps(summary))
    with pytest.raises(AssertionError):
        render.build_report(run_dir)
