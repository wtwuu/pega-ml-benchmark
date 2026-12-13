"""Renderer consistency: six-model figures come from the verified comparison table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pega_bench.report import figures as F

ROOT = Path(__file__).resolve().parents[1]
HDR = ["model", "setup", "run_id", "overall_acc", "cond_acc", "coverage", "parse_rate", "n_unparseable",
       "n_error", "ci95_low", "ci95_high", "latency_ms_mean"]


def _write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HDR)
        w.writerows(rows)


def test_summary_from_comparison_marks_synthetic_parse_rate_na_and_kinds(tmp_path):
    p = tmp_path / "c.csv"
    _write(p, [
        ["random_baseline", "synthetic", "r1", 0.277, 0.277, 1.0, "", 0, 0, 0.22, 0.33, ""],
        ["qwen2.5-1.5b-instruct", "transformers / CPU / fp32", "r1", 0.572, 0.574, 1.0, 0.997, 1, 0, 0.5, 0.64, 1074],
        ["mlx-phi-4-4bit", "MLX / Metal GPU / 4-bit", "r2", 0.761, 0.804, 1.0, 0.947, 15, 0, 0.7, 0.81, 2384],
    ])
    s = F.summary_from_comparison(p)["models"]
    assert s["random_baseline"]["parse_rate_applicable"] is False
    assert s["mlx-phi-4-4bit"]["parse_rate_applicable"] is True and s["mlx-phi-4-4bit"]["overall_accuracy"] == 0.761
    kinds = {k: F._kind(k, m) for k, m in s.items()}
    assert kinds == {"random_baseline": "synthetic", "qwen2.5-1.5b-instruct": "cpu", "mlx-phi-4-4bit": "mlx"}


def test_all_three_figures_render_six_entries(tmp_path):
    p = tmp_path / "c.csv"
    _write(p, [
        ["random_baseline", "synthetic", "r1", 0.277, 0.277, 1.0, "", 0, 0, 0.22, 0.33, ""],
        ["majority_baseline", "synthetic (dev-split letter)", "r1", 0.242, 0.242, 1.0, "", 0, 0, 0.19, 0.29, ""],
        ["qwen2.5-1.5b-instruct", "transformers / CPU / fp32", "r1", 0.572, 0.574, 1.0, 0.997, 1, 0, 0.5, 0.64, 1074],
        ["smollm2-360m-instruct", "transformers / CPU / fp32", "r1", 0.249, 0.256, 1.0, 0.972, 8, 0, 0.2, 0.3, 450],
        ["mlx-qwen2.5-7b-instruct-4bit", "MLX / Metal GPU / 4-bit", "r2", 0.712, 0.712, 1.0, 1.0, 0, 0, 0.65, 0.78, 1023],
        ["mlx-phi-4-4bit", "MLX / Metal GPU / 4-bit", "r3", 0.761, 0.804, 1.0, 0.947, 15, 0, 0.7, 0.81, 2384],
    ])
    s = F.summary_from_comparison(p)
    for fn in (F.accuracy_figure, F.reliability_figure, F.tradeoff_figure):
        out = tmp_path / f"{fn.__name__}.png"
        fn(s, out)
        assert out.stat().st_size > 5000


def test_committed_comparison_matches_formal_run_metrics():
    """The table behind the figures equals the original metrics.json of each formal run (when present locally)."""
    rows = list(csv.DictReader((ROOT / "docs" / "comparison.csv").read_text().splitlines()))
    assert len(rows) == 6
    for r in rows:
        mj = ROOT / "runs" / r["run_id"] / "metrics.json"
        if not mj.exists():  # runs/ is git-ignored
            continue
        m = json.loads(mj.read_text())["models"][r["model"]]
        assert float(r["overall_acc"]) == m["overall_accuracy"]
        assert float(r["cond_acc"]) == m["conditional_accuracy"]
        assert (r["parse_rate"] == "") == (r["model"] in ("random_baseline", "majority_baseline"))
