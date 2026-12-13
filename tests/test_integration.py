"""Integration: 5-10 real MMLU items through a real local model (AC-18).

Skipped by default (`-m "not integration"`). Run with `make test-int`.
Requires the weights to be cached (`make download`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[1]


def test_real_pipeline_on_ten_items(tmp_path):
    torch = pytest.importorskip("torch")
    from pega_bench.config import load_config
    from pega_bench.runner import Runner

    cfg = load_config(
        ROOT / "configs/smoke.yaml",
        {"runtime": {"limit": 5, "device": "cpu"}},
    )
    cfg["paths"] = {"runs": str(tmp_path / "runs"), "cache": str(tmp_path / "cache")}
    cfg["models"] = [
        m for m in cfg["models"] if m["key"] == "smollm2-360m-instruct"
    ]
    cfg["models"][0]["scoring_mode"] = "logprob"

    runner = Runner(cfg, root=tmp_path)
    runner.preflight()
    result = runner.run()

    assert result["exit_code"] == 0
    summary = json.loads((runner.run_dir / "metrics.json").read_text())
    model = summary["models"]["smollm2-360m-instruct"]
    assert model["n_total"] == 5
    assert model["coverage"] == 1.0
    assert model["parse_rate_applicable"] is False  # logprob: no extraction step
    assert model["overall_accuracy"] is not None

    manifest = json.loads((runner.run_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["sample_manifest_sha256"]
    assert manifest["git"]
    assert manifest["versions"]["torch"]

    # determinism: same config twice → same sample manifest digest
    runner2 = Runner(cfg, root=tmp_path)
    runner2.preflight()
    assert runner2.sample["sha256"] == runner.sample["sha256"]
