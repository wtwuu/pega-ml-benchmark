"""CLI entry point (SPEC §10)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pega_bench.config import ConfigError, load_config
from pega_bench.runner import Runner
from pega_bench.sampler import DatasetError

EXIT_CONFIG = 4


def _add_runtime_overrides(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", help="comma-separated model keys to run")
    parser.add_argument("--limit", type=int, help="cap the number of items")
    parser.add_argument("--offline", action="store_true", default=None)
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--retry-errors", action="store_true", dest="retry_errors")
    parser.add_argument("--force", action="store_true", default=None)
    parser.add_argument("--request-budget", type=int, dest="request_budget")
    parser.add_argument("--device", choices=["auto", "cpu", "mps"])
    parser.add_argument("--max-prompt-tokens", type=int, dest="max_prompt_tokens")
    parser.add_argument("--timeout-per-request", type=float, dest="timeout_s")


def _overrides_from_args(args) -> dict:
    runtime = {
        "limit": getattr(args, "limit", None),
        "offline": getattr(args, "offline", None),
        "retry_errors": getattr(args, "retry_errors", None),
        "request_budget": getattr(args, "request_budget", None),
        "device": getattr(args, "device", None),
        "max_prompt_tokens": getattr(args, "max_prompt_tokens", None),
        "timeout_s": getattr(args, "timeout_s", None),
        "force": getattr(args, "force", None),
    }
    return {"runtime": {k: v for k, v in runtime.items() if v is not None}}


def _filter_models(cfg: dict, keys: str | None) -> None:
    if not keys:
        return
    wanted = {k.strip() for k in keys.split(",") if k.strip()}
    known = {m["key"] for m in cfg["models"]}
    unknown = wanted - known
    if unknown:
        raise ConfigError(f"unknown model keys: {sorted(unknown)}")
    cfg["models"] = [m for m in cfg["models"] if m["key"] in wanted]


def cmd_run(args) -> int:
    try:
        cfg = load_config(args.config, _overrides_from_args(args))
        _filter_models(cfg, args.models)
        runner = Runner(cfg)
        runner.preflight()
        result = runner.run()
    except (ConfigError, DatasetError) as exc:
        print(f"[config-error] {exc}", file=sys.stderr)
        return EXIT_CONFIG

    summary = result["summary"]
    print(f"run_id: {result['run_id']}  dir: {result['run_dir']}")
    if result["reason"]:
        print(f"reason: {result['reason']}")
    print(f"{'model':32} {'overall':>8} {'cond.':>8} {'cov.':>6} {'n':>5} {'ms/item':>9}")
    for name, m in summary["models"].items():
        def fmt(v):
            return "-" if v is None else f"{v:.3f}"

        latency = m["latency_ms_measured"]["mean"]
        print(
            f"{name:32} {fmt(m['overall_accuracy']):>8} "
            f"{fmt(m['conditional_accuracy']):>8} {fmt(m['coverage']):>6} "
            f"{m['n_total']:>5} {'-' if latency is None else f'{latency:.0f}':>9}"
        )
    print(f"exit: {result['exit_code']}")
    return result["exit_code"]


def cmd_eval(args) -> int:
    from pega_bench import metrics as M
    from pega_bench.runner import read_predictions

    run_dir = Path(args.run)
    pred_path = run_dir / "predictions.jsonl"
    if not pred_path.exists():
        print(f"[config-error] no predictions at {pred_path}", file=sys.stderr)
        return EXIT_CONFIG
    records, warnings = read_predictions(pred_path)
    summary = M.summarize(list(records.values()))
    M.check_invariant(summary)
    out = run_dir / "metrics.recomputed.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps({k: v["overall_accuracy"] for k, v in summary["models"].items()}, indent=2))
    if warnings:
        print(f"warnings: {len(warnings)}", file=sys.stderr)
    print(f"written: {out}")
    return 0


def cmd_report(args) -> int:
    from pega_bench.report.render import build_report

    return build_report(Path(args.run), Path(args.out) if args.out else None)


def cmd_sample(args) -> int:
    try:
        cfg = load_config(args.config)
        runner = Runner(cfg)
        runner.preflight()
    except (ConfigError, DatasetError) as exc:
        print(f"[config-error] {exc}", file=sys.stderr)
        return EXIT_CONFIG
    print(json.dumps({
        "run_id": runner.run_id,
        "sample_size": runner.sample["sample_size"],
        "subjects": runner.sample["subjects"],
        "sha256": runner.sample["sha256"],
        "path": str(runner.run_dir / "sample_manifest.json"),
    }, indent=2))
    return 0


def cmd_log(args) -> int:
    import subprocess

    script = Path("scripts/export_ai_log.sh")
    if not script.exists():
        print(f"[config-error] missing {script}", file=sys.stderr)
        return EXIT_CONFIG
    return subprocess.call(["bash", str(script)])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="pega-bench", description="MMLU benchmark pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="execute a benchmark run")
    p_run.add_argument("--config", required=True)
    _add_runtime_overrides(p_run)
    p_run.set_defaults(func=cmd_run)

    p_eval = sub.add_parser("eval", help="recompute metrics from predictions.jsonl")
    p_eval.add_argument("--run", required=True)
    p_eval.set_defaults(func=cmd_eval)

    p_report = sub.add_parser("report", help="render report.html from a run")
    p_report.add_argument("--run", required=True)
    p_report.add_argument("--out")
    p_report.set_defaults(func=cmd_report)

    p_sample = sub.add_parser("sample", help="materialise the sample manifest")
    p_sample.add_argument("--config", required=True)
    p_sample.set_defaults(func=cmd_sample)

    p_log = sub.add_parser("log", help="export AI collaboration evidence")
    p_log.add_argument("--export", action="store_true")
    p_log.set_defaults(func=cmd_log)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
