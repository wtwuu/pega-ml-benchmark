"""Verify the formal runs and build the comparison table from their original artifacts.

Read-only on run dirs (repair=False). Writes docs/comparison.md and docs/comparison.csv and prints a verification report.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pega_bench import metrics as M  # noqa: E402
from pega_bench.runner import read_predictions  # noqa: E402

RUNS = ["433a29021ba7", "2a14989c051b", "3acf69931957"]
EXPECTED_SHA = "8cc20462b24bcd9a504c89542d4f7955fa42d8fe8d1c4c19d506541f213ce2ce"
SYNTH = ("random_baseline", "majority_baseline")
SETUP = {
    "random_baseline": "synthetic",
    "majority_baseline": "synthetic (dev-split letter)",
    "qwen2.5-1.5b-instruct": "transformers / CPU / fp32",
    "smollm2-360m-instruct": "transformers / CPU / fp32",
    "mlx-qwen2.5-7b-instruct-4bit": "MLX / Metal GPU / 4-bit",
    "mlx-phi-4-4bit": "MLX / Metal GPU / 4-bit",
}
ORDER = list(SETUP)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    root = Path("runs")
    ok = True
    rows, ver, all_ids = [], [], []
    for rid in RUNS:
        d = root / rid
        cfg = json.loads((d / "config.resolved.json").read_text())
        man = json.loads((d / "manifest.json").read_text())
        samp = json.loads((d / "sample_manifest.json").read_text())
        met = json.loads((d / "metrics.json").read_text())
        recs, warns = read_predictions(d / "predictions.jsonl", repair=False)
        raw_lines = sum(1 for _ in open(d / "predictions.jsonl"))
        by = {}
        for r in recs.values():
            by.setdefault(r["model_key"], []).append(r)
        recomputed = M.summarize(list(recs.values()))
        M.check_invariant(recomputed)
        diffs = []
        ids = [it["question_id"] for it in samp["items"]]
        digest = hashlib.sha256(json.dumps(ids, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if digest != samp["sha256"] or digest != EXPECTED_SHA:
            diffs.append(("sample", "recomputed sha", digest, EXPECTED_SHA))
        if raw_lines != len(recs) or warns:
            diffs.append(("predictions", "duplicates/malformed", raw_lines, len(recs)))
        all_ids.append(ids)
        for k, vs in by.items():
            if sorted(r["question_id"] for r in vs) != sorted(ids):
                diffs.append((k, "prediction ids != sample ids", None, None))
        for k, m in met["models"].items():
            for f in ("overall_accuracy", "conditional_accuracy", "coverage", "parse_rate",
                      "n_total", "n_ok", "n_unparseable", "n_error", "n_correct", "n_correct",
                      "macro_overall_accuracy", "ci95_macro", "error_types", "per_subject",
                      "parse_rate_applicable"):
                if f == "parse_rate_applicable" and k in SYNTH:
                    continue  # historical synthetic records carry no backend id; shown as n/a by key
                if m[f] != recomputed["models"][k][f]:
                    diffs.append((k, f, m[f], recomputed["models"][k][f]))
        n_items = {k: len(v) for k, v in by.items()}
        qids = {frozenset(r["question_id"] for r in v) for v in by.values()}
        check = {
            "n=285 per model": all(n == 285 for n in n_items.values()),
            "same question set": len(qids) == 1,
            "sample sha": samp["sha256"],
            "prompt": cfg["prompt"], "decoding": cfg["decoding"], "dataset_rev": cfg["dataset"]["revision"],
            "recompute diffs": diffs,
        }
        ok &= check["n=285 per model"] and check["same question set"] and not diffs
        ver.append((rid, man["git"], check, sha(d / "predictions.jsonl")[:12], sha(d / "metrics.json")[:12],
                    {k: v.get("metadata", {}).get("resolved_revision") for k, v in (man.get("models") or {}).items()}))
        for k, m in met["models"].items():
            lat = m["latency_ms_measured"]["mean"]
            ci = m["ci95_macro"]
            rows.append({
                "model": k, "setup": SETUP[k], "run_id": rid,
                "overall_acc": m["overall_accuracy"], "cond_acc": m["conditional_accuracy"],
                "coverage": m["coverage"],
                "parse_rate": None if k in SYNTH else m["parse_rate"],
                "n_unparseable": m["n_unparseable"], "n_error": m["n_error"],
                "ci95_low": ci["low"], "ci95_high": ci["high"],
                "latency_ms_mean": None if k in SYNTH else lat,
            })
    ok &= all(i == all_ids[0] for i in all_ids)  # identical ordered question ids across runs
    shas = {v[2]["sample sha"] for v in ver}
    ok &= len(shas) == 1
    ok &= len({json.dumps([v[2]["prompt"], v[2]["decoding"], v[2]["dataset_rev"]], sort_keys=True) for v in ver}) == 1
    for rid, git, c, ph, mh, revs in ver:
        print(rid, git, "\n   ", c, "\n    pred", ph, "metrics", mh, revs)
    print("ALL OK" if ok else "FAILED")

    rows.sort(key=lambda r: ORDER.index(r["model"]))
    Path("docs").mkdir(exist_ok=True)
    with open("docs/comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    fmt = lambda v, p=3: "n/a" if v is None else f"{v:.{p}f}"
    lines = ["| Model | Setup | Run ID | Overall acc. | Cond. acc. | Coverage | Parse rate | Unparseable | 95% CI | Mean ms/item |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lat = "n/a" if r["latency_ms_mean"] is None else f"{r['latency_ms_mean']:.0f}"
        lines.append(f"| {r['model']} | {r['setup']} | `{r['run_id']}` | {fmt(r['overall_acc'])} | {fmt(r['cond_acc'])} | "
                     f"{fmt(r['coverage'])} | {fmt(r['parse_rate'])} | {r['n_unparseable']} | "
                     f"{r['ci95_low']:.3f}–{r['ci95_high']:.3f} | {lat} |")
    Path("docs/comparison.md").write_text(
        "# Comparison of formal runs (generated by scripts/verify_and_compare.py from original run artifacts)\n\n"
        + "\n".join(lines)
        + "\n\nOverall accuracy counts unparseable/error as wrong; conditional accuracy = correct / parseable. "
        "CI: stratified bootstrap over subjects. Latency is not comparable on parameter count: "
        "backend, device and precision differ between CPU/fp32 and MLX/Metal/4-bit rows.\n")
    print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
