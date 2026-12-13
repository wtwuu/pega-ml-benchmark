#!/usr/bin/env bash
# Bundle the exact artifacts behind the reported run (SPEC §13 / deliverable list).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

RUN="${1:-runs/433a29021ba7}"
OUT="submission/artifacts"

if [ ! -f "$RUN/metrics.json" ]; then
  echo "[package] $RUN has no metrics.json" >&2
  exit 1
fi

rm -rf "$OUT"
mkdir -p "$OUT"

for f in metrics.json metrics.recomputed.json manifest.json sample_manifest.json \
         config.resolved.json predictions.jsonl; do
  [ -f "$RUN/$f" ] && cp "$RUN/$f" "$OUT/$f"
done
cp docs/ai_log/decisions/pilot-scoring-mode.json "$OUT/pilot-scoring-mode.json"

# Incomplete cloud-reference evidence (NOT a score): quota-limited Gemini run + smoke run.
INC="$OUT/gemini_incomplete"
mkdir -p "$INC/smoke_dev_12"
for f in manifest.json config.resolved.json predictions.jsonl sample_manifest.json; do
  [ -f runs/2c4ca9e47037/$f ] && cp runs/2c4ca9e47037/$f "$INC/$f"
  [ -f runs/e1b10d28be2a/$f ] && cp runs/e1b10d28be2a/$f "$INC/smoke_dev_12/$f"
done
cp docs/ai_log/step3-cloud-reference.md "$INC/README.md"
[ -f docs/ai_log/evidence/quota_429_observed.txt ] && cp docs/ai_log/evidence/quota_429_observed.txt "$INC/"

# MLX extension runs (separate formal runs; original artifacts, never merged into one run).
for R in 2a14989c051b 3acf69931957; do
  mkdir -p "$OUT/mlx_runs/$R"
  for f in metrics.json metrics.recomputed.json manifest.json sample_manifest.json config.resolved.json predictions.jsonl; do
    [ -f "runs/$R/$f" ] && cp "runs/$R/$f" "$OUT/mlx_runs/$R/$f"
  done
done
cp docs/comparison.md docs/comparison.csv docs/mlx_experiment.md "$OUT/"
# Tool-usage evidence: tools list, AI Studio screenshots (free tier / no billing).
mkdir -p "$OUT/ai_log_evidence"
cp docs/ai_log/tools.md "$OUT/ai_log_evidence/"
cp docs/ai_log/evidence/README.md docs/ai_log/evidence/gemini_*.png "$OUT/ai_log_evidence/"

# Privacy: drop machine-local paths (the config's `_source` may point into a user/temp directory).
.venv/bin/python - "$OUT" <<'PY'
import json, pathlib, sys
for p in pathlib.Path(sys.argv[1]).rglob("config.resolved.json"):
    d = json.loads(p.read_text())
    if "_source" in d:
        d["_source"] = "<local path redacted>"
        p.write_text(json.dumps(d, indent=2, sort_keys=True) + "\n")
PY

(
  cd "$OUT"
  find . -type f ! -name SHA256SUMS | sort | xargs shasum -a 256 > SHA256SUMS
)

RUN_ID="$(basename "$RUN")"
COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
{
  echo "# Reported run artifacts"
  echo
  echo "- run_id: \`$RUN_ID\`"
  echo "- git commit at packaging: \`$COMMIT\`"
  echo "- rows in predictions.jsonl: $(wc -l < "$OUT/predictions.jsonl" | tr -d ' ')"
  echo "- produced by: \`make package\` (\`scripts/package_submission.sh\`)"
  echo
  echo "| File | What it is |"
  echo "|---|---|"
  echo "| \`metrics.json\` | metrics written at finalisation (source for Table A) |"
  echo "| \`metrics.recomputed.json\` | same metrics recomputed from \`predictions.jsonl\` with \`pega-bench eval\` |"
  echo "| \`manifest.json\` | run identity, sessions, git, versions, model status |"
  echo "| \`sample_manifest.json\` | the exact 285-item stratified slice + dataset fingerprint |"
  echo "| \`config.resolved.json\` | effective config actually executed |"
  echo "| \`predictions.jsonl\` | append-only single source of truth (1 row per model x item) |"
  echo "| \`pilot-scoring-mode.json\` | scoring-mode pilot used by ADR-03 and slide 5 |"
  echo "| \`gemini_incomplete/\` (see also quota_429_observed.txt) | quota-limited Gemini run (10/285 answered) + 12-item dev smoke: integration evidence, NOT a score |"
  echo "| \`mlx_runs/<id>/\` | MLX extension runs 2a14989c051b (Qwen2.5-7B 4-bit) and 3acf69931957 (Phi-4 4-bit): original artifacts |"
  echo "| \`comparison.md\`, \`comparison.csv\`, \`mlx_experiment.md\` | six-model comparison built from the three formal runs; MLX experiment record |"
  echo "| \`ai_log_evidence/\` | final tool list, AI Studio screenshots (Free tier, Default Gemini Project, no billing) |"
  echo "| \`SHA256SUMS\` | checksums; verify with \`shasum -a 256 -c SHA256SUMS\` |"
  echo
  echo "Verify the report numbers:"
  echo
  echo '```'
  echo "shasum -a 256 -c SHA256SUMS"
  echo ".venv/bin/python -m pega_bench.cli eval --run $RUN   # recompute and compare"
  echo '```'
} > "$OUT/index.md"

echo "[package] wrote $OUT ($(ls "$OUT" | wc -l | tr -d ' ') files, $(du -sh "$OUT" | cut -f1))"
