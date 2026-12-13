# Reported run artifacts

- run_id: `433a29021ba7`
- git commit at packaging: `42e1f10`
- rows in predictions.jsonl: 1140
- produced by: `make package` (`scripts/package_submission.sh`)

| File | What it is |
|---|---|
| `metrics.json` | metrics written at finalisation (source for Table A) |
| `metrics.recomputed.json` | same metrics recomputed from `predictions.jsonl` with `pega-bench eval` |
| `manifest.json` | run identity, sessions, git, versions, model status |
| `sample_manifest.json` | the exact 285-item stratified slice + dataset fingerprint |
| `config.resolved.json` | effective config actually executed |
| `predictions.jsonl` | append-only single source of truth (1 row per model x item) |
| `pilot-scoring-mode.json` | scoring-mode pilot used by ADR-03 and slide 5 |
| `gemini_incomplete/` (see also quota_429_observed.txt) | quota-limited Gemini run (10/285 answered) + 12-item dev smoke: integration evidence, NOT a score |
| `mlx_runs/<id>/` | MLX extension runs 2a14989c051b (Qwen2.5-7B 4-bit) and 3acf69931957 (Phi-4 4-bit): original artifacts |
| `comparison.md`, `comparison.csv`, `mlx_experiment.md` | six-model comparison built from the three formal runs; MLX experiment record |
| `ai_log_evidence/` | final tool list, AI Studio screenshots (Free tier, Default Gemini Project, no billing) |
| `SHA256SUMS` | checksums; verify with `shasum -a 256 -c SHA256SUMS` |

Verify the report numbers:

```
shasum -a 256 -c SHA256SUMS
.venv/bin/python -m pega_bench.cli eval --run runs/433a29021ba7   # recompute and compare
```
