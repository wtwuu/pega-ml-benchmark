# pega-ml-benchmark

An automated, reproducible benchmark pipeline for **MMLU**, built for the Pegatron ML
Engineer assignment (Assignment 2). One command evaluates several model backends on a fixed
stratified sample and emits machine-readable artifacts plus a PDF report whose numbers are
generated from those artifacts.

```
make setup      # python 3.11 venv + pinned deps
make run-smoke  # 57-item stratified run (local models, ~2 min on CPU)
make demo       # offline 6-item demo (~6 s): fresh inference on the first run, cache replay after
make run-main   # 285-item reported run
make pdf RUN=runs/<run_id>
```

## What it measures

| Metric | Definition | Why it exists |
|---|---|---|
| **Overall accuracy** | `correct / n` | primary metric; inference failures count as incorrect (conservative) |
| **Conditional accuracy** | `correct / ok` | quality on items the model actually answered |
| **Coverage** | `(ok + unparseable) / n` | did the backend produce anything at all |
| **Parse rate** | `ok / (ok + unparseable)` | did our extractor work (n/a for synthetic/logprob modes) |
| **Macro accuracy** | mean of per-subject accuracy | ranking metric (equals overall under equal-per-subject sampling) |
| **Latency** | per-item ms, cache misses only | cost dimension |

Failures are kept as three distinct states — `ok`, `unparseable`, `error` — so a broken
harness cannot hide behind a low score. `ok + unparseable + error = n` is asserted.

## Architecture

```
configs/*.yaml → cli → runner → sampler (cais/mmlu test split, stratified)
                       ├── cache (content-addressed, resume)
                       ├── adapters (random | majority | local_hf | openai_compat)
                       └── runs/<run_id>/{manifest.json, sample_manifest.json,
                                          predictions.jsonl, metrics.json, report_data.json}
                     → report/ (figures + HTML + Chrome headless PDF)
```

- `run_id = sha256(effective config)[:12]` — the config **including CLI overrides**, prompt id
  and model revisions. Re-running the same command resumes; changing anything that could
  change results starts a new run.
- `predictions.jsonl` is append-only and is the single source of truth; `metrics.json` is
  written only at finalisation and can be recomputed with `pega-bench eval --run <dir>`.
- Retry / backoff / request budget apply **only** to network adapters. Local inference
  failures are deterministic, so retrying them would only burn the clock.

## Configuration

```yaml
sample:   {preset: main, k_per_subject: 5, seed: 20261213}
decoding: {temperature: 0.0, top_p: 1.0, max_tokens: 8}
runtime:  {device: cpu, timeout_s: 60, max_retries: 3, request_budget: 400}
models:
  - {key: random_baseline, backend: random}
  - {key: qwen2.5-1.5b-instruct, backend: local_hf,
     model_id: Qwen/Qwen2.5-1.5B-Instruct, scoring_mode: generate}
  - {key: gemini-2.0-flash, backend: openai_compat, model: gemini-2.0-flash,
     base_url: https://generativelanguage.googleapis.com/v1beta/openai/,
     api_key_env: GEMINI_API_KEY}
```

**Fresh inference vs. cache replay.** `make demo` always rewrites its predictions (`force: true`), but
its responses are cached in `cache/demo`. The first run (or any run after `rm -rf cache/demo`)
performs real inference and reports measured `ms/item`; later runs replay cached answers, marked
`cache_hit=true` with no measured latency (the `ms/item` column shows `-`). Cached latency is
never a performance measurement. For a fresh reported run use an empty cache directory
(`paths.cache`) and check that `cache_hit` is false for every prediction.

Backends: `random`, `majority`, `local_hf`, `openai_compat`. A missing `GEMINI_API_KEY`
marks that model `skipped` instead of failing the run.

## Adding a model

Implement four methods from `pega_bench/adapters/base.py`
(`prepare`, `score_choices`, `generate`, `close`), register it in
`pega_bench/adapters/__init__.py`, add a config entry. The shared contract test suite picks it
up automatically.

## CLI

```
pega-bench run     --config configs/main.yaml [--models a,b] [--limit N] [--offline]
                   [--retry-errors] [--device cpu|mps|auto] [--request-budget N]
pega-bench eval    --run runs/<id>          # recompute metrics from predictions.jsonl
pega-bench report  --run runs/<id>          # metrics.json → report.html (numbers verified)
pega-bench sample  --config configs/main.yaml
pega-bench log     --export                 # AI collaboration evidence → docs/ai_log/
```

## Testing

```
make test      # unit + contract, offline, < 5 s
make test-int  # integration: 5-10 real items, one local model (marked `integration`)
```

133 offline tests (plus 1 deselected integration test) in about 5 seconds; they also pass without mlx-lm installed. Covered failure modes: all items failing, all models
skipped, corrupt weights (exit 4), empty dataset, ambiguous/unparseable answers, 429 → retry →
success, retry exhaustion, context overflow, persistent OOM abort, truncated prediction file,
resume after `Ctrl-C`, budget exhaustion, cache invalidation, dataset fingerprint drift,
offline mode, renderer refusing an incomplete run, and model/value binding in the report.

## Environment pitfalls (learned the hard way)

1. **Python 3.11 required** — torch has no wheels for the system's 3.15. See `docs/env.md`.
2. **MPS crashes the process** on this machine (torch 2.15 + Metal, uncatchable Objective-C
   exception), so `device: cpu` is the default. `--device mps` is opt-in.
3. **An expired `~/.cache/huggingface/token` breaks public downloads** with a misleading
   `Repository Not Found`. The pipeline passes `token=False` explicitly.

## Results

The technical report (3 pages) and slides are delivered separately by email and are not part of this repository; `make pdf RUN=runs/<id>` regenerates them. `runs/` is git-ignored, so the exact
artifacts behind the report (metrics, manifests, predictions, resolved config, checksums) are
copied to `submission/artifacts/`.

**Reported run: `runs/433a29021ba7`** (commit `bf2fd7f`, clean tree, pinned dataset/model
revisions, fresh inference, sample sha256 `8cc20462…ce2ce`, 285 items):

| Model | Accuracy | Notes |
|---|---|---|
| Qwen2.5-1.5B-Instruct | 0.572 (163/285) | 1 unparseable |
| SmolLM2-360M-Instruct | 0.249 (71/285) | 8 unparseable |
| Random baseline | 0.277 (79/285) | deterministic per (seed, prompt) |
| Majority baseline | 0.242 (69/285) | letter `D` chosen from the MMLU **dev** split (test labels not used) |

The earlier run `34db4668ffe5` is kept as history: its majority row (0.277, letter B) used test
labels (leak, found in review R5) and is superseded. The Error Analysis (`docs/error_analysis.md`)
describes that earlier run; its local-model numbers are identical to this run's.

**Cloud reference: incomplete, not scored.** Gemini 3.8 Flash (free tier) passed a 12-item dev smoke
test, but the free tier allows only 20 requests/day per model, so the 285-item run answered 10 items
and is excluded; Gemma 4 31B returned 503s at ~30 s/request and was not run. No cloud accuracy is
claimed and nothing is ranked against the complete local results. Evidence:
`docs/ai_log/step3-cloud-reference.md`, `submission/artifacts/gemini_incomplete/`.

## Optional MLX backend (Apple silicon)

`backend: mlx_lm` runs 4-bit MLX models on the Metal GPU. It is optional: `mlx_lm` is imported lazily, so on
non-Apple-silicon machines (or without the package) the registry, the CPU `local_hf` backend, the baselines and
all 133 tests work unchanged (verified with `mlx`/`mlx_lm` import blocked); only an `mlx_lm` model entry would
fail at load with exit code 4. Tested versions: **mlx-lm 0.32.2, mlx 0.32.5**, MacBook Air M3, 16 GB.

```
.venv/bin/python -m pip install -r requirements-mlx.txt   # Apple silicon only (mlx-lm 0.32.2)
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pega_bench.cli run --config configs/mlx_qwen7b.yaml
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 .venv/bin/python -m pega_bench.cli run --config configs/mlx_phi4.yaml
.venv/bin/python scripts/verify_and_compare.py         # verifies the 3 formal runs, writes docs/comparison.{md,csv}
```
(Weights must be in the HF cache first; the configs pin revisions.) The two models are run one at a time. Identical
protocol to the main run (285 items, sample sha256 above, zero-shot `zs_v1`, temperature 0, 8-token cap, same parser).

| Model | Run | Overall | Cond. | Unparseable | Mean s/item |
|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct 4-bit (`c26a38f6…`) | `2a14989c051b` | **0.712** | 0.712 | 0 | 1.02 |
| Phi-4 4-bit (`fc0f8f23…`) | `3acf69931957` | **0.761** | 0.804 | **15** | 2.38 |

Phi-4's Overall Accuracy is 0.761; 0.804 is its *conditional* accuracy over the 270 parseable answers. The 15
unparseable outputs (explanation started inside the 8-token cap) count as wrong; parser and cap were not changed after
seeing results. Latency is **not** comparable with the CPU/fp32 rows on parameter count: backend, device and precision all
differ (Qwen 7B on MLX ≈ Qwen 1.5B on CPU per item). Peak process memory was measured on the 10-item smoke tests only
(~4.9 GB Qwen 7B, ~8.9 GB Phi-4). Full six-model table: `docs/comparison.md`; record: `docs/mlx_experiment.md`.
The three formal runs are separate, with their own run IDs, commits (`bf2fd7f` for the CPU run; `e3b4f85` for both
MLX runs), revisions and artifacts; no merged run exists.

## AI collaboration

The first phase used the free OpenCode / DeepSeek V4.1 Flash Free developer agent. After it hit its quota limit, to keep development
from stalling, Claude (Claude Code, Sonnet 5.5) was used for debugging, refactoring and the follow-up experiments (Gemini attempt, MLX extension), from commit `7536750` on. An independent Codex reviewer (newly created free ChatGPT account)
ran twelve review passes (R1–R12; R12 scoped to the MLX branch), orchestrated through Herdr. Dispositions are in `docs/ai_log/reviews/`;
tool list and evidence index in `docs/ai_log/tools.md`.
Gemini API: Free tier, Default Gemini Project, no billing configured (AI Studio screenshots in `docs/ai_log/evidence/`).
The Gemini API key was read from an environment variable only and never printed or stored. A non-blocking
Node.js/llhttp error from a Stop hook appeared in the environment; it was not a project defect and was left
alone. `make log` regenerates the transcript index.
