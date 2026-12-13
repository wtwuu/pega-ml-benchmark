# SPEC — Automated Benchmark Pipeline for MMLU

**Project:** Pegatron ML Engineer Assignment 2 (Benchmark Pipeline Development)
**Status:** v1.1 — frozen after reviewer node R1 (Milestone M0)
**Owner:** Developer agent (OpenCode / DeepSeek V4.1 Flash Free)
**Independent reviewer:** Codex Free via Herdr (`reviewer` pane)
**Total budget:** 8 h cumulative wall-clock, including environment setup, requirement elicitation, development, testing and reporting.
**Remaining budget at SPEC freeze:** 6 h (assumes ~2 h elapsed on requirement elicitation + environment recon; see A-01).

**Changelog v1.0 → v1.1** (driven by `docs/ai_log/reviews/R1-spec-review.md`; dispositions in
`docs/ai_log/reviews/R1-dispositions.md`):
run identity vs resume (§4), preflight timing before MVP (§14), letter-token rule pinned
(§6), stratified bootstrap CI replacing Wilson (§7), parse-rate applicability and
`empty_response` semantics (§7), remote-only retry/budget + partial-write quarantine (§8–9),
E13–E18 added (§11), acceptance criteria made provable (§17).

---

## 1. Objective and non-goals

### 1.1 Objective

Deliver a reproducible, config-driven pipeline that automatically evaluates several model
backends on MMLU and emits (a) machine-readable artifacts and (b) a technical report/slide
deck whose numbers are generated from those artifacts.

The graded value (60 % of the score) is *demonstrated, documented and auditable AI-tool
automation*. The pipeline must therefore be small, legible, and every number traceable to a
command that produced it.

### 1.2 Non-goals (explicitly out of scope)

| Non-goal | Reason |
|---|---|
| Beating published MMLU state of the art | Not a research task; sample size makes it meaningless |
| Training / fine-tuning | Assignment asks for evaluation only |
| Multi-dataset support | MMLU only; abstraction kept at adapter level |
| Web UI / dashboard | CLI + static report is sufficient and cheaper to verify |
| Distributed / GPU evaluation | No CUDA available (M3, 16 GB) |
| Chain-of-Thought prompting | Rejected: 10–30× token cost, small models degrade, complicates extraction |
| Claiming speed-up ratios vs. a human baseline | No controlled comparison exists (§12.4) |

---

## 2. Assignment requirement traceability

| # | Requirement (verbatim intent) | Deliverable | Acceptance |
|---|---|---|---|
| R1 | Testing objective of the pipeline | `report.pdf` §1, `README.md` | AC-23 |
| R2 | README explaining how to use code/pipeline | `README.md` | AC-01, AC-19 |
| R3 | Environment setup (e.g. `requirements.txt`) | `requirements.txt`, `Makefile`, `docs/env.md` | AC-01 |
| R4 | AI tools used to review/refactor code, with summaries and logs | `docs/ai_log/` | AC-20, AC-22 |
| R5 | Unit tests for the codebase | `tests/` | AC-18 |
| R6 | 2–3 page technical report in PDF | `report.pdf` | AC-17, AC-23 |
| R7 | Dataset never used before | MMLU (`cais/mmlu`), confirmed unused by requester | — |
| R8 | Only **free** AI tools | `docs/ai_log/tools.md` + evidence | AC-22 |
| R9 | Presentation PDF (AI tools, results, screenshots/code) | `slides.pdf` | AC-17 |
| R10 | Live demo is a plus | `make demo` (offline, ≤120 s) | AC-19 |

---

## 3. Environment facts and constraints

| Fact | Value | Consequence |
|---|---|---|
| Hardware | Apple M3, 16 GB unified RAM, no CUDA | CPU/MPS only; ≤2 B params; sequential model loading |
| System Python | 3.15.3 (too new for PyTorch wheels) | **Must** use `/opt/homebrew/Cellar/python@3.11/3.11.18/bin/python3.11` |
| PDF toolchain | No pandoc/LaTeX/typst/LibreOffice; Chrome 159 present | Report & slides = HTML + print CSS + Chrome headless |
| CJK fonts | PingFang, Hiragino present | Chinese content possible; report is English |
| Network | huggingface.co, pypi.org reachable | First run downloads data + weights; demo must not need network |
| HF cache | 5.6 GB, no relevant models | Cold download of Qwen2.5-1.5B + SmolLM2-360M required |
| Herdr | 0.9.5, `agent prompt/read` verified | Multi-agent orchestration + automated log export feasible |
| Cost | 0 (free tiers / open weights) | No paid API |

---

## 4. Architecture

```
configs/{smoke,main,demo}.yaml
        │
        ▼
  cli.py ──► runner.py ──► sampler.py (MMLU → stratified sample + manifest)
        │        │
        │        ├──► cache.py      (content-addressed cache + resume)
        │        ├──► adapters/*    (random | majority | local_hf | openai_compat)
        │        └──► runs/<run_id>/{manifest.json, predictions.jsonl, metrics.json}
        │
        ├──► eval.py   (recompute metrics from predictions.jsonl)
        └──► report/render.py  (metrics.json → report.html → report.pdf / slides.pdf)

scripts/export_ai_log.sh ──► docs/ai_log/ (raw transcripts, index, reviews)
```

**Invariants**

1. `predictions.jsonl` is the single source of truth. Metrics are a pure function of it.
2. No network call is made on a cache hit; `--offline` forbids network entirely.
3. A logical run is identified by `run_id = sha256(canonical(effective_config))[:12]`, where
   `effective_config` = config file + **CLI overrides** + resolved model revisions + dataset
   revision + prompt id. `run_id` is stable across sessions, so one run may be executed in
   several sittings; `manifest.json.sessions[]` records every execution (start/end, git
   commit, exit code, item counts).
4. `predictions.jsonl` is append-only within a session. `metrics.json` is written **only at
   finalisation** and is always a pure function of the complete `predictions.jsonl`.
5. Resume: existing `(model_key, question_id)` keys are skipped. `--retry-errors` also
   re-attempts non-`ok` records; records with `error_type="budget_exhausted"` are **always**
   re-attempted because no work was ever done for them.
6. A run ending with exit 2/3/4 is `status="incomplete"` and `make report` refuses it (AC-28).
7. Model adapters never raise for parse-level problems; they return a status.

---

## 5. Data and sampling

| Item | Decision |
|---|---|
| Dataset | `cais/mmlu`, config `all`, split `test` (eval), `dev` (few-shot only) |
| Gold answer | `answer` field, integer 0–3 → letter `A`–`D` |
| Excluded splits | `dev` and `auxiliary_train` are **never** used for evaluation (leakage) |
| `smoke` preset | 57 items — 1 per subject, stratified, `seed=20261213` |
| `main` preset | stratified equal-per-subject, 57 subjects, `seed=20261213`; `k` per subject **declared at M1 preflight** → `sample_size_declared` = 285 (k=5) or 171 (k=3) |
| `demo` preset | 5–10 fixed items (pinned IDs in `configs/demo.yaml`) |
| `full` (optional) | `validation` split, 1,531 items — representativeness check, one model only |
| Sampling method | `random.Random(seed)` over per-subject sorted index lists → deterministic |
| Manifest | `sample_manifest.json`: `question_id` list + `sha256` of the list |
| Weighting | Primary = **macro** Overall Accuracy (equal subject weight); secondary = weighted stratified estimate |

**Known limitation (must appear in report):** n=285 → 95 % CI ≈ ±5.8 pp at p=0.5; per-subject
n=5 → subject-level granularity is 20 pp, so subject results are trend-only. Reported CI is a
stratified bootstrap over subjects (§7), which is typically slightly wider than the binomial
figure. Escalation to n=570 is future work, not scope.

---

## 6. Models and adapter contract

| `model_key` | Backend | `scoring_mode` | Role | Optional? |
|---|---|---|---|---|
| `random_baseline` | uniform over A–D, seeded | synthetic | sanity floor, must-do | No |
| `qwen2.5-1.5b-instruct` | HF, `Qwen/Qwen2.5-1.5B-Instruct` | `logprob` | primary local | No |
| `smollm2-360m-instruct` | HF, `HuggingFaceTB/SmolLM2-360M-Instruct` | `logprob` | capability contrast | No |
| `gemini-2.0-flash` | Google AI Studio (OpenAI-compatible) | `generate` | external reference, **not ranked with local models** | Yes (cut #1) |
| `majority_baseline` | modal gold letter of the sample | synthetic | weak floor | Yes (cut #5) |

**Adapter protocol** (`adapters/base.py`)

```python
class ModelAdapter(Protocol):
    key: str
    scoring_mode: Literal["logprob", "generate"]
    supports_logprob: bool
    metadata: dict            # model id, revision, dtype, device, params

    def prepare(self) -> None: ...            # lazy load; idempotent
    def score_choices(self, prompt: str, choices: list[str]) -> list[float] | None: ...
    def generate(self, prompt: str, max_tokens: int) -> GenResult: ...
    def close(self) -> None: ...              # free RAM between models
```

- `score_choices` returns `None` when unsupported → caller falls back to `generate` and
  records the mode actually used per item.
- All adapters must pass the shared contract suite (`tests/test_adapter_contract.py`).
- Device policy: `mps` if available else `cpu`; `float16` on `mps`, `float32` on `cpu`;
  NaNs/Infs → automatic reload on `cpu/float32`, `fallback_reason` recorded.

**Prompt (zero-shot, id `zs_v1`)**

```
The following is a multiple-choice question. Answer with the single letter
of the correct option and nothing else.

Question: {question}

(A) {c0}
(B) {c1}
(C) {c2}
(D) {c3}

Answer:
```

**Logprob scoring rule (normative — R1-5)**

1. Prompt rendered with `apply_chat_template(..., add_generation_prompt=True)` for instruct
   models; the template is recorded as `chat_template_id`.
2. Candidates are `" A"`, `" B"`, `" C"`, `" D"` (leading space). At `prepare()` the adapter
   asserts each encodes to **exactly one token id**; otherwise it falls back to `"A"/"B"/"C"/"D"`
   (also asserted single-token); otherwise `supports_logprob=False`. The form used is stored
   as `letter_token_form`.
3. Score = softmax over those four ids only, read at the final prompt position.
   `score_margin = top1 − top2` is stored per item.
4. Ties: lowest letter wins (`A < B < C < D`); ties increment `metrics.tie_count` and must be
   0 in the pilot, else reported as a finding.

**5-shot variant** (`fs5_v1`, exemplars from `dev`) exists behind `--shots 5`; optional
single-model ablation only (cut #2).

---

## 7. Metrics (definitions are normative)

Per model over `n_total = |sample|`:

| Symbol | Definition | Meaning |
|---|---|---|
| `n_ok` | `status="ok"` (letter extracted) | usable predictions |
| `n_unparseable` | `status="unparseable"` — content returned, no unambiguous letter | extraction failure |
| `n_error` | `status="error"` — no usable content after retries | inference failure |
| **Coverage** | `(n_ok + n_unparseable) / n_total` | did the backend produce content at all |
| **Parse Rate** | `n_ok / (n_ok + n_unparseable)` | did our extractor work (`null` if denominator 0) |
| **Overall Accuracy** | `n_correct / n_total` — **primary metric**, failures count as incorrect | conservative quality |
| `Conditional Accuracy` | `n_correct / n_ok` (`null` if `n_ok=0`) | quality when the model actually answered |
| **Macro Overall Accuracy** | mean of per-subject Overall Accuracy | **ranking metric** |
| `Weighted Accuracy` | Σ (test-split subject share × per-subject Overall Accuracy) | secondary stratified estimate, **not** comparable to published MMLU numbers |
| `Latency` | per-item `latency_ms`; mean/median/p95, cache-miss only | cost dimension |
| `Attempts` | mean attempts per item | retry pressure |

- `n_ok + n_unparseable + n_error = n_total` is an **asserted invariant** (AC-14).
- Because sampling is equal-per-subject, `Overall Accuracy == Macro Overall Accuracy`
  (asserted to 1e-9, AC-15); ranking uses the macro figure so the stated primary metric and
  the ranking metric cannot diverge.
- `Parse Rate` is `null` when `n_ok + n_unparseable = 0`, and is marked
  `parse_rate_applicable=false` for `logprob` adapters — no extraction step exists. This is a
  property of the mode, **not** a claim of superiority.
- An `empty_response` (content absent) is `status="error"`, `error_type="empty_response"`;
  it is **not** `unparseable`.
- 95 % CI = **stratified bootstrap over subjects** (1,000 resamples of subjects with
  replacement, equal-subject weighting). No binomial/Wilson interval is reported.

---

## 8. Execution guardrails

| Guard | Default | Behaviour |
|---|---|---|
| `--timeout-per-request` | 60 s | abort request, count an attempt, `error_type="timeout"` |
| `--max-retries` | 3 | **remote adapters only**; backoff 1/2/4 s + jitter, honour `Retry-After`. Local HF has no retry loop (local failure is deterministic) |
| `--request-budget` | 500 | **remote adapters only**; on exhaustion stop cleanly, mark remaining `budget_exhausted`, run stays resumable |
| Resume | always on | append-per-item; existing keys skipped; `--retry-errors` retries non-`ok`; `budget_exhausted` always retried |
| Partial write | — | truncated/malformed trailing line dropped, counted in `manifest.warnings[]`, bytes quarantined to `predictions.jsonl.bad` |
| Memory | sequential | batch 1, `torch.no_grad()`, `del` + `gc.collect()` + `torch.mps.empty_cache()` between models |
| OOM policy | — | unload → reload `cpu/float32`, `fallback_reason="mps_oom_cpu"`, retry item once; persistent OOM → model `aborted`, continue with next model |
| Context overflow | `--max-prompt-tokens 4096` | `status="error"`, `error_type="context_overflow"`; **never** silently truncate |
| Missing API key | — | adapter `skipped` in manifest; run continues; never crashes |
| Empty dataset | — | `n_total=0`, metrics `null`, **exit 2**, `reason="EMPTY_DATASET"` |
| All items failed | — | `Coverage=0`, `Overall=0.0`, `Conditional=null`, **exit 3**, `reason="NO_USABLE_PREDICTIONS"` |

Exit codes: `0` success, `2` empty dataset, `3` no usable predictions, `4` preflight/config error.

**`error_type` enum:** `timeout | rate_limited | http_error | empty_response | adapter_error | budget_exhausted | context_overflow`.

---

## 9. Artifacts and reproducibility

```
runs/<run_id>/
  config.yaml             # exact effective config
  manifest.json           # run_id, effective_config_sha256, sessions[] (start/end, git commit,
                          # dirty, exit code, counts), pkg versions, platform, device/dtype,
                          # model ids + HF revisions, prompt_id, chat_template_id,
                          # letter_token_form, sample_manifest_sha256, sample_size_declared,
                          # n_total, seeds, warnings[], status (complete|incomplete)
  sample_manifest.json    # question_id list + sha256
  predictions.jsonl       # one object per (model_key, question_id)
  metrics.json            # §7 metrics + per-subject breakdown + latency stats
  report_data.json        # denormalised payload consumed by the renderer
```

`predictions.jsonl` record:

```json
{"run_id":"...","model_key":"qwen2.5-1.5b-instruct","question_id":"test/astronomy/12",
 "subject":"astronomy","gold":"B","pred":"C","status":"ok","scoring_mode":"logprob",
 "raw_output":null,"latency_ms":812,"tokens_in":0,"tokens_out":0,"attempts":1,
 "cache_hit":false,"score_margin":1.42,"fallback_reason":null,"error_type":null,
 "ts":"2026-12-13T08:00:00Z"}
```

**Cache:** `cache/<mode>/<sha256(model_key|model_revision|scoring_mode|prompt_id|chat_template_id|prompt|decoding|max_tokens)>`
stores the raw response (and logprobs for `score_choices`). Cache is git-ignored. A hit sets
`cache_hit=true` and `latency_ms=null`; `metrics.json` reports `latency_ms_measured`
(cache misses only) and `latency_ms_total` separately, so cached re-runs cannot fake speed.
Latency and attempt counts are **excluded** from reproducibility assertions.

**Determinism:** `temperature=0`, `top_p=1`, fixed seed, fixed item order. Identical effective
config → byte-identical `sample_manifest.json` and identical accuracy/count fields in
`metrics.json` (AC-11, AC-13). Remote nondeterminism is absorbed by the cache and cannot
change published numbers.

---

## 10. CLI

```
pega-bench sample  --config configs/main.yaml [--out sample_manifest.json]
pega-bench run     --config configs/main.yaml [--models k1,k2] [--limit N] [--offline]
                   [--resume] [--retry-errors] [--force] [--request-budget N]
                   [--device auto|cpu|mps] [--max-prompt-tokens N]
pega-bench eval    --run runs/<run_id>
pega-bench report  --run runs/<run_id> --out report.html
pega-bench log     --export
```

Make targets (thin wrappers, no logic):

```
make setup | download | run-smoke | run-main | test | test-int
make report RUN=runs/<id> | pdf RUN=runs/<id> | demo | log | clean
```

`make pdf` **requires** `RUN=...`; the renderer asserts enumerated result fields match that
run's `metrics.json` and aborts on mismatch (AC-17).

---

## 11. Testing

| Layer | Scope | Marker | Runtime |
|---|---|---|---|
| Unit | parser, metrics, sampler, cache key, config validation, renderer assertions | default | < 20 s |
| Contract | shared suite for every adapter + `FakeAdapter` + fake transport | default | < 10 s |
| Integration | 5–10 real MMLU items, one local model, real inference | `-m integration` (skipped by default) | 1–5 min |
| Golden | `tests/fixtures/` hand-computed metrics, parse table, fixed logits | default | instant |

**Mandatory edge cases**

| ID | Case | Expected |
|---|---|---|
| E1 | All items fail | `n_error=n_total`, `Coverage=0`, `Overall=0.0`, `Conditional=null`, exit 3 |
| E2 | Empty dataset | metrics `null`, exit 2, no exception; report renders "no data" |
| E3 | Unparseable: `"答案是 (B)"`, `"B."`, `"(C) because …"`, `"A and B"`, `""`, refusal, Chinese label | correct extraction only when unambiguous; else `status="unparseable"` (never silently wrong) |
| E4 | Exactly one standalone letter inside long text | extracted; `raw_output` preserved; **two distinct letters → unparseable** |
| E5 | HTTP 429 twice then 200 | `attempts=3`, `status="ok"`, exactly one record |
| E6 | HTTP 429 × (max_retries+1) | `status="error"`, `error_type="rate_limited"`, one record |
| E7 | Timeout | `error_type="timeout"`, one record |
| E8 | Interrupt mid-run + `--resume` | no duplicate keys; accuracy/count field identical |
| E9 | Budget exhausted | clean stop, `budget_exhausted` recorded, resume completes later |
| E10 | Cache hit re-run | `cache_hit=true`, identical accuracy/count, measured latency unchanged |
| E11 | Config mutation (temperature) | cache miss |
| E12 | Duplicate `(model_key, question_id)` | dedupe keeps last, counts stable |
| E13 | Truncated trailing line (kill -9 mid-write) | line quarantined to `.bad`, warning recorded, resume completes, no crash |
| E14 | Missing/corrupt weights; dataset schema drift | preflight fails fast, exit 4, actionable message, no dir marked complete |
| E15 | MPS OOM | unload → `cpu/float32` retry once, `fallback_reason="mps_oom_cpu"`; persistent OOM aborts that model only |
| E16 | Prompt exceeds context | `error_type="context_overflow"`, no truncation |
| E17 | Empty response body from remote | `error_type="empty_response"`, not `unparseable` |
| E18 | `n_ok=0` and `n_ok+n_unparseable=0` | `Conditional Accuracy=null`, `Parse Rate=null`, no ZeroDivisionError |

**CI (optional, cut #3):** GitHub Actions running `make test` only; never integration.

---

## 12. AI collaboration and evidence

### 12.1 Roles (disclosed in report)

| Role | Tool (free) | Responsibility |
|---|---|---|
| Orchestration / evidence | Herdr 0.9.5 | agent panes, prompt routing, transcript export |
| Developer | OpenCode + DeepSeek V4.1 Flash Free | architecture, code, tests, report |
| Independent reviewer | Codex Free | adversarial review at 4 gated nodes |
| Model under test | Gemini 2.0 Flash (AI Studio free tier) | external reference, not a dev tool |
| Human | requester | decisions, scope, cuts, final judgement |

### 12.2 Reviewer nodes (each ≤ 10 min, ≤ 2 iterations, hard stop)

| Node | When | Focus | Artifact |
|---|---|---|---|
| R1 | SPEC frozen, pre-implementation | contradictions, untestable criteria, over-engineering | `R1-spec-review.md`, `R1-dispositions.md` ✅ done |
| R2 | metrics + parser + adapters landed | metric correctness, parse handling, contract gaps | `R2-*.md` |
| R3 | cache + guardrails + resume landed | failure modes, duplicate counting, resumability | `R3-*.md` |
| R4 | report/slide draft | claim↔evidence traceability, overclaiming | `R4-*.md` |

Every item records **disposition** (`accepted` / `rejected` / `deferred`), **rationale**, and
**verification** (test id, commit, or command). Rejected items are retained — they document
judgement.

### 12.3 Evidence automation

`scripts/export_ai_log.sh` (≤ 40 lines): for each agent, run
`herdr agent read <name> --source recent-unwrapped --lines 20000 --format text`, prepend
timestamp / commit / branch / agent / model, write `docs/ai_log/raw/<UTC>-<agent>.md`, then
regenerate `docs/ai_log/index.md` (milestone → snapshot table). Raw dumps at **milestones
only**; full bundle attached to the submission archive.

### 12.4 Efficiency claims (policy)

Reported: wall-clock per milestone, count of automated hand-offs, count of human
interventions, count of verified fixes produced by review. **Not** reported: any speed-up
multiplier vs. an unaided human — no controlled baseline exists. Stated in report limitations.

### 12.5 Secrets policy

`GEMINI_API_KEY` from env only. `.env`, `cache/`, `runs/`, `private/` git-ignored. AC-21 greps
the tracked tree for key-like patterns and must return nothing.

---

## 13. Deliverables

| # | Artifact | Notes |
|---|---|---|
| D1 | `report.pdf` | English, 2–3 pages A4 |
| D2 | `slides.pdf` | English, 16:9, 8–10 slides |
| D3 | `README.md` | objective, quickstart, config, artifacts, reproduce, Python 3.11 pitfall |
| D4 | `requirements.txt` | pinned |
| D5 | `tests/` | unit + contract + integration + golden |
| D6 | `docs/ai_log/` | ADRs, raw transcripts, review dispositions, tool inventory |
| D7 | `future_work.md` | deferrals incl. n=570, full validation, lm-eval, CoT |
| D8 | `make demo` | offline end-to-end run |
| D9 | `submission/artifacts/` | final `manifest.json`, `predictions.jsonl`, `metrics.json` bundled (runs/ is git-ignored) |

Report sections: objective; system design + architecture; dataset & sampling; models &
scoring modes; results (Table A / Table B); error analysis (coverage, parse rate, error
types); testing & AI workflow; limitations & future work.

**Figures (priority order):** 1) Overall Accuracy per model with bootstrap CI; 2) Coverage vs
Parse Rate; 3) Accuracy–latency trade-off scatter; 4) optional: error-type stacked bars,
subject heatmap, planned-vs-actual time.

---

## 14. Time budget and milestones (cumulative clock, T+0 = session start)

Assumption A-01: elicitation + recon consumed ≈ 2 h; plan covers T+2:00 → T+8:00.

| Milestone | Window | Scope | Resumable state saved |
|---|---|---|---|
| M0 | T+2:00–2:15 | SPEC freeze, skeleton, venv (py3.11), deps, model download in background, `make log` | commit `spec-v1.1` + raw log snapshot |
| M1 | T+2:15–2:50 | **Preflight + timing** (moved earlier per R1-2): dataset + both models available; timed 10-item run on **each** local model → extrapolate; **declare `sample_size_declared`** | `runs/<pf>/timing.json`, ADR |
| M2 | T+2:50–3:35 | **MVP end-to-end**: sampler → `random_baseline` + Qwen(logprob) + SmolLM2(logprob) → runner → `metrics.json` → one injected table | `runs/<smoke>/`, pytest skeleton |
| M3 | T+3:35–4:10 | **Pilot**: Qwen generation vs logprob on 57 items (accuracy, s/item, unparseable) → gate decision on `scoring_mode` for the ranking table | Table P, ADR-05 |
| M4 | T+4:10–4:55 | Hardening: cache, resume + `--retry-errors`, timeout/retry/budget (remote only), error-vs-wrong, quarantine; reviewer **R2, R3** (≤10 min each) | green tests, commit |
| **FREEZE** | **T+5:00** | No new features; bug fixes + tests + report only | git tag `freeze` |
| M5 | T+4:55–5:35 | Test completion: E1–E18, contract suite, integration 5–10 items | `make test` green |
| M6 | T+5:35–6:50 | `main` run (both models, background) **while** writing report narrative; smoke cross-check | `runs/<main>/` |
| M7 | T+6:50–7:30 | `report_data.json` → `report.pdf` + `slides.pdf`; README; reviewer **R4** | PDFs |
| M8 | T+7:30–8:00 | **Reserved buffer**: demo rehearsal, screenshots, `make log`, submission bundle, overrun absorption | final commit + tag |

Any milestone > 20 min late → cut from §15 immediately instead of extending the plan.

---

## 15. Feature reduction order (cut first → last)

| # | Cut | Trigger | Impact if cut |
|---|---|---|---|
| 1 | Gemini integration | M3 late or key/limit problems | External reference row disappears |
| 2 | 5-shot ablation | M4 late | One less analysis table |
| 3 | GitHub Actions CI | M5 late | No CI badge; local tests still prove quality |
| 4 | `full` validation representativeness run | M6 late | Sampling-limitation argument stays theoretical |
| 5 | Majority baseline | M4 late | Only `random_baseline` floor remains |
| 6 | Extra figures (error types, heatmap, time chart) | M7 late | Only the three priority figures ship |
| 7 | `lm-evaluation-harness` cross-check | M6 late | No third-party corroboration |
| 8 | Scale `main` to 171 (k=3) | M1 timing > 2 s/item | Wider CI, documented (declared, not improvised) |
| 9 | Reviewer nodes 4 → 2 | Any milestone > 20 min late | Keep R1 + R4; document the reduction |

**Never cut:** resume, cache, error-vs-wrong separation, coverage metric, sample-manifest
reproducibility, dual-agent evidence chain, `report.pdf`, secret hygiene.
*(R1-3 proposed cutting cache/resume/guardrails; rejected — see `R1-dispositions.md` D3.)*

---

## 16. Risks

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| K1 | torch/transformers install issues on arm64 | Low | High | py3.11 pinned, install at M0, fail fast |
| K2 | Model download slow/flaky | Medium | Medium | Background download at M0; cache weights; `--offline` later |
| K3 | MPS fp16 NaNs | Medium | Medium | auto-fallback CPU/fp32, `fallback_reason`; validated at M1 |
| K4 | Gemini free-tier 429s | Medium | Low | cache + backoff + budget; adapter optional |
| K5 | Time overrun | High | High | §15 with explicit triggers; M8 buffer reserved |
| K6 | Reviewer loop eats budget | Medium | Medium | 10 min / 2 iterations hard cap |
| K7 | Report numbers drift from artifacts | Low | High | injected from `metrics.json` + AC-17 assertion |
| K8 | Scope creep | Medium | High | §1.2 non-goals + T+5:00 freeze |
| K9 | 16 GB RAM exhausted with Qwen loaded + Chrome render | Low | Medium | sequential model unload before rendering |

---

## 17. Acceptance criteria (testable)

| ID | Criterion | Verification |
|---|---|---|
| AC-01 | `make setup` on a clean clone creates a 3.11 venv and installs pinned deps | fresh clone; `python -V` = 3.11.x |
| AC-02 | Sampling deterministic: same config twice → identical `sample_manifest_sha256` | `make run-smoke` twice |
| AC-03 | Declared preset fully stratified: `k × 57 == sample_size_declared` (285→k=5, 171→k=3); no `dev`/`auxiliary_train` item sampled | `tests/test_sampler.py` |
| AC-04 | MVP end-to-end: one command yields `metrics.json` with **both** local models + `random_baseline` on the **same** `sample_manifest_sha256` | `make run-smoke`; assert 3 model keys |
| AC-05 | Logprob scoring correct against a fixed-logit fixture (expected argmax, `score_margin`, single-token assertion); `letter_token_form` recorded; **no** assertion that a real model is right | `tests/test_logprob_scoring.py` |
| AC-06 | E1–E4, E7, E12 parse/status cases pass with the pinned expected-output table | `make test` |
| AC-07 | All-fail run → `Coverage=0`, `Overall=0.0`, `Conditional=null`, exit 3 | `tests/test_runner_failures.py` |
| AC-08 | Empty dataset → `n_total=0`, metrics `null`, exit 2, no traceback | `tests/test_runner_failures.py` |
| AC-09 | 429×2 then success → `attempts=3`, exactly one record | `tests/test_retry.py` (fake transport) |
| AC-10 | Retry exhaustion → `status="error"`, `error_type="rate_limited"`, one record | `tests/test_retry.py` |
| AC-11 | Interrupt + `--resume` → no duplicate keys; accuracy/count fields identical (latency exempt) | `tests/test_resume.py` |
| AC-12 | Remote request budget enforced; run stops cleanly and resumes | `tests/test_budget.py` |
| AC-13 | Cached re-run → all `cache_hit=true`, identical accuracy/count, `latency_ms_measured` unchanged | `tests/test_cache.py` |
| AC-14 | `n_ok + n_unparseable + n_error = n_total` for every model | `tests/test_metrics.py` |
| AC-15 | Golden fixture 8 items / 5 correct → `Overall Accuracy == 0.625`; micro == macro to 1e-9 | `tests/test_metrics.py` |
| AC-16 | `manifest.json` contains git commit, effective config hash, pkg versions, model revisions, device, seed, `sample_size_declared` | `tests/test_manifest.py` |
| AC-17 | `make pdf RUN=<id>` emits both PDFs and **asserts** enumerated result fields (per-model accuracy, coverage, n, CI) against that run's `metrics.json`, aborting on mismatch | `tests/test_renderer.py` + spot check |
| AC-18 | `make test` green, offline, < 60 s; `make test-int` runs 5–10 real items | timing log |
| AC-19 | `make demo` completes offline ≤ 120 s on the fixed 5–10 items | run with `--offline` |
| AC-20 | `make log` exports raw transcripts + `index.md`; 4 review files exist with disposition/rationale/verification | inspect `docs/ai_log/` |
| AC-21 | No secret patterns in tracked files | `git grep -nE 'AIza[0-9A-Za-z_-]{30,}'` → empty |
| AC-22 | `docs/ai_log/tools.md` lists every tool, its free tier, and evidence of zero cost (AI Studio free-tier screenshot / no-billing statement / open-weight ids) | review |
| AC-23 | `report.pdf` is 2–3 pages and contains all required sections | page count + checklist |
| AC-24 | CI (if built) runs only `make test` and is green | Actions tab |
| AC-25 | Preflight exits 4 with an actionable message on missing weights, dataset schema drift, or invalid config | `tests/test_preflight.py` |
| AC-26 | E13–E18 pass | `make test` |
| AC-27 | `manifest.json.sessions[]` records every execution of one `run_id` (interrupt → resume) | `tests/test_resume.py` |
| AC-28 | Exit 2/3/4 runs are `status="incomplete"` and `make report` refuses them | `tests/test_report_guard.py` |

---

## 18. Design assumptions (each with a falsifier)

| ID | Assumption | If false |
|---|---|---|
| A-01 | ≈2 h consumed before SPEC freeze | Recompute §14 from actual elapsed time; scope unchanged |
| A-02 | MMLU `test` fits in RAM (14 k text rows) | Stream via `datasets` iterator; sampler is index-based |
| A-03 | Qwen2.5-1.5B fp16 fits in 16 GB with headroom while SmolLM2 is unloaded | Strictly one model at a time; if OOM → fp32 CPU or 360M-only contrast |
| A-04 | One forward pass over ~200 tokens costs 0.3–1.5 s/item per model | Measured at M1: > 2 s → declare 171 items (cut #8); > 6 s → Qwen-only ranking, SmolLM2 on `smoke` only |
| A-05 | Single-token letter logprob faithfully scores MCQ choice for both tokenizers | If candidates are not single-token or pilot shows degenerate behaviour (e.g. all `A`), report as finding and switch the ranking table to generation mode (ADR-05) |
| A-06 | Gemini free tier absorbs ≤ 285 requests with backoff | Cut #1: drop Gemini, keep three-model table |
| A-07 | Chrome headless renders the print CSS | Fall back to `brew install typst` + 2-page template |
| A-08 | Reviewer (Codex) reads repo files and returns actionable findings within 10 min | Requester acts as reviewer for that node, documented as such |
| A-09 | Report and slides can be generated from `metrics.json` without manual number entry | Manual tables only for narrative context, clearly marked |

---

## 19. Future work (deferred)

1. Scale `main` to 570 items (k=10) → CI ≈ ±4.1 pp.
2. Full `validation` split (1,531) for one model as representativeness check.
3. `lm-evaluation-harness` cross-validation on the same subset.
4. Chain-of-Thought / self-consistency prompting comparison.
5. Additional datasets (MMMU, MVTec-AD) behind the same runner.
6. Web dashboard, scheduled regression runs.
7. Cost accounting for paid tiers (out of scope while free-only).

---

## 20. Open questions (non-blocking)

1. Public repo for the submission (enables CI badge + "source code on GitHub")?
2. Oral Q&A in Chinese confirmed; slide speaker notes in English.
3. Delivery channel (zip vs. repo link) → how the raw AI-log bundle is attached.
