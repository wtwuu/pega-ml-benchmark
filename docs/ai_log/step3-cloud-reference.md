# Step 3 — Cloud reference attempt (Gemini / Gemma): INCOMPLETE, not scored

Status: **no cloud accuracy is reported.** The pipeline's cross-backend path was verified, but the free tier could not complete 285 items in the allotted time.

## What was verified
| Check | Result | Evidence |
|---|---|---|
| Key present, never printed | yes (env var only) | – |
| Auth + OpenAI-compatible endpoint | works for `gemini-3.8-flash`, `gemini-3.6-flash`, `gemma-4-31b-it` | model list call (70 models), smoke run |
| Free-tier model choice | `gemini-3.8-flash` (pricing page: Free tier "Free of charge" in/out; `gemini-3.1-pro-preview` has no free tier) | Google pricing page, read 2026-12-13 |
| Thinking behaviour | Gemini 3 cannot disable thinking; per-model `max_tokens: 2048` override; thinking tokens recorded | adapter + `tests/test_gemini_settings.py` |
| Smoke (12 items, MMLU **dev** split, disjoint from test) | 12/12 ok, 12/12 correct, parse 100 %; median 55 s/item (max 176 s); 3 items needed 2 attempts; 1403 in / 18 out / 2426 thinking tokens | `runs/e1b10d28be2a`, commit `6340c48` |
| Cache/resume provenance | provenance includes model, `max_tokens`, `reasoning_effort`; fresh cache dir | `configs/gemini.yaml` |

## Formal attempt — `runs/2c4ca9e47037` (commit `e082d25`, clean) — INCOMPLETE
- Same 285 items (sample sha256 `8cc20462…ce2ce`, identical to the valid run), same dataset revision, prompt and decoding as `configs/main.yaml` (checked equal in code); only the backend block differs.
- Outcome: 10 ok, 275 error (171 `rate_limited`, 103 `budget_exhausted`, 1 `http_error`). Its `metrics.json` (overall 0.035) is an artefact of the errors, **not** a model score, and is not used anywhere.
- Cause (official 429 body, transcribed — the pipeline does not store error bodies; see `submission/artifacts/gemini_incomplete/quota_429_observed.txt`; treat as a reported observation, not independently re-verifiable): `generate_content_free_tier_requests`, **limit 20, model gemini-3.8-flash, requests per day**, retry in ~16 h. The smoke test and probes used part of that day's quota before the formal run started.
- Billing: not verifiable from the API at the time; later confirmed by the author's AI Studio screenshots (Free tier, Default Gemini Project, no billing configured; `evidence/`). The request budget was capped (700). The screenshots also give the Gemma 4 31B limits (30 RPM, 16K TPM, 14.4K RPD) that the preflight could not find.
- Evidence kept: `submission/artifacts/gemini_incomplete/`.

## Gemma 4 31B (`gemma-4-31b-it`) — preflight only, aborted by the time box
- Compatible endpoint, but replies inline `<thought>…</thought>` that consume `max_tokens` (a second `max_tokens`-sized parse step would be needed).
- 5 probe calls: 3 × HTTP 503 (one after 50 s), successful calls 23–31 s each. At ≥25 s/request, 285 items need ≥2 h versus the 25-minute budget, so no run was started. No RPM/RPD/TPM values are published for it on the pages read; none were measured.
- No other Gemini models were probed.

## Resume/quota design lessons (from run 2c4ca9e47037)
- Daily-quota 429s are not worth retrying with seconds-level backoff: the adapter burned the request budget and wrote 275 error rows. Errors of type `rate_limited`/`budget_exhausted` are retryable on resume, so the run could be resumed after the quota resets; this was not done (≈14 days at 20/day).
- Error message bodies are not stored in prediction rows (only the type). Not changed (out of scope).

## Interpretation rule
The 10 answered Gemini items and the 12 dev smoke items are integration evidence only. They are not a benchmark score and must not be ranked against the 285-item local-model results.

## R11 final check (Codex, time-boxed) — PASS-WITH-FINDINGS; all 4 fixed, not re-reviewed (time box)
Raw: `docs/ai_log/reviews/R11-final-check.md`. (1) report no longer states smoke correctness counts; (2) 429 text kept as a transcribed observation in `docs/ai_log/evidence/quota_429_observed.txt` and labelled as such; (3) slide "Limitations & next" now lists Gemini/Gemma as incomplete and unscored; (4) baseline parse-rate cells render `n/a`. Offline tests: 119 passed; report 3 pages; SHA256SUMS verify.
