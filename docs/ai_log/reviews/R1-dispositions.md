# R1 — Spec review dispositions

**Run:** R1 (pre-implementation gate) · **Reviewer:** Codex Free (independent, fresh context)
**Subject:** `SPEC.md` v1.0 → v1.1 · **Commit reviewed:** `3b2630e`
**Developer dispositions below are binding; SPEC v1.1 is the applied result.**

Summary: 10 findings — 2 BLOCKER, 7 MAJOR, 1 MINOR. **Accepted 8, partially accepted 1,
rejected 1** (D3). Net effect: 6 sections rewritten, 6 edge cases added, 4 acceptance
criteria rewritten, 5 new ACs.

| ID | Sev. | Finding (condensed) | Disposition | Rationale | Verification |
|---|---|---|---|---|---|
| R1-1 | BLOCKER | `run_id` from config alone ignores CLI overrides; immutable artifacts conflict with resume and budget retries | **accepted** | Correct: `--limit`/`--models` overrides would collide under one ID, and "immutable" makes `budget_exhausted` items unretryable. Redefined `run_id` over the *effective* config, made `predictions.jsonl` append-only per session, `metrics.json` finalisation-only, and added `sessions[]` | SPEC §4 inv. 3–5; AC-16, AC-27, AC-28; `tests/test_resume.py` |
| R1-2 | BLOCKER | 6 h schedule assumes unmeasured throughput; M7 contains required work, not buffer; one-model smoke does not validate the two-model comparison | **accepted** — reordered schedule | Correct and the highest-value catch. Moved a timed 10-item preflight on **both** models to M1 (before MVP), declared `sample_size_declared` there, and reserved M8 as pure buffer | SPEC §14, A-04; `runs/<pf>/timing.json` |
| R1-3 | MAJOR | Cut cache/resume/remote guardrails; disproportionate for two local models | **rejected (scope) / partially adopted (shape)** | Requester explicitly fixed resume, timeout, retry, budget and cache as priority-non-cuttable; the cache is also what makes the offline demo honest and protects the free-tier quota. Adopted the *shape* of the criticism instead: retry/backoff/budget are now **remote-adapters-only** (a local failure is deterministic and retrying it is meaningless), and the cache stays a single-file-per-key map with no eviction policy | SPEC §8 (retry/budget rows), §4 inv. 2, §9; `tests/test_retry.py`, `tests/test_cache.py` |
| R1-4 | MAJOR | "Primary" is ambiguous between Overall and Macro; Wilson interval invalid for stratified sampling; weighted accuracy not comparable to published scores | **accepted** | Correct on all three counts. Ranking metric is now explicitly Macro Overall Accuracy (numerically equal to Overall under equal-per-subject sampling, asserted to 1e-9), weighted accuracy demoted to a labelled stratified estimate, Wilson replaced by a stratified bootstrap over subjects (1,000 resamples) | SPEC §7, §5 limitation, AC-15; `tests/test_metrics.py` |
| R1-5 | MAJOR | Logprob scoring under-specified: leading space "where the tokenizer requires it", prompt boundary, single-token assumption | **accepted** | Real reproducibility bug in the making. Pinned: chat template applied explicitly, candidates `" A"`… asserted single-token at `prepare()` with a documented fallback chain down to `supports_logprob=False`, `letter_token_form` recorded, tie policy and `score_margin` specified | SPEC §6 rule 1–4, AC-05; `tests/test_logprob_scoring.py` (fixed logits) |
| R1-6 | MAJOR | Determinism and latency ACs cannot both hold; cached records cannot reconstruct miss-only latency | **accepted** | Correct. Reproducibility assertions narrowed to accuracy/count fields; `latency_ms_measured` (misses only) vs `latency_ms_total` split; `latency_ms=null` on cache hit instead of a fake `0` | SPEC §9 determinism ¶, AC-11, AC-13; `tests/test_cache.py` |
| R1-7 | MAJOR | Coverage vs empty-response contradiction; parse rate undefined for logprob and at zero denominator; incidental letter match | **accepted** | Correct. `empty_response` is now explicitly `error`, not `unparseable`; `Parse Rate` is `null` at zero denominator and marked `parse_rate_applicable=false` for logprob; extraction requires an unambiguous standalone letter (two distinct letters → `unparseable`) | SPEC §7 bullets, §11 E3/E4/E17/E18; `tests/test_parser.py` |
| R1-8 | MAJOR | Several ACs do not prove their claims (AC-04 single model, AC-05 probabilistic, AC-17 "every number", AC-22 unsupported zero-cost) | **accepted** | Correct. AC-04 now requires both local models on one manifest hash; AC-05 tests scoring against fixed logits rather than "a real model got it right"; AC-17 asserts an enumerated field list; AC-22 requires actual free-tier evidence | SPEC §17 AC-04, AC-05, AC-17, AC-22, AC-25–28 |
| R1-9 | MAJOR | Missing failure modes: partial JSONL write, missing/corrupt weights, MPS OOM, schema drift, context overflow | **accepted** | Correct, and cheap to cover. Added E13–E18 plus a quarantine mechanism, preflight exit code 4, an explicit OOM policy, a no-truncation context rule, and the note that CPU fp32 can increase rather than fix memory pressure | SPEC §8, §11 E13–E18, §17 AC-25/AC-26; `tests/test_runner_failures.py` |
| R1-10 | MINOR | Deliverable requirements conflict with the cut list (AC-03 forces 285 while cut #8 allows 171; pilot slide may be cut; cache key omits revisions; ignored `runs/` leaves no evidence) | **accepted** | Correct. AC-03 now validates `k × 57 == sample_size_declared`; the pilot figure is conditional on M3 completing; cache key includes `model_revision`; added `submission/artifacts/` so the final manifest/predictions/metrics ship despite `runs/` being git-ignored | SPEC §17 AC-03, §9 cache key, §13 D9, §15 |

## Rejected in full

**R1-3 (cache / resume / guardrails removal)** — kept, with the scope narrowed to remote
adapters. Reason: requester decision (recorded in the elicitation log) makes resumability and
caching non-negotiable for an 8-hour budget on a machine that must download 3 GB of weights;
removing them converts a single 429 or one Ctrl-C into a total restart. The reviewer's
underlying concern (effort on the critical path) is mitigated by limiting retry/backoff/budget
to the network path and keeping the cache implementation to ~40 lines with no eviction.

## Deferred (not rejected, not in scope)

- Stratified interval alternatives (e.g. bootstrapping the weighted estimand too) → `future_work.md`.
- Cross-check against `lm-evaluation-harness` remains cut #7.

## Effect on the plan

No milestone added; M1 gained the preflight timing step (−10 min from M2) and M8 exists as a
reserved buffer. Total planned work is unchanged in size, re-ordered in risk.
