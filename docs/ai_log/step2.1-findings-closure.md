# Step 2.1 — R6 findings closure

Developer: Claude Code (Sonnet 5.5). Reviewer: Codex (R7). No Gemini call, no new model, no prompt change, PDFs not rebuilt.

## Version relationship (read this first)
- Valid reported run `runs/433a29021ba7` was produced at commit **`bf2fd7f`** (clean). It is untouched, as are `34db4668ffe5` and `runs/_invalid/…`.
- Final Step 2.1 code commit: **`6e88a7f`** (`f5a271a` was an intermediate code commit; `6e88a7f` changed `runner.py` and tests again for R9). `git diff bf2fd7f 6e88a7f -- pega_bench` touches `runner.py` (resume validation, dev-split check, a `provenance` field stamped on each *new* prediction record), `adapters/__init__.py` (all-zero dev counts rejected) and `config.py` (`runtime.force` no longer part of run identity — only affects runs launched with `--force`). Inference, prompts, decoding, scoring and cache keys are unchanged.
- Evidence that the normal path is unaffected, instead of re-running the local models:
  1. Fresh run `runs/dfdd77046cb6` (final: clean `6e88a7f`, re-created after R9 so it matches the final code; the `93a20e0` one is archived under `runs/_verification_*`; fresh cache dir, `--models random_baseline,majority_baseline`, 0 cache hits): all 570 predictions equal `433a29021ba7`'s. Earlier verification runs are kept under `runs/_verification_*` (the `…_at_0ef99d2` one predates the R7 fix; the `…_dirty_at_4b604c0` one is dirty only because the untracked R7 review file existed).
  2. `pytest -m integration` (real local model) passes at HEAD.
  3. 119 offline tests pass (`-m "not integration"`) plus the integration test.
  Local-model rows in the report therefore still come from `bf2fd7f`; they were **not** re-executed at the new code. The baseline rerun cannot by itself prove local-model behaviour; the evidence for that is the diff (no change to prompts, decoding, scoring, cache key) plus the integration test. `dfdd77046cb6` is a verification run, not a reported result.
- Predictions in `433a29021ba7` have **no** `provenance` field (written before it existed). The new resume check would refuse to resume it; it is complete, so nothing needs resuming. Use `--force` to discard.

## Dispositions
| R6 | Disposition | Evidence |
|---|---|---|
| #2 Resume provenance | **Fixed.** Each record carries `provenance` (model identity from config: majority letter+split, random seed, local model `model_id@pinned revision`, API model+URL; scoring mode is *not* part of it — each record has its own `scoring_mode` field). `run()` compares all existing records per configured model before inference; the check is **read-only and runs first in `preflight()` (before the sample manifest back-fill) and again in `run()`**; failure raises `ConfigError` (CLI exit 4, `RESUME_PROVENANCE_MISMATCH`) with the run directory byte-identical. Missing provenance on any record → refused. Local models without a pinned `revision` that already have predictions → refused (upstream snapshot cannot be tied to the old rows); `--force` discards | `tests/test_resume_provenance.py` (legacy/no-provenance rows with stale `B`, changed dev letter, matching resume OK, force) — 2 of these fail on the pre-fix code |
| #3 Legacy cache key | **Fixed (test).** The test seeds the cache with a genuine pre-fix key (`model_revision=None`, text `B`), runs the dev-letter `D` baseline and asserts D, 0 cache hits | fails against `7536750`'s runner, passes now |
| #5 Empty dev split | **Fixed.** Preflight raises `DatasetError` (exit 4) for empty or invalid-answer dev data; adapter rejects all-zero counts | 2 tests, both fail on pre-fix code |
| R6 #1/#4 | Already closed in `47bc35f` | |

Known limits: identity does not include prompt/dataset hashes beyond the run_id (config hash) and the dataset fingerprint check in the sample manifest; new runs of unpinned local models still work but cannot be resumed (smoke/demo configs now pin the local snapshots for that reason). Provenance identity is derived from config, so it cannot detect a *replayed* wrong answer; that is the job of the cache key (fixed in `bf2fd7f`), whose regression test is #3.

## Random-baseline investigation (216 / 285 predictions differ between v1 and v2)
Question order, `question_id`s and sample are identical in both runs (same sample sha256, same seed `20261213` in config).
- **Finding (consistent with, not proof of, a stateful RNG):** v1's random predictions equal, on **281 of 281** cache-miss rows, the sequence `random.Random(20261213).choice("ABCD")` drawn in sample order — the *stateful* RNG of the first implementation (`79d7f44`). The 4 cache-hit rows would have skipped the draw; their origin (stale cache or not) was not established. Current code is the stateless `sha256(seed:prompt)[0] % 4` (introduced in `80e5277` for E8: resume must not shift the draw). The two algorithms agree on 69/285 items, i.e. about chance.
- **What this does and does not show:** the 281 misses match the stateful sequence with draws skipped on cache hits. It does not prove which code ran, nor that the 4 cache-hit answers were stale, nor that no committed version could reproduce v1; those depend on history I could not recover.
- **Why v1 recorded commit `80e5277` yet used the stateful draw:** unresolved. The manifest says dirty; I did not establish whether the process started before the edit or how the dirty tree differed. This is stated as unknown rather than guessed.
- **Impact:** v1's random row (78/285) is consistent with an order-dependent RNG and is not reproduced by the current code (reproducibility from older commits was not tested). v2's row (79/285) is a pure function of (seed, prompt) and reproduced identically at `0ef99d2` (above). No ranking changes (random ≈ 0.27 either way; Qwen 0.572, majority-dev 0.242).
- **Defect?** Not in current code; the stateless design is the intended fix, covered by `test_random_baseline_is_a_pure_function_of_seed_and_prompt`. No code change, no new random-baseline experiment record needed. The seed was **not** changed or searched; both runs use `20261213`.

## R7 review (Codex) — first verdict FAIL on `0ef99d2`; fixed in `4b604c0`
Raw: `docs/ai_log/reviews/R7-step2.1-review.md`.
| # | Sev | Disposition |
|---|---|---|
| 1 | BLOCKER | **Fixed.** Refusal used to go through `_finalise` and overwrite metrics/manifest. Validation now precedes every write; tests compare all run-dir files byte-for-byte before/after a refused resume |
| 2 | MAJOR | **Fixed.** `read_predictions(repair=False)` for validation; test with a truncated line + mismatch leaves file unchanged and creates no `.bad` |
| 3 | MAJOR | **Fixed.** `runtime.force` excluded from run identity; test asserts the forced run has the same `run_id`/dir |
| 4 | MAJOR | **Superseded by R8/R9:** the post-load check was removed; current policy = a local model needs a pinned 40-hex commit `revision` to be resumable (see R8 table) |
| 5 | MINOR | **Fixed.** Non-int/None/out-of-range/bool dev labels → `DatasetError` (parametrized test) |
| 6 | MINOR | **Fixed** (wording above) |

## R8 re-review (Codex) — FAIL on `32e4fd7`; fixed in `f5a271a`
Raw: `docs/ai_log/reviews/R8-step2.1-rereview.md`. The stage-2 (post-load) verification was replaced by a simpler, stricter rule.
| # | Sev | Disposition |
|---|---|---|
| 1 | BLOCKER | **Fixed.** Missing provenance is refused for every model with records; complete unpinned legacy run covered by a test |
| 2 | MAJOR | **Fixed by removal.** No post-load check exists any more; unpinned+records is refused before any write (multi-model test, unpinned last, all files byte-equal) |
| 3 | MAJOR | **Fixed by removal** (`main`/unresolved revisions can never be treated as verified) |
| 4 | MAJOR | **Fixed.** Check moved ahead of `load_or_create_manifest`; test with a real manifest whose fingerprint would be back-filled stays byte-identical |
| 5 | MINOR | **Fixed** (wording above) |
| 6 | MINOR | **Fixed.** CLI-override run-id test; both refusal paths compare every run-dir file |
`433a29021ba7` was not modified (R8 listed SHA-256 for manifest/metrics/predictions/sample_manifest: a40db625…, 0da4a99b…, ff827bd5…, 6172a181…; re-checked at the end of Step 2.1).

## R9 re-review (Codex) — PASS-WITH-FINDINGS on `e54e8b4`; closed in `6e88a7f`
Raw: `docs/ai_log/reviews/R9-step2.1-rereview.md`. #1 (`main` counted as pinned) fixed — only a 40-hex commit id is pinned, regression test with `revision: main`; #2 CLI force test rewritten (config without `force`, asserts false vs true); #3 R7 row marked superseded. These three small fixes were verified by tests, `make demo` (run twice, no false refusal) and a fresh baseline rerun, but **not re-reviewed** by Codex.
Observation (historical — corrected in `6a31d93`, README and `configs/demo.yaml` now distinguish fresh inference from cache replay): the second consecutive `make demo` shows no latency (cache replay), so "fresh inference each time" in the README is not strictly true for repeat demos; pre-existing.

## R10 (Codex, scope-limited) — PASS-WITH-FINDINGS, no blocker
Raw: `docs/ai_log/reviews/R10-step2.1-final.md`. Confirmed: 40-hex pin rule, the two new tests are non-vacuous, README/demo wording accurate, R7 row superseded. Two doc findings fixed above. Step 2.1 closed at `6a31d93` + this doc commit; 119 offline tests + integration passed.
