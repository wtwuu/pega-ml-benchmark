# Step 2 — Majority-baseline leakage fix (v2 run)

Developer after handoff: Claude Code (Sonnet 5.5). Reviewer: Codex (Herdr pane `w7:p2`).

## Agent handoff (as it happened)
- The previous developer agent (OpenCode, free tier) stopped when its quota ran out at HEAD `7299460`, leaving
  six uncommitted files. Claude Code took over, **reviewed that diff first rather than rewriting it**; the diff was
  correct and complete (adapter takes dev counts, refuses to infer from the sample, records provenance).
- Environment note (not a project defect): the Stop hook printed a non-blocking Node.js / llhttp dynamic-library
  version mismatch. Nothing was changed for it (no Homebrew or Herdr changes, no project code); the run was not affected.
- `GEMINI_API_KEY` exists in the environment for Step 3; it was never printed, logged or used here
  (the Gemini row is still `skipped` in this run).

## Code commits
| Commit | Change |
|---|---|
| `7536750` | Majority letter chosen from the MMLU **dev** split; manifest records `source_split`, `label_counts`, `selected_letter`; dataset + both model revisions pinned in `configs/main.yaml`; 4 regression tests |
| `bf2fd7f` | **Found while verifying:** the cache key did not contain the baseline letter, so the first v2 attempt replayed v1's cached `B` (manifest said `D`, 285/285 predictions were `B`, 285/285 cache hits). Cache key now includes `letter=…;split=…`; regression test fails without the fix, passes with it |

## Evidence chain (nothing overwritten)
- `runs/34db4668ffe5` — original run, untouched. `analysis/`, `docs/error_analysis.md`, R5 review untouched.
- `runs/_invalid/433a29021ba7-stale-majority-cache` — first v2 attempt (commit `7536750`), **invalid**, kept as evidence.
- `runs/433a29021ba7` — formal v2 run, commit `bf2fd7f`, tree clean (`manifest.git.dirty=false`).
  `run_id` is a config hash and `paths` is excluded from it, so the valid run reuses the invalid attempt's id; the invalid one is archived under `_invalid/`.

## Verification of the formal run
- `sample_manifest.sha256` = `8cc20462b24bcd9a504c89542d4f7955fa42d8fe8d1c4c19d506541f213ce2ce`, **identical** to v1; 285 items.
- Fresh inference: all 1140 predictions `cache_hit=false`. Run with an empty cache dir (`cache/v2_fresh`, git-ignored) via a copy of
  `configs/main.yaml` whose only difference is `paths.cache`; latency numbers are therefore measured, not replayed.
- Pinned: dataset `c30699e8…`, Qwen `989aa798…`, SmolLM2 `a10cc151…`; run offline from the local HF cache.
- Majority: dev counts A67 B69 C71 D78 → `D`, `source_split=dev`; 285/285 predictions `D`.
- Regression: changing test gold labels (A/B/C ×285) never changes the selected letter (`tests/test_majority_baseline.py`).
- `pega-bench eval` recompute matches `metrics.json` for all four models (accuracy and correct counts).
- Tests: 101 passed offline (`-m "not integration"`).

## Before / after (285 items, same sample)
| Model | v1 `34db4668ffe5` | v2 `433a29021ba7` |
|---|---|---|
| majority_baseline | 0.2772 (79/285), letter B from **test** labels | **0.2421 (69/285)**, letter D from **dev** labels |
| random_baseline | 0.2737 (78/285) | 0.2772 (79/285) |
| qwen2.5-1.5b-instruct | 0.5719 (163/285), 1 unparseable | 0.5719 (163/285), 1 unparseable |
| smollm2-360m-instruct | 0.2491 (71/285), 8 unparseable | 0.2491 (71/285), 8 unparseable |

Mean measured latency (ms/item): Qwen 1321 → 1074, SmolLM2 956 → 450 (possibly machine load; v1 also had 4 Qwen cache replays — not tested). Treat as indicative only.

Local-model predictions are **identical item by item** to v1 (0 differences), so fresh inference reproduces the original results.

**Unexplained / to be disclosed:** the random baseline differs on 216/285 items from v1. Current code derives the answer from `sha256(seed:prompt)`
(deterministic); v1 was produced on a dirty tree (commit `80e5277`) and 4 of its random rows were cache replays, so v1's random column cannot be
reproduced from this code. I did not investigate further. The 78 → 79 correct difference changes no ranking; no significance analysis was run.

## Not done (by instruction)
No new models, no prompt changes, `report.pdf` / `slides.pdf` not rebuilt (they still show the v1 majority row 0.277 and need Step 3 follow-up).

## R6 review (Codex) — verdict PASS-WITH-FINDINGS
Raw: `docs/ai_log/reviews/R6-step2-review.md`. Dispositions:
| # | Sev | Disposition |
|---|---|---|
| 1 | MAJOR | **Fixed** (test only): `load_split` monkeypatched, asserts dev was requested twice |
| 2 | MAJOR | **Open, documented:** resuming a run dir that already holds stale predictions skips the cache. Mitigation used here: the invalid dir was archived before the rerun. A provenance check on resume is a code change after the evaluated commit `bf2fd7f`, so it was not made |
| 3 | MINOR | **Open:** test seeds with the new key format; a true legacy-key and same-letter/different-split case are not covered |
| 4 | MINOR | **Fixed** (wording above) |
| 5 | MINOR | **Open:** empty dev split would select `A`; real dev split has 285 rows, so the formal run is unaffected |
Code was deliberately left at the evaluated commit so HEAD code == run code; #2/#3/#5 are candidates for Step 3 if wanted.
