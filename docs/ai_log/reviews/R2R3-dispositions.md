# R2/R3 dispositions — code review findings

Reviewer: Codex Free (independent context, via Herdr).
Raw review: `docs/ai_log/reviews/R2R3-code-review.md`.
Developer: OpenCode / DeepSeek V4.1 Flash Free.
Date: 2026-12-13.

Twelve findings were raised (1 BLOCKER, 11 MAJOR). **Ten accepted and fixed, one
partially accepted, one rejected for this submission.** Every accepted fix carries a
regression test in `tests/test_review_fixes.py`; the test names below are the verification.

| # | Sev | Finding | Disposition | Fix | Verified by |
|---|---|---|---|---|---|
| 1 | BLOCKER | Truncated trailing JSONL line quarantined but left in place; next append splices onto it and the prediction is lost on the next read | **Accepted — this was a real data-loss bug** | `read_predictions` now rewrites the file atomically with only valid records after copying bad bytes to `.bad` | `test_truncated_trailing_line_is_rewritten_not_spliced`, `test_partial_read_quarantine_is_idempotent` |
| 2 | MAJOR | An all-skipped run (no records) exited 0 and marked itself complete | **Accepted** | `no_usable = not records or all(n_ok == 0)` → exit 3, `NO_USABLE_PREDICTIONS`; fatal local-weight failure → exit 4 (E14) | `test_all_models_skipped_is_exit_3_not_a_false_success`, `test_fatal_adapter_unavailable_is_exit_4_preflight` |
| 3 | MAJOR | Random baseline advanced an RNG only on cache misses, so a resumed run produced a different answer sequence; seed was not in the cache identity | **Accepted** | Answer is now `sha256(seed:prompt)` (pure function), seed included in `requested_revision` used by the cache key | `test_random_baseline_is_a_pure_function_of_seed_and_prompt`, `test_random_baseline_seed_is_part_of_its_cache_identity` |
| 4 | MAJOR | Scores rounded to 6 dp before argmax; a close call can round into a tie and the tie rule then picks the wrong letter | **Accepted** | Full-precision scores stored and used for argmax; rounding only at display | `test_unrounded_scores_do_not_collapse_into_a_tie` |
| 5 | MAJOR | `Answer: Because …` matched the B of "Because"; a marked answer won even when another distinct option was present | **Accepted** | Letter-boundary guard `(?![A-Za-z0-9])`; marked answer only wins when no other distinct standalone letter exists, otherwise `ambiguous` | `test_marked_answer_needs_a_boundary_and_no_conflict` |
| 6 | MAJOR | Run identity is computed before revisions resolve; a changed dataset could reuse the old sample silently | **Partially accepted** | **Not** changing `run_id` mid-run: that would invalidate the reported artifact and contradict the documented identity rule. Instead: dataset fingerprint is stored in `sample_manifest.json` and a mismatch is fatal (exit 4); model revision is recorded in the manifest and is already part of the cache key. Residual gap stated in Limitations. | `test_dataset_fingerprint_change_refuses_to_reuse_the_sample` |
| 7 | MAJOR | `--retry-errors` / `--request-budget` are part of `run_id`, so recovery opens a new run directory | **Rejected for this submission** | SPEC §4 invariant 3 explicitly says `effective_config = config + CLI overrides`, and the headline run was executed under that rule. Changing the identity function after the reported run would make the shipped artifact unreproducible. Logged as future work (split logical identity from execution controls). | — (documented in `future_work.md`) |
| 8 | MAJOR | Transport attempts were hard-coded to 1, including after two 429s | **Accepted** | Adapters expose `last_attempts`; both success and error records carry it | `test_transport_attempts_reach_the_prediction_record`, `test_error_record_uses_the_adapter_attempt_count` |
| 9 | MAJOR | `--offline` was ignored by dataset loading and remote adapters | **Accepted** | `HF_HUB_OFFLINE`/`HF_DATASETS_OFFLINE` set, `local_files_only=True` for weights, remote adapter raises non-fatal `AdapterUnavailable` | `test_offline_mode_disables_remote_adapters`, `test_offline_flag_reaches_the_local_adapter` |
| 10 | MAJOR | Persistent OOM became per-item errors and the model kept grinding; prepare() failures escaped the skip path | **Accepted** | New `AdapterAborted`: remaining items are written as explicit `adapter_error` / `oom_aborted`, model marked `aborted`, next model continues; any `prepare()` exception is contained | `test_persistent_oom_aborts_one_model_and_continues` |
| 11 | MAJOR | Fallback generation was still labelled with the configured mode | **Accepted** | Recorded mode is derived from the payload kind actually produced | `test_fallback_generation_is_recorded_with_the_mode_actually_used` |
| 12 | MAJOR | Cache-only rerun lost all measured latency, so E10's "measured latency unchanged" failed | **Accepted (metric contract clarified)** | Cache payload stores the original latency; replayed records keep it; `latency_ms_recorded` aggregates all records while `latency_ms_measured` stays session-only. Report falls back to recorded when a session has no measured items. | `test_cache_rerun_keeps_recorded_latency` |

## Honest notes

- Finding 1 is the one that could have silently corrupted a reported number. It was not
  observable in the main run (no interruption), but it would have bitten exactly the
  scenario the assignment asks for — a run split across sessions.
- Finding 7 is a genuine disagreement, not a deferral for convenience: the reviewer is
  right that the UX is wrong, and I am not willing to rewrite the identity rule after
  the reported run. It is listed as the first engineering item in `future_work.md` §identity.
- Findings 6 and 12 both end in a documented contract statement rather than a silent
  behaviour change, because "what the number means" is the deliverable here.

`make test` after the fixes: 96 passed, 0 failed (integration tests excluded by marker).
