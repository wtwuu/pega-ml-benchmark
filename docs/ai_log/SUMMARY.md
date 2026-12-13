# AI collaboration summary

> Historical snapshot of the original build (captured at `c447af2`). Later work and the final tool list are in `tools.md`.

This is the short version of `docs/ai_log/`. The raw material is exported from Herdr with
`make log` and stamped with the git commit it was captured at, so every claim below can be
checked against a transcript rather than taken on trust.

## 1. Tools and cost

| Tool | Role | Tier | Cost |
|---|---|---|---|
| OpenCode + DeepSeek V4.1 Flash **Free** | developer agent: architecture, code, tests, report | free model | 0 |
| Codex **Free** | reviewer agent: independent context, 3 review passes / 4 gates | free | 0 |
| Herdr 0.9.5 | routes prompts between the agents, owns the transcripts | local, open source | 0 |
| Google AI Studio (`gemini-2.0-flash`) | optional external reference model | free tier | 0 |
| Qwen2.5-1.5B-Instruct, SmolLM2-360M-Instruct | local inference | open weights | 0 |

The per-tool evidence and the no-billing statement are in `docs/ai_log/tools.md`.

No paid subscription, no billed API call and no trial credit was used. The optional Gemini
row is skipped automatically when `GEMINI_API_KEY` is unset.

## 2. Roles, kept genuinely separate

- **Developer** (OpenCode / DeepSeek Free) wrote everything in `pega_bench/`, the configs,
  the tests and the report text.
- **Reviewer** (Codex Free) ran in its own context with no shared memory. It received the
  spec and the code, not my reasoning, so it could disagree.
- **Herdr** delivered the prompt and persisted the reply. `make log` exports both sides.

The separation is the point: a reviewer that inherits the author's assumptions is a rubber
stamp. The reviewer disagreed with me at every gate.

## 3. Review nodes

| Node | Scope | Findings | Disposition | Artifact |
|---|---|---|---|---|
| R1 | SPEC v1.0 before any code | 10 | 8 accepted, 1 partial, 1 rejected (cache/resume must stay) | `reviews/R1-spec-review.md`, `R1-dispositions.md` |
| R2+R3 | code: metrics, parser, cache, runner, adapters, tests | 12 (1 blocker) | 10 fixed, 1 partial, 1 rejected | `reviews/R2R3-code-review.md`, `R2R3-dispositions.md` |
| R4 | report/slides numbers, reproducibility, disclosure | 8 | 8 accepted (7 fixed, 1 disclosed as a limitation) | `reviews/R4-report-review.md`, `R4-dispositions.md` |

Three review passes covered four planned gates: R2 and R3 were combined into one adversarial
code review, which is stated in the report rather than counted as two separate passes.

Findings that changed the design rather than the code:

- **R1**: the reviewer proposed deleting the response cache, the remote adapter and the
  retry/request-budget machinery to protect the time budget. I kept the cache and resume (they
  are the point of an automated pipeline) and kept the remote path, but confined retry and
  budget to it — a local inference failure is deterministic, so retrying it burns the clock
  and hides the failure. Rationale recorded in `R1-dispositions.md`.
- **R2 (BLOCKER)**: a truncated JSONL line was quarantined but not removed, so the next
  append would splice onto the fragment and lose a prediction on the next read. This was a
  real silent data-loss bug in exactly the "run split across sessions" scenario the
  assignment cares about. Fixed with an atomic rewrite and a regression test.

## 4. What the review actually changed

Concrete, verifiable changes, not stylistic churn:

1. `predictions.jsonl` is rewritten after quarantine (data integrity).
2. All-skipped runs exit 3 instead of pretending success; corrupt local weights exit 4.
3. The random baseline is deterministic per `(seed, prompt)` instead of depending on how
   many items had already been processed.
4. Argmax uses full-precision scores; the marked-answer regex no longer reads "Because" as B.
5. Transport attempt counts reach the prediction record (necessary for the 429 story to be
   true rather than asserted).
6. `--offline` is enforced for dataset, weights and remote adapters.
7. Persistent OOM aborts one model and continues, as specified — instead of grinding.
8. Cache replay preserves the originally measured latency.
9. The report's seed/hash labels, parse-rate applicability, weighted column and verification
   scope were corrected after R4 (see `R4-dispositions.md`).

Every code fix has a named regression test in `tests/test_review_fixes.py`; the report fixes
are verified by `make pdf` (value-to-model binding assertions) and by the page-count check.
`make test` runs 96 offline tests.

## 5. What was rejected, and why that matters

A review where everything is accepted is not a review. Two findings were not implemented:

- **R1**: dropping cache/resume to save time. Rejected — they are the guardrail the
  assignment's "automated pipeline" requirement is really about.
- **R2-7**: excluding execution controls from `run_id`. The reviewer is right that recovery
  UX is worse, but the reported run was executed under the documented identity rule; changing
  it afterwards would make the shipped artifact unreproducible. Filed as future work #11.

## 6. Refactoring evidence

- Adapter interface kept to four methods (`prepare`, `score_choices`, `generate`, `close`),
  which is why a fifth backend is a config entry rather than a code change.
- Retry policy extracted into `classify_error()` so the transport policy is testable without
  a network (see `tests/test_retry.py`).
- Metrics remain a pure function of `predictions.jsonl`; `pega-bench eval` recomputes them.
  This is what made the R2-1 fix safe to land while a 285-item run was in flight.

## 7. Reproduce this file

```
make log            # export transcripts + rebuild docs/ai_log/index.md
cat docs/ai_log/index.md
```

Snapshots are timestamped (`YYYYMMDDTHHMMSSZ-agent.md`) and carry the commit they were taken
at. The reviewer's transcripts are short because it was prompted for findings, not prose; the
dispositions carry the reasoning.

## 8. Honest limits

- No speed-up multiplier is claimed. There is no controlled human baseline in this
  assignment, so any "X% faster" number would be fabricated.
- The developer transcript is captured from the visible buffer while the agent is working
  (the alternate-screen history is only available when idle); this is recorded rather than
  hidden, because it is a real property of the tool.
- Reviewer findings are not automatically right. Two were rejected with written reasons, and
  one (R2-6) was only partially accepted.
