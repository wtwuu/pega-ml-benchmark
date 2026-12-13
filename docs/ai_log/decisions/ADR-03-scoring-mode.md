# ADR-03 — Main table uses generation mode; logprob kept as an ablation

**Status:** accepted · **Date:** 2026-12-13 · **Milestone:** M3 (pilot gate)

## Context

The adapter interface supports two scoring modes: letter log-likelihood (`logprob`, local
models only) and free generation + strict extraction (`generate`, every backend including
the remote reference model).

Before implementation the requester fixed the decision rule, so the pilot could not be
rationalised after the fact:

> logprob becomes the main table **only if** its accuracy is within 2 pp of generation
> **and** it is at least 3× faster. Otherwise the main table uses a single consistent mode.

Both arms use the identical prompt id (`zs_v1`), identical 57 stratified items, identical
decoding (`temperature=0`, `max_tokens=8`), and the same model (Qwen2.5-1.5B-Instruct).

## Evidence (`docs/ai_log/decisions/pilot-scoring-mode.json`)

| arm | run | accuracy | parse rate | unparseable | mean ms/item |
|---|---|---|---|---|---|
| logprob | `bfb030b454fa` | 0.5965 | 1.000 | 0 | 1139 |
| generation | `8307aba96800` | 0.6316 | 1.000 | 0 | 1186 |

The two modes disagree on **3 of 57 items** (5.3 %); the accuracy delta is 2 items and is
well inside the ±5.8 pp interval at this n.

## Decision

**Main comparison table (Table A) = generation mode for every model**, including the two
local ones. Logprob is retained as **Table B**, an ablation on the local models only.

Rationale, in the order that actually drove it:
1. The pre-registered gate is not met — logprob is neither within 2 pp nor faster, so it
   cannot be the primary mode without contradicting the written rule.
2. Generation is the only mode all three backends share, which is what the requester asked
   for: one consistent scoring mode in the main comparison, so a score difference can be
   attributed to the model rather than to the scoring machinery.
3. At ~100-token prompts on CPU, generating 1–3 tokens costs about the same as one forward
   pass, so the usual "logprob is much cheaper" argument does not apply *here*. This is a
   measured property of this setup, not a general claim.

## Consequences

- The parse-failure path becomes live rather than theoretical: `unparseable` and
  `parse_rate` are now meaningful for every model in the main table (they were vacuous for
  logprob).
- The main run reuses the same code path as the remote model, so a bug in extraction would
  show up immediately instead of only for Gemini.
- Cost: we give up the "logprob is the industry-standard scoring method" talking point in
  the main table, but we keep it as an ablation with numbers, which is stronger evidence
  than an assertion.
- Note for the report: 3/57 disagreements is a real limitation of n=57 for mode comparison;
  the claim is "no measurable advantage at this scale", not "generation is better".
