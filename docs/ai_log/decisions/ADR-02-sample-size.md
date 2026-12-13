# ADR-02 — Declared sample size: 285 items (k=5 × 57 subjects)

**Status:** accepted · **Date:** 2026-12-13 · **Milestone:** M1 (preflight timing)

## Context

SPEC §5 deferred the main sample size to the M1 measurement, with a pre-committed choice
between 285 (k=5) and 171 (k=3). The trigger for shrinking was "> 2 s/item".

## Evidence

Measured on the full 57-item smoke run (`run bfb030b454fa`, CPU):

| model | mean ms/item | median ms/item |
|---|---|---|
| qwen2.5-1.5b-instruct | 1139 | 1048 |
| smollm2-360m-instruct | 568 | 520 |
| random_baseline | 0 | 0 |

Projection for 285 items: 285 × (1.139 + 0.568) ≈ **8.2 minutes**, plus ~10 s of model
loading. Measured 57-item wall time was 105 s, consistent with the projection.

## Decision

Declare **`sample_size_declared = 285`** (5 per subject × 57 subjects).

## Consequences

- 95 % CI ≈ ±5.8 pp (binomial), slightly wider for the stratified bootstrap that is actually
  reported. Stated in the report; per-subject granularity is 20 pp and is labelled trend-only.
- The 171-item cut (#8 in SPEC §15) is not triggered; it stays documented as the contingency.
- Scaling to 570 remains future work.
