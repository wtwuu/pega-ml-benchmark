# ADR-01 — Inference device: CPU, not MPS

**Status:** accepted · **Date:** 2026-12-13 · **Milestone:** M1 (preflight timing)

## Context

The machine is an Apple M3 with 16 GB unified memory. `torch.backends.mps.is_available()`
returns `True`, so MPS looked like the obvious way to make local inference affordable
within an 8-hour budget.

## Evidence

The first real run (`configs/smoke.yaml`, 3 items) died with exit code 134:

```
*** Terminating app due to uncaught exception 'NSInvalidArgumentException',
reason: '-[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector sent to instance'
   at::native::_mps_linear_nograph ... at::mps::dispatch_sync_with_rethrow
```

This is an Objective-C exception raised inside the Metal dispatch queue. It is **not**
catchable from Python — a `try/except RuntimeError` cannot help, and the whole process
dies mid-run. Reproduced with both `float16` and `float32`, and with both models
(SmolLM2-360M and Qwen2.5-1.5B), torch 2.15.0.

CPU timings measured with the real prompt (`zs_v1`, ~100–110 tokens):

| model | dtype | device | forward pass |
|---|---|---|---|
| SmolLM2-360M-Instruct | fp32 | cpu | 0.22 s |
| Qwen2.5-1.5B-Instruct | fp32 | cpu | 1.25 s |

## Decision

Default `device: cpu`. MPS remains available via `--device mps` for anyone with a working
torch/Metal combination, but it is not on any path this assignment relies on.

## Consequences

- 285 items × (1.14 s + 0.57 s) ≈ 8 min of inference — comfortably inside the budget, so
  the crash costs throughput but does not threaten the deliverable.
- The documented OOM/NaN fallback chain (SPEC §8) is now a secondary safety net rather than
  the main defence; the main defence is "do not enter the crashing path".
- Recorded as a real (not hypothetical) instance of risk K3 in the report's limitations:
  the mitigation is a device default, not a code fix, and that is stated plainly.
