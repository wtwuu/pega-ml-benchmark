# Future work

Deferred on purpose, with the reason and the cost of doing it later. Nothing here was
silently dropped: each item has a trigger that would have moved it into scope.

## Measurement quality

1. **Scale the main sample to 570 items (k = 10 per subject).**
   Current n = 285 → 95 % CI ≈ ±5.8 pp, and only 5 items per subject, so subject-level
   results are trends. Cost: ~16 min of CPU inference (measured 1.14 s + 0.57 s per item).
   Trigger to include now: if the run had finished before T+4:00.

2. **Full `validation` split (1,531 items) for one model, as a representativeness check.**
   Would show whether the 285-item rankings survive a 5× larger, still-untouched sample.
   Cost: ~45 min for Qwen alone. Trigger: 2 extra hours.

3. **Cross-check scores against `lm-evaluation-harness`** (it has a native `mmlu` task).
   A third-party number next to ours is the strongest possible evidence that the metric is
   implemented correctly. Cost: 45–60 min including dependency conflicts. Cut #7 in the plan.

4. **Per-subject heatmap and error-type breakdown.**
   The three priority figures ship (accuracy with CI, coverage vs parse rate, accuracy–latency);
   these two would add analysis but not conclusions at n = 5 per subject.

## Prompting

5. **5-shot ablation** (exemplars from the `dev` split, never used for scoring).
   Published MMLU numbers are 5-shot, so this is the only way to compare against the
   literature. Cut #2 in the plan.

6. **Chain-of-thought / self-consistency comparison.**
   Deliberately excluded: 10–30× output tokens, small models often degrade, and it multiplies
   the answer-extraction ambiguity. Would need a separate extraction strategy.

7. **Prompt-format ablation** (letter-only vs. "answer is X" vs. boxed output) to separate
   instruction-following from knowledge. Cheap (~20 min) but adds a fourth table.

## Engineering

8. **Working MPS path.** Every MPS forward pass currently crashes with an uncatchable
   Objective-C exception (`MPSNDArray arrayViewWithShape:strides:`), so all local numbers are
   CPU fp32. A torch/Metal combination that works would roughly halve the wall clock.

9. **GitHub Actions CI** running only `make test` (never integration). Cut #3 because the repo
   is private for now.

10. **Concurrency.** Adapters are sequential per model. Two local models could run in parallel
    if memory allowed (16 GB unified is the binding constraint).

11. **Split logical run identity from execution controls** (R2-7).
    `--retry-errors`, `--request-budget` and `--offline` currently change `run_id`, so
    recovery opens a new directory. The fix is a two-part identity: `run_id` over the
    experiment (dataset + sample + prompt + models + decoding), and a per-session record of
    execution controls. Not done here because the reported run was executed under the
    documented v1.1 rule and changing it afterwards would make that artifact irreproducible.

12. **Pin dataset and model revisions into `run_id`** (R2-6, residual).
    The dataset fingerprint is validated and the model revision is recorded and cache-keyed,
    but neither enters the identity hash. A future version should resolve both before the
    run directory is created.

13. **Cost accounting for paid tiers.** Everything here is free tier, so token pricing is
    out of scope; a paid deployment would want `cost_usd` next to `latency_ms`.

## Scope

14. **Additional datasets** (MMMU for multimodal, MVTec-AD for anomaly detection) behind the
    same runner. The adapter interface was kept dataset-agnostic for exactly this reason, but
    the sampler and prompt builder are MMLU-specific.

15. **Web dashboard / scheduled regression runs** on model updates. Out of scope for an
    evaluation of the *pipeline*, but the artifact format (`runs/<id>/metrics.json`) was
    designed to be diffed between runs.

## Statistical

16. **Bootstrap the weighted estimand too**, not just the macro one, so the
    publication-comparable number carries its own interval.

17. **McNemar test** between models once n is large enough to make the comparison meaningful.
    At n = 285 the honest statement is "the intervals overlap".
