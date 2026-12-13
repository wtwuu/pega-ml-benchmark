# R4 dispositions — report and deliverable audit

Reviewer: Codex Free. Raw findings: `docs/ai_log/reviews/R4-report-review.md`.
Date: 2026-12-13. All eight findings were accepted; seven were fixed in the artifacts and one
(reproducibility) was converted into an explicit limitation plus a stronger bundle.

| # | Sev | Finding | Disposition | What changed |
|---|---|---|---|---|
| 1 | MAJOR | The report labelled `sample_sha256` as the sampling "seed" | **Accepted — factual error** | Section 3 now prints the real seed (`20261213`, read from `sample_manifest.json`) and separately labels the manifest hash |
| 2 | MAJOR | "Every number is verified" overstated the renderer: it only checked string presence, and pilot numbers come from another file | **Accepted** | Added `assert_table_binding()`: each model's accuracy must appear in that model's own row, in both report and slides; prose now names `metrics.json` + sample/run manifests and says pilot numbers come from `pilot-scoring-mode.json` |
| 3 | MAJOR | Prose promised a weighted estimate and a "Table B" that were not in the report | **Accepted** | Table A gained a real `Weighted acc.` column from `metrics.json`; the log-likelihood ablation is now described as a 57-item pilot with its artifact path instead of a missing table |
| 4 | MAJOR | Parse rate `1.000` was shown for synthetic and log-likelihood rows where `parse_rate_applicable=false` | **Accepted** | Table A and Figure 2 render `n/a` for those rows; slide 5 shows `n/a` for the log-likelihood arm and explains why; a footnote states the rule |
| 5 | MAJOR | Exact replay was overstated: revisions resolved to `main`, the tree was dirty, dataset revision not pinned | **Accepted (disclosed, not solved)** | New Limitations bullet states model revisions, dirty-tree status, dataset fingerprint and what replay actually requires; header now prints `tree dirty`; `config.resolved.json` and commit are in the bundle |
| 6 | MAJOR | "Four gated reviews" was premature; SUMMARY misdescribed R1 finding 3 | **Accepted** | Report, slides and SUMMARY now say "three review passes covering four gates (R2/R3 combined)"; R1 is described correctly as proposing to **cut** the cache/remote/retry machinery, which was kept and confined instead; this disposition file closes R4 |
| 7 | MAJOR | `submission/artifacts/` and `docs/ai_log/tools.md` were claimed but absent | **Accepted** | Created `docs/ai_log/tools.md` (tool inventory, plan, evidence, no-billing statement, explicit limits) and `submission/artifacts/` with a checksum index |
| 8 | MINOR | "Partition asserted at render time" was untrue; MPS "halve the wall clock" and "costs one item" exceeded evidence | **Accepted** | `build_report()` now calls `check_invariant()`; MPS sentence says the effect was not measured; slide 7 says "at most the in-flight item" |

## Notes

- Finding 1 is the kind of bug a renderer is supposed to prevent, and it happened because the
  value was formatted into the template rather than read with its label. The fix reads the
  seed from the artifact and prints the hash under its own name.
- Finding 2's deeper point is right: "generated, not typed" is a claim about provenance, not
  about truth. The stronger assertion (value ↔ model row) is what makes the claim testable.
- Finding 5 is a limitation, not a defect that can be fixed after the fact. The run is what it
  is; the honest response is to say precisely what replay needs.

Verification after the fixes: `make test` 96 passed; `make pdf RUN=runs/34db4668ffe5` reports
"numbers verified", page count 3; `make demo` runs fresh inference in ~6 s offline.
