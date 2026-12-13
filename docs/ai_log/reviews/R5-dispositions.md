# R5 dispositions — error analysis audit

Reviewer: Codex Free. Raw findings: `docs/ai_log/reviews/R5-error-analysis.md`.
Date: 2026-12-13. All six findings were accepted; none required a change to the official run,
`report.pdf` or `slides.pdf`.

| # | Sev | Finding | Disposition | What changed |
|---|---|---|---|---|
| 1 | MAJOR | 144 is the count of discordant **correctness** outcomes, not prediction disagreements | **Accepted — wording** | Doc now says "their correctness differs on 144 items" and notes that different wrong letters are a tied outcome for McNemar |
| 2 | MAJOR | The χ² tests use the parsed-letter denominator (284 / 277), while the table shares use 285 | **Accepted** | Doc states the denominator rule under the table and reports `n_tested` per model in the JSON |
| 3 | MAJOR | Monte-Carlo p rounded to `0.0`, hiding the simulation floor | **Accepted** | Script stores `exceedances`, `monte_carlo_p` at 6 dp and the 1/20,001 resolution; doc reports p = 0.00005 with 0/20,000 exceedances |
| 4 | MAJOR | "All eight truncated" and "three semantically correct" overstate the text-only evidence | **Accepted** | Doc distinguishes 7 prefixes from the 1 complete echo (marketing), records that astronomy/statistics prefixes are shared by two choices, and calls the 3/9 a bound "under those rules", not proven intent |
| 5 | MAJOR | Spot checks rebuild prompts with current code/cache, so they are not historical replay | **Accepted** | Section 6 states the scope explicitly; section 8 lists the missing prompt hash and pinned dataset revision |
| 6 | MINOR | Wilson interval ignores stratification/pairing and cannot support a bias test | **Accepted** | Doc calls it descriptive only and removes the "lies entirely below" inference |

The JSON now also records `leading_label`, `complete_choice_match` and `prefix_of_choices` for
every unparseable case, so finding 4's claims can be re-checked without re-reading raw text.

Verification after the fixes: `make analyze RUN=runs/34db4668ffe5` regenerates the same
headline numbers (163/285 vs 71/285, 45/118/26/96, B = sample mode = 0.2772 vs dev-mode
0.2421); `git show --stat` confirms `report.pdf` and `slides.pdf` are untouched by the
analysis commits.
