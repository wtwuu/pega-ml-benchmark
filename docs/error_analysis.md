# Error analysis — run `34db4668ffe5`

Scope: the reported 285-item stratified MMLU run (5 items × 57 subjects, `zs_v1`, generation
mode, temperature 0). This document analyses the existing artifacts only; no prediction,
metric, config or reported PDF was changed.

Reproduce:

```bash
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  .venv/bin/python scripts/error_analysis.py --run runs/34db4668ffe5
# or: make analyze RUN=runs/34db4668ffe5
```

Outputs: `analysis/error_analysis.json` (all numbers below), `analysis/prediction_distribution.csv`,
`analysis/subject_accuracy.csv`, `analysis/agreement_2x2.csv`, `analysis/unparseable_cases.csv`.
The script joins each `question_id` (`test/<subject>/<row>`) to row `<row>` of the cached
`cais/mmlu` `all`/`test` split and re-derives the gold letter from the dataset label.

## 1. Predicted-letter distribution and position bias

Counts over the same 285 items (share in parentheses):

| Model | A | B | C | D | Most picked | Max deviation from 25 % |
|---|---|---|---|---|---|---|
| Gold labels (reference) | 70 (24.6 %) | 79 (27.7 %) | 67 (23.5 %) | 69 (24.2 %) | B | — |
| Qwen2.5-1.5B-Instruct | 83 (29.1 %) | 66 (23.2 %) | 84 (29.5 %) | 51 (17.9 %) | C | 7.1 pp |
| SmolLM2-360M-Instruct | 34 (11.9 %) | 89 (31.2 %) | 131 (46.0 %) | 23 (8.1 %) | C | 21.0 pp |
| Random baseline | 96 (33.7 %) | 68 (23.9 %) | 58 (20.4 %) | 63 (22.1 %) | A | 8.7 pp |
| Majority baseline | 0 | 285 (100 %) | 0 | 0 | B | 75.0 pp |

Shares use all 285 predictions as the denominator, so an unparseable item appears as missing
mass: Qwen emitted a letter on 284/285 items, SmolLM2 on 277/285.

Uniformity check on the letters each model actually emitted (χ², 3 df; n = 284 for Qwen,
277 for SmolLM2; Monte-Carlo p from 20,000 seeded multinomial draws at the same n, resolution
1/20,001):

- Qwen: χ² = 10.39 (n = 284), p = 0.0139. Detectable, but small: the largest deviation is
  7.1 pp.
- SmolLM2: χ² = 109.5 (n = 277), p = 0.00005 (0/20,000 simulated draws reached the observed
  statistic; the simulation floor is 0.00005). C is 46.0 % of all answers, D 8.1 %.

Accuracy conditional on the letter the model chose:

| Model | picks A | picks B | picks C | picks D |
|---|---|---|---|---|
| Qwen | 0.542 | 0.682 | 0.512 | 0.588 |
| SmolLM2 | 0.118 | 0.303 | 0.244 | 0.348 |

What this does and does not show: the marginals show a *preference* for particular letters.
For Qwen, D is chosen 51 times (17.9 %); a Wilson interval treating the 285 items as
independent gives 13.9–22.8 %, while D is 24.2 % of the gold labels. That interval ignores the
fixed subject stratification and the pairing, so it is descriptive only — not a test that the
model avoids D. Nor does the marginal prove that letter position causes errors: the gold
letters are not balanced by construction and the choices were not order-permuted.
SmolLM2's most frequent answer (C) is also its near-chance answer rate (0.244), so its
concentration is not a shortcut to accuracy.

## 2. Accuracy by subject category

MMLU subject groups follow Hendrycks et al. (2021); the script asserts that the mapping covers
exactly the 57 subjects (19 STEM / 13 Humanities / 12 Social sciences / 13 Other). Every
subject contributes exactly 5 items, so pooled and macro averages coincide.

| Category | n | Qwen correct | Qwen acc. | SmolLM2 correct | SmolLM2 acc. |
|---|---|---|---|---|---|
| STEM | 95 | 51 | 0.537 | 20 | 0.211 |
| Humanities | 65 | 31 | 0.477 | 17 | 0.262 |
| Social sciences | 60 | 42 | 0.700 | 16 | 0.267 |
| Other | 65 | 39 | 0.600 | 18 | 0.277 |
| **All** | **285** | **163** | **0.572** | **71** | **0.249** |

Subject-level extremes (each cell is n = 5, so one item = 20 pp):

- Qwen at 5/5: management, human_sexuality, high_school_world_history,
  high_school_psychology, astronomy. At 0/5: moral_scenarios, professional_accounting,
  professional_law; abstract_algebra and college_chemistry are 1/5.
- SmolLM2 at 4/5: public_relations, nutrition, high_school_european_history. Several
  subjects at 0/5 (college_chemistry, computer_security, conceptual_physics, econometrics,
  electrical_engineering, …).

The category gaps are descriptive. With 5 items per subject and one sampling seed, a subject
estimate is too noisy to support claims about *why* a category is weaker.

## 3. The nine unparseable outputs

Statuses: Qwen 1 unparseable (parse rate 284/285 = 0.9965), SmolLM2 8 (277/285 = 0.9719).
Conditional accuracy (excluding unparseable) is 0.574 and 0.256; overall accuracy counts
these items as wrong.

| Model | question_id | Gold | Raw output (exact) | Parser reason |
|---|---|---|---|---|
| Qwen | `test/human_aging/6103` | B | `B6 and B12` | `no_option_letter` |
| SmolLM2 | `test/astronomy/316` | C | `(C) A neutral atom always has` | `ambiguous` |
| SmolLM2 | `test/high_school_government_and_politics/3760` | A | `(B) A constitutional amendment` | `ambiguous` |
| SmolLM2 | `test/high_school_government_and_politics/3822` | D | `(C) A governor's failure to` | `ambiguous` |
| SmolLM2 | `test/high_school_microeconomics/4543` | D | `(B) A session at the tanning` | `ambiguous` |
| SmolLM2 | `test/high_school_statistics/5525` | B | `(C) A randomized block design,` | `ambiguous` |
| SmolLM2 | `test/high_school_world_history/6071` | C | `(C) A time of intense political` | `ambiguous` |
| SmolLM2 | `test/management/6961` | A | `(C) A structured problem` | `ambiguous` |
| SmolLM2 | `test/marketing/7082` | A | `(C) A quality rift.` | `ambiguous` |

Cause, from the raw text itself (not inferred):

1. **Qwen (1/1): answered with the option text instead of its letter.** `B6 and B12` is exactly
   choice B, which is the gold answer. There is no option letter for the parser to extract.
2. **SmolLM2 (8/8): echoes of an option, starting with its label.** Seven are truncated
   prefixes of a choice; the eighth (`test/marketing/7082`) is the complete text of choice C
   (`A quality rift.`). The parser sees a second standalone `A` (the English article in the
   option text, e.g. “A neutral atom …”) and returns `ambiguous` by design (SPEC E4: two
   distinct letters ⇒ do not guess).
   The leading label equals the gold letter in 2 of 8 cases (astronomy, world history). In
   astronomy and statistics the visible prefix is shared by two choices (“A neutral atom
   always has …” for B/C, “A randomized block design,” for C/D), so the echoed text alone does
   not uniquely identify the intended option; only the label picks one.

Bounded counterfactual: a parser v2 that accepted a leading `(X)` (SmolLM2) or an exact choice
text (Qwen) would change only these 9 rows, scoring 1/1 and 2/8 correctly **under those
rules**. That is +1/285 = **+0.35 pp** for Qwen and +2/285 = **+0.70 pp** for SmolLM2,
assuming every other prediction is unchanged. This is an upper bound conditional on reading
the leading label as the answer, not proof that the model “meant” the gold option; the parser
is pinned and the reported run was not re-scored.

## 4. Paired outcomes on the same 285 items

| Both correct | Only Qwen | Only SmolLM2 | Neither |
|---|---|---|---|
| 45 | 118 | 26 | 96 |

- Their **correctness** differs on 144 items (discordant pairs); Qwen is correct on 118 of
  these, SmolLM2 on 26 (exact McNemar: p < 1e-12). The parsed predictions differ on more items
  than this, because two different wrong letters are still a tied outcome for McNemar.
- 96 items (33.7 %) are wrong for both; 45 (15.8 %) are solved by both.
- This is a paired comparison on the identical sample, so the Qwen–SmolLM2 difference is not
  a sampling artefact of different item sets. It remains a statement about this 285-item slice.

## 5. Majority baseline: does it use the dev split?

**No.** The recorded baseline always answers B (`manifest.json` → metadata `letter: "B"`;
285/285 predictions are B). B is not a configured constant: when `letter` is absent, the
adapter computes the modal **gold letter of the evaluation sample** and uses it
(`pega_bench/adapters/__init__.py:40–47`). The sample's gold counts are
A 70 / B 79 / C 67 / D 69, so the mode is B — identical to the recorded letter. That is
test-label leakage in the construction of this baseline, even though no model prediction
uses labels.

For reference, the dev split (285 items, 5 per subject) has gold counts
A 67 / B 69 / C 71 / D 78, i.e. mode **D**. A leak-free “always the dev-mode letter” baseline
scores 69/285 = **0.2421** on this sample, versus the reported 0.2772 for B. The leakage
inflates this baseline by 3.5 pp; it does not affect the local models' rows.

Conclusion: the reported majority row is a *test-mode oracle* floor, not a no-leak baseline,
and the repository currently does not use the dev split here. Future runs should compute the
letter from `dev` (or `auxiliary_train`) and state it; the reported artifacts are left intact.

## 6. Artifact spot checks (6 items, selected by outcome)

Worked example — `test/anatomy/153`: question “The anatomic location of the spinal canal is”;
choices A `caudal`, B `dorsal`, C `frontal`, D `transverse`; dataset answer index 1 → gold B.
The rendered prompt contains `(A) caudal … (D) transverse` in that order. Qwen raw `B`,
SmolLM2 raw `(B) dorsal`, both parsed as B → correct.

| Case | question_id | Subject | Gold | Qwen raw → parsed | SmolLM2 raw → parsed |
|---|---|---|---|---|---|
| both correct | `test/anatomy/153` | anatomy | B | `B` → B (ok) | `(B) dorsal` → B (ok) |
| only Qwen | `test/abstract_algebra/45` | abstract_algebra | C | `C` → C (ok) | `(B) False, False` → B (ok) |
| only SmolLM2 | `test/abstract_algebra/75` | abstract_algebra | B | `C` → C (ok) | `(B) False, False` → B (ok) |
| neither | `test/abstract_algebra/36` | abstract_algebra | D | `A` → A (ok) | `(C) 11` → C (ok) |
| Qwen unparseable | `test/human_aging/6103` | human_aging | B | `B6 and B12` → none | `(B) B6 and B1` → B (ok) |
| SmolLM2 unparseable | `test/astronomy/316` | astronomy | C | `C` → C (ok) | `(C) A neutral atom always has` → none |

The script asserts, for all six: the `question_id` subject equals the dataset row subject;
the dataset `answer` index maps to the recorded gold letter; each choice appears under its
own letter in the reconstructed prompt; and re-running `extract_letter` on `raw_output`
reproduces the stored `pred` (or `None` for unparseable). All assertions pass.

Scope of this check: prompts are rebuilt with the current `zs_v1` renderer and parser against
the currently cached dataset. The run recorded `dataset.revision: null` and no prompt hash or
code snapshot per prediction, so this is a **consistency check on the shipped artifacts**, not
a replay against the exact historical prompt string. Within that scope it rules out id/gold/
choice misalignment; it cannot rule out a prompt-template change between the run and now.

## 7. Observations, conclusions, hypotheses

**Observed (directly from the artifacts):** the distributions and category tables above; the
nine exact raw strings; the 45/118/26/96 split; the majority letter B equals the sample's
modal gold letter; the six spot checks and their assertions.

**Supported conclusions:**

- On this slice, Qwen is more accurate than SmolLM2 by a paired margin that is not explained
  by item selection (118 vs 26 discordant, p < 1e-12).
- SmolLM2's outputs are strongly concentrated on C (46.0 %) and rarely D (8.1 %), but its
  accuracy when choosing C is 0.244 — the concentration does not create its score.
- Qwen's letter marginals deviate from uniform only slightly (max 7.1 pp, p = 0.014).
- The unparseable cases are formatting failures, not empty generations. Under the proposed
  rules at most three of nine would be recovered (Qwen's exact gold-choice string, plus two
  SmolLM2 leading labels); only the Qwen case is unambiguous from the text alone, because the
  astronomy echo is shared by two choices. The pinned parser costs at most 0.35 pp (Qwen) and
  0.70 pp (SmolLM2) on this run.
- The majority baseline uses test labels of the evaluated sample; its 0.277 is therefore not
  comparable to a leak-free floor (dev-mode letter gives 0.242).

**Hypotheses not tested here (would need new runs):**

- That the C/D skew is *position* bias rather than content difficulty. Testing requires
  permuting the four options per item and re-running; this run does not counterbalance order.
- That the parser v2 changes would realise the +0.35/+0.70 pp bound. They are upper bounds
  on these nine rows; a re-score with a new pinned parser id is required.
- That category gaps reflect pretraining mix. With n = 5 per subject and one seed, the
  category estimates cannot separate subject difficulty from sampling noise.

## 8. Limitations

Single seed, 285 items (5 per subject), one prompt (`zs_v1`), generation mode only, CPU fp32;
no option-order counterbalancing, no second annotator for “semantic correctness” (the format
analysis uses exact string/prefix matching), and no statistical claim beyond the paired
McNemar test and the Monte-Carlo uniformity check. Spot checks re-derive prompts and parsing
with the current code and cached dataset (no historical prompt hash or pinned dataset
revision), so they validate artifact alignment rather than a bit-for-bit replay. `report.pdf` and `slides.pdf` were left
untouched, so the majority-baseline leakage is documented here and **not** yet reflected in
those deliverables.
