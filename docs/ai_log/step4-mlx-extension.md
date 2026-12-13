# Step 4 — MLX backend extension and final integration (branch `exp/mlx-backend`)

Agent roles: Claude Code (Sonnet 5.5; developer/integrator) and Codex (independent reviewer, Herdr pane `w7:p2`, R12).

* Branch created from `main` @ ba6d37c; delivered run `433a29021ba7` untouched.
* Added `pega_bench/adapters/mlx_lm.py` (generate mode, lazy import, pinned revision), registry entry, runner identity/provenance
  handling (`mlx_lm` treated like `local_hf`), 7 contract tests (fake `mlx_lm`), configs `configs/mlx_*.yaml`.
* Smoke (10 items, separate caches; accuracy not used for decisions): Qwen `742eac3341c3`, Phi-4 `6ef2d561d9f8`.
* Formal runs on commit `e3b4f85` (clean tree): Qwen2.5-7B 4-bit `2a14989c051b` = 0.712; Phi-4 4-bit `3acf69931957` = 0.761
  (cond. 0.804, 15 unparseable). Both 285/285, same sample sha256, prompt, decoding, parser.
* Figure 2 bug (synthetic baselines shown with parse rate 1.00) fixed in `figures.py`/`metrics.py`.
* Final integration: `scripts/verify_and_compare.py` (verifies the 3 runs, recomputes metrics from predictions — 0 differences — and builds
  `docs/comparison.{md,csv}`), README MLX section, report (3 pages, Table B), package script adds `mlx_runs/`.
* Tests: 130 passed, 1 integration deselected; same result with `mlx`/`mlx_lm` imports blocked (non-Apple-silicon simulation).
* Environment note: HF token in `~/.cache/huggingface` is expired; downloads/metadata used `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`.
* Not done: no GitHub push (no remote configured; user said not to push); slides are a reference version only (user redesigns them).
* Cloud models remain incomplete (Gemini run `2c4ca9e47037`, evidence kept); no cloud accuracy claimed.

## R12 review (Codex, `docs/ai_log/reviews/R12-mlx-branch.md`): PASS-WITH-FINDINGS, no blocker
Dispositions (single fix pass, per the "no multi-round fixes" instruction; fixes after R12 were verified by tests but not re-reviewed):
1. MAJOR optional dependency → fixed: `requirements-mlx.txt` (darwin/arm64 marker, `mlx-lm==0.32.2`), removed from `requirements.txt`.
2. MAJOR offline load → fixed: with `offline: true` the adapter resolves the pinned snapshot via `snapshot_download(local_files_only=True)` and loads that path; 2 new tests (present/missing snapshot). Also verified manually against the cached Qwen snapshot.
3. MAJOR verifier mutability/coverage → fixed: `repair=False`, fails on duplicate/malformed lines, compares CI, macro, error types, per-subject, applicability.
4. MAJOR sample identity → fixed: recomputes each manifest digest, checks expected hash, ordered question-id identity across runs, per-model prediction ids vs sample. Result: ALL OK.
5. MINOR historical `parse_rate_applicable` for synthetic rows in the old run's stored metrics → accepted limitation: old records carry no backend id; figure/table/report use model keys (n/a); new runs use provenance. Stored metrics of 433a29021ba7 intentionally untouched.
6. MINOR quantisation label → fixed (read from the snapshot `config.json`: "4-bit, group 64"); doc line corrected.
Note: the two MLX formal runs executed at commit `e3b4f85`; the adapter changes above (offline resolution, quantisation metadata) came afterwards and do not affect inference, prompts or parsing. Test count after fixes: 130 passed, 1 integration deselected (also with mlx imports blocked).

## Final renderer/document consistency pass (branch `final/renderer-consistency`)
No model reruns, no metrics/predictions edits. Report Figure 1 (six entries, CI, 0.25 chance line, colour by CPU-fp32 / MLX-Metal-4-bit / synthetic),
Figure 2 (six entries, n/a parse rate for baselines) and the accuracy-vs-latency chart (four LLMs only, colour/marker per backend, not placed in the 3-page PDF)
are generated from `docs/comparison.csv`, itself built by `scripts/verify_and_compare.py` from the three formal runs' original artifacts. Header, architecture,
system design, models section and reproduction text now describe the MLX backend and the three separate runs; the stale "Qwen2.5-1.5B is best" claim is scoped
to the CPU run (overall best: Phi-4 0.761, CI overlapping Qwen2.5-7B). 3 new renderer tests; suite: 133 passed, 1 integration deselected.
Not independently re-reviewed by Codex (user asked for a consistency pass only).
