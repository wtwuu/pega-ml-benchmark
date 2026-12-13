# Tools and zero-cost evidence

Every tool used for this assignment was free. This page records *which* tool, *which free
plan*, and *what evidence exists in this repository*. It also states plainly what cannot be
evidenced from inside the repo.

## Inventory

| Tool | Version / model id | Free plan used | Evidence |
|---|---|---|---|
| OpenCode | CLI coding agent | open source client, no subscription | developer transcripts in `docs/ai_log/raw/`; model label below |
| DeepSeek V4.1 Flash **Free** | `opencode/deepseek-v4.1-flash-free` | provider's free tier; the model id itself carries `free` | session metadata in the exported transcripts |
| Codex | `codex` CLI v0.177.4, model label `gpt-6.1-terra high`; newly created free ChatGPT account | free plan | reviewer transcripts in `docs/ai_log/raw/`; review artifacts R1–R12 |
| Herdr | 0.9.5 | local CLI, open source | `herdr agent list` output captured by `make log`; transcripts |
| Google AI Studio | `gemini-2.0-flash` in the original config (skipped); `gemini-3.8-flash`, `gemini-3.6-flash` (probe only), `gemma-4-31b-it` in Step 3 | Free tier, Default Gemini Project, no billing configured (author screenshots, `evidence/`) | original run: not called; Step 3: incomplete run `2c4ca9e47037`, see `step3-cloud-reference.md` |
| Qwen2.5-1.5B-Instruct | `Qwen/Qwen2.5-1.5B-Instruct` | open weights, Apache-2.0 | model id + license in the HF cache; revision recorded in `manifest.json` |
| SmolLM2-360M-Instruct | `HuggingFaceTB/SmolLM2-360M-Instruct` | open weights, Apache-2.0 | as above |
| MMLU | `cais/mmlu`, config `all`, split `test` | public research dataset | fingerprint in `sample_manifest.json` |
| Python stack | torch 2.15.0, transformers 5.27.1, datasets 5.2.0, matplotlib 3.11.2 | open source | `requirements.txt`, `manifest.json.versions` |
| Google Chrome | 159 | local browser, free | used only for HTML→PDF headless printing |

## No-billing statement

I (the author) confirm that, for this assignment:

- no paid AI subscription was purchased or used;
- no API call was billed — the only remote model configured is on a free tier and was not
  called in the reported run;
- the local models are open weights, not a hosted service;
- Herdr, OpenCode and all Python dependencies are open source and run locally.

This statement is the honest form of evidence available: a "billing dashboard" screenshot
would only prove what an account looked like at one moment, and there is no account to show
for a free model. Where a claim depends on a plan (e.g. "Codex Free"), the plan name is in
the tool table above and the corresponding agent transcript is in `docs/ai_log/raw/`.

## What is *not* claimed

- No token-cost accounting: the reported run cost zero by plan, so a per-token dollar figure
  would be fictional.
- No speed-up multiplier versus an unaided human: there is no controlled baseline.
- The optional Gemini row is described as "available" in the report, not as "evaluated". The
  table says it was skipped, which is what the manifest records.

## Addendum — Step 2/2.1/3 (handoff and tool use, as it happened)
- OpenCode (DeepSeek Free) stopped at `7299460` when its free quota ran out. Claude Code (Sonnet 5.5) took over: reviewed the uncommitted diff, then Step 2, 2.1 and 3.
- Claude Code tools used: shell/git/pytest, file edit, one web-fetch sub-agent to read Google's pricing, rate-limit and OpenAI-compatibility pages, Herdr CLI to message the Codex pane, and direct HTTPS calls to the Gemini API (free tier). `GEMINI_API_KEY` was read from the environment only and never printed or written.
- Codex (independent reviewer, Herdr pane `w7:p2`) wrote R6–R10 (and the final submission check R11 if present); its files are in `docs/ai_log/reviews/` unedited.
- Environment note: a non-blocking Stop-hook error (Node.js / llhttp dylib mismatch) appeared; recorded, not fixed, no effect on results.
- The "no paid subscription / no billed API call" statement above applies to the original build. It is **not** extended to the Claude Code session. The Google project behind the Gemini key was later shown, by the author's AI Studio screenshots, to be Free tier / Default Gemini Project / no billing configured (`evidence/`).

## Step 4 addendum (MLX extension)
Claude Code (Sonnet 5.5) developed the MLX adapter and ran the experiments; mlx-lm 0.32.2 / mlx 0.32.5 were installed into the
project venv; Codex (Herdr pane w7:p2) reviewed the branch as R12. See `step4-mlx-extension.md`.

## Final tool-usage list and evidence index (2026-12-14)
| Role / tool | Used for | Evidence | Status |
|---|---|---|---|
| OpenCode + DeepSeek V4.1 Flash Free (Developer) | spec, pipeline, tests, first report, error analysis, up to `7299460` | `raw/…developer.md`; `developer-agent` commits | verified |
| Claude Code, Sonnet 5.5 (Developer after handoff) | Step 2/2.1 fixes, Gemini/Gemma attempt, MLX extension, final integration (`7536750`…HEAD) | session transcript; commit trailers | verified |
| Codex (Reviewer, Herdr pane `w7:p2`) | R1–R12 | `raw/…reviewer.md`, `reviews/` | verified; free ChatGPT account |
| Herdr 0.9.5 | routing prompts to Codex, transcript export | transcripts | verified |
| Google AI Studio API | Step 3 Gemini/Gemma attempt (incomplete, unscored) | `evidence/`, `submission/artifacts/gemini_incomplete/` | verified; Free tier, no billing |
| mlx-lm 0.32.2 / mlx 0.32.5 | MLX backend | `mlx_experiment.md`, run manifests | verified |
Statement on cost: the no-billing statement above covers the original build and the Gemini API (per screenshots). No free-usage claim is made for Claude Code.
