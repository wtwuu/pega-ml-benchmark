# Environment notes

Everything here was verified on the machine used for this assignment
(Apple M3, 16 GB unified memory, macOS). It is intentionally explicit: three of
these items cost wall-clock time if you hit them cold.

## 1. Python 3.11, not the system 3.15

PyTorch does not publish wheels for Python 3.15 yet, so `pip install torch` fails on
the system interpreter. Use Homebrew's 3.11:

```
/opt/homebrew/opt/python@3.11/bin/python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

`make setup` does this for you. If `python@3.11` is installed but not linked
(`/opt/homebrew/opt/python@3.11` missing), the venv is created but its `bin/python`
symlink dangles. Fix by linking the keg once:

```
ln -s ../Cellar/python@3.11/3.11.18 /opt/homebrew/opt/python@3.11
```

This was hit on first attempt and is the single most likely failure for a fresh clone.

## 2. No CUDA: CPU / MPS only

`torch.backends.mps.is_available()` is `True`. Local adapters use `mps` + `float16`
and automatically fall back to `cpu` + `float32` if they see an OOM or NaN, recording
`fallback_reason` on each affected prediction. Model loading is strictly sequential
(`--models` can split a run) because two sub-2B models in fp16 plus the OS is already
close to the 16 GB ceiling.

## 3. An expired Hugging Face token in the cache breaks public downloads

`~/.cache/huggingface/token` may exist and be expired. `huggingface_hub` sends it
implicitly, so public repositories return `401 Repository Not Found` — which reads
like the dataset is gone. The pipeline therefore passes `token=False` explicitly for
the dataset and both models, so a stale credential on the machine cannot break a
reproducible run. If you *need* a gated model, export a valid `HF_TOKEN` and set
`dataset.token: null` in the config.

## 4. PDF generation without LaTeX

No `pandoc`, `typst` or LibreOffice on this machine; Chrome 159 is present. The
report and slides are HTML + print CSS rendered with

```
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --print-to-pdf=out.pdf file:///abs/path/page.html
```

Chrome's print path handles `@page` margins and embeds PingFang/Noto CJK, so English
and Chinese both render without extra fonts.

## 5. Free tiers used

| Tool | Tier | Cost | Notes |
|---|---|---|---|
| Herdr 0.9.5 | local CLI, open source | 0 | pane orchestration + transcript export |
| OpenCode + DeepSeek V4.1 Flash Free | free model | 0 | developer agent |
| Codex Free | free | 0 | independent reviewer agent |
| Google AI Studio (`gemini-2.0-flash`) | free tier | 0 | optional external reference model |
| Qwen2.5-1.5B-Instruct / SmolLM2-360M-Instruct | open weights | 0 | local inference |

No paid subscription, no billed API call, no trial credit was used.

## 6. Reproduce

```
make setup        # venv + pinned deps
make download     # dataset + weights (~3.7 GB, once)
make test         # unit + contract, offline
make test-int     # 5-10 real items, one local model
make run-smoke    # 57-item stratified run
make run-main     # 285-item reported run
make pdf RUN=runs/<run_id>
```
