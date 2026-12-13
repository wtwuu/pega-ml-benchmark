# MLX backend extension experiment (branch `exp/mlx-backend`)

Independent of the delivered submission (`main` @ ba6d37c, valid run `433a29021ba7`, both untouched).
Time box 120 min (start 00:58, both models finished by 01:25).

## Setup (identical protocol to the main run)
285 items, sample sha256 `8cc20462b24bcd9a504c89542d4f7955fa42d8fe8d1c4c19d506541f213ce2ce`, dataset rev `c30699e8…`,
prompt `zs_v1` zero-shot, greedy (temperature 0), `max_tokens=8`, same answer parser (unchanged), fresh cache dirs
(`cache/mlx_qwen7b`, `cache/mlx_phi4`), new run IDs, clean tree (commit `e3b4f85`).
Environment: MacBook Air M3, 16 GB, mlx-lm 0.32.2, mlx 0.32.5, device `gpu` (Metal), 4-bit quantised MLX weights.
Models were run one at a time; never loaded together.

| Model | HF revision | Run ID |
|---|---|---|
| mlx-community/Qwen2.5-7B-Instruct-4bit | `c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed` | `2a14989c051b` |
| mlx-community/phi-4-4bit | `fc0f8f23d369dc29b55cad1d65cb5bf0dcbee910` | `3acf69931957` |

Both runs complete (285/285, 0 errors). Smoke runs (first 10 items, separate caches): `742eac3341c3` (Qwen), `6ef2d561d9f8` (Phi-4);
their accuracy was not used for any decision.

## Results
| Model | Backend / device / precision | Overall acc. | Cond. acc. | Unparseable | Mean ms/item | p95 ms | Load s | Peak mem (smoke, process) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct 4-bit | MLX / Metal GPU / 4-bit | **0.712** | 0.712 | 0 | 1023 | 2163 | 1.6 | ≈4.9 GB |
| Phi-4 4-bit (14B) | MLX / Metal GPU / 4-bit | **0.761** | 0.804 | 15 | 2384 | 5340 | 3.6 | ≈8.9 GB |
| Qwen2.5-1.5B-Instruct (main run) | transformers / CPU / fp32 | 0.572 | 0.574 | – | 1074 | – | – | – |
| SmolLM2-360M-Instruct (main run) | transformers / CPU / fp32 | 0.249 | 0.256 | – | 450 | – | – | – |
| Random / Majority(dev) | synthetic | 0.277 / 0.242 | – | n/a | ~0 | – | – | – |

Qwen 7B 95% CI (stratified bootstrap over subjects): 0.649–0.775. Phi-4: 0.705–0.814.
Memory: no swap observed, system memory-free ≥ 23% during the Phi-4 run.

## Caveats
* **Accuracy** is comparable with the main table (same items, prompt, parser, decoding cap).
* **Latency is not comparable on parameter count.** Backend (MLX vs PyTorch), device (Metal GPU vs CPU), and
  precision (4-bit vs fp32) all differ; e.g. Qwen 7B on MLX (1023 ms/item) is about as fast per item as Qwen 1.5B on CPU fp32 (1074 ms/item) despite ~5x more parameters. Do not attribute the difference to model size.
* Phi-4 has 15 unparseable outputs: with the fixed `max_tokens=8` it sometimes starts an explanation
  (e.g. `To compute the product …`) before giving a letter. Per the protocol the parser and cap were not changed after
  seeing test results; overall accuracy (unparseable = wrong) is the headline, conditional accuracy is secondary,
  and Phi-4's score is probably a mild underestimate under this cap.
* Memory column is the whole-process footprint measured on the 10-item smoke runs.
* Single run per model, no repeat; the CI reflects item sampling only.

## Other changes on this branch
* `pega_bench/adapters/mlx_lm.py` (+ registry, `runner._model_identity` treats `mlx_lm` like `local_hf`: pinned 40-hex revision required to resume).
* `tests/test_mlx_adapter.py` (7 contract tests; full offline suite: 133 passed, 1 integration deselected with a faked `mlx_lm`).
* Figure 2 fix: synthetic baselines (Random/Majority) show **n/a** parse rate instead of 1.00
  (`figures.py` by model key; `metrics.py` by record provenance for new runs). `report.pdf`/`slides.pdf` rebuilt from the unchanged run `433a29021ba7`
  (only derived figures/report files; metrics and predictions untouched).
* `mlx-lm` is an optional dependency in `requirements-mlx.txt` (darwin/arm64 marker), not in `requirements.txt`.
