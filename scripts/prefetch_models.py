"""Prefetch model weights so the demo and integration tests can run offline."""

from __future__ import annotations

import sys
import time

from huggingface_hub import snapshot_download

MODELS = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
)


def main() -> int:
    started = time.time()
    for repo in MODELS:
        print(f"[prefetch] {repo}", flush=True)
        path = snapshot_download(repo, token=False)
        print(f"  -> {path}  ({time.time() - started:.0f}s)", flush=True)
    print(f"[prefetch] done in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
