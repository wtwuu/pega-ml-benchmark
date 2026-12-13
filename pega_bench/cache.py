"""Content-addressed response cache (SPEC §9).

Deliberately minimal: one JSON file per key, no eviction, no locking beyond
atomic replace. Re-runs are free, offline demos are honest, and a 429 storm
cannot corrupt a finished run.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def cache_key(
    *,
    model_key: str,
    model_revision: str | None,
    scoring_mode: str,
    prompt_id: str,
    chat_template_id: str | None,
    prompt: str,
    decoding: dict,
    max_tokens: int | None,
) -> str:
    payload = {
        "model_key": model_key,
        "model_revision": model_revision,
        "scoring_mode": scoring_mode,
        "prompt_id": prompt_id,
        "chat_template_id": chat_template_id,
        "prompt": prompt,
        "decoding": {k: decoding[k] for k in sorted(decoding)},
        "max_tokens": max_tokens,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class ResponseCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path_for(self, mode: str, key: str) -> Path:
        return self.root / mode / key[:2] / f"{key}.json"

    def get(self, mode: str, key: str) -> dict[str, Any] | None:
        path = self.path_for(mode, key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            # A corrupt cache entry must never poison a run: treat as a miss.
            return None

    def set(self, mode: str, key: str, value: dict[str, Any]) -> None:
        path = self.path_for(mode, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        os.replace(tmp, path)
