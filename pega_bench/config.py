"""Effective-config resolution and run identity (SPEC §4 inv.3, §9)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    """Invalid or unusable configuration (exit code 4)."""


DEFAULTS: dict[str, Any] = {
    "dataset": {
        "name": "cais/mmlu",
        "config": "all",
        "split": "test",
        "revision": None,
    },
    "sample": {"preset": "smoke", "k_per_subject": None, "seed": 20261213},
    "prompt": {"id": "zs_v1", "shots": 0},
    "decoding": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 8},
    "runtime": {
        "timeout_s": 60,
        "max_retries": 3,
        "request_budget": 500,
        "max_prompt_tokens": 4096,
        "device": "auto",
        "offline": False,
        "limit": None,
        "retry_errors": False,
    },
    "models": [],
    "paths": {"runs": "runs", "cache": "cache"},
}

# Fields that must NOT influence run identity (machine-local or cosmetic).
_NON_IDENTITY_PATHS = ("paths",)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"config root must be a mapping: {path}")

    cfg = _deep_merge(DEFAULTS, raw)
    # drop None-valued runtime overrides so they do not shadow defaults
    if overrides:
        cfg = _deep_merge(cfg, {k: v for k, v in overrides.items() if v is not None})

    validate_config(cfg)
    cfg["_source"] = str(path)
    return cfg


def validate_config(cfg: dict) -> None:
    models = cfg.get("models") or []
    if not models:
        raise ConfigError("config must declare at least one model")
    keys = [m.get("key") for m in models if isinstance(m, dict)]
    if len(keys) != len(models) or not all(keys):
        raise ConfigError("every model entry needs a non-empty 'key'")
    if len(set(keys)) != len(keys):
        raise ConfigError(f"duplicate model keys: {keys}")
    for model in models:
        if not model.get("backend"):
            raise ConfigError(f"model {model.get('key')} is missing 'backend'")

    k = cfg["sample"].get("k_per_subject")
    if k is not None and (not isinstance(k, int) or k <= 0):
        raise ConfigError("sample.k_per_subject must be a positive integer or null")

    dec = cfg["decoding"]
    if float(dec.get("temperature", 0)) < 0:
        raise ConfigError("decoding.temperature must be >= 0")

    rt = cfg["runtime"]
    if int(rt.get("max_retries", 0)) < 0:
        raise ConfigError("runtime.max_retries must be >= 0")
    if int(rt.get("max_prompt_tokens", 0)) <= 0:
        raise ConfigError("runtime.max_prompt_tokens must be > 0")

    if cfg["prompt"].get("id") not in PROMPT_IDS:
        raise ConfigError(f"unknown prompt id: {cfg['prompt'].get('id')}")


# Imported lazily to avoid a cycle; kept here as the single source of truth.
from pega_bench.prompts import PROMPT_IDS  # noqa: E402


def identity_payload(cfg: dict) -> dict:
    payload = {k: v for k, v in cfg.items() if k not in _NON_IDENTITY_PATHS}
    payload.pop("_source", None)
    # `force` is an execution switch, not an experiment parameter: it must target the same run.
    payload["runtime"] = {k: v for k, v in payload.get("runtime", {}).items() if k != "force"}
    payload["models"] = sorted(payload.get("models", []), key=lambda m: m["key"])
    return payload


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def effective_config_sha256(cfg: dict) -> str:
    return hashlib.sha256(canonical_json(identity_payload(cfg)).encode()).hexdigest()


def compute_run_id(cfg: dict) -> str:
    """Stable across sessions; changes for any override that can change results."""
    return effective_config_sha256(cfg)[:12]


def snapshot_versions() -> dict:
    import platform
    import sys

    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for pkg in ("torch", "transformers", "datasets", "numpy"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:  # pragma: no cover - optional deps
            versions[pkg] = None
    return versions
