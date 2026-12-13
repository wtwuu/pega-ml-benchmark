"""MMLU loading, deterministic stratified sampling, sample manifest (SPEC §5)."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED_COLUMNS = ("question", "subject", "choices", "answer")


class DatasetError(Exception):
    """Dataset missing, corrupt or schema-drifted (exit code 4)."""


def load_split(cfg: dict, offline: bool = False, split: str | None = None):
    if offline:
        # SPEC §4 inv.2: --offline forbids network entirely, including the Hub.
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise DatasetError(f"datasets package unavailable: {exc}") from exc

    ds_cfg = cfg["dataset"]
    try:
        ds = load_dataset(
            ds_cfg["name"],
            ds_cfg.get("config") or None,
            split=split or ds_cfg["split"],
            revision=ds_cfg.get("revision"),
            # Public dataset: never send an implicit (possibly expired) token.
            token=ds_cfg.get("token", False),
        )
    except Exception as exc:
        raise DatasetError(f"cannot load {ds_cfg['name']}: {exc}") from exc

    missing = [c for c in REQUIRED_COLUMNS if c not in ds.column_names]
    if missing:
        raise DatasetError(
            f"dataset schema drift: missing columns {missing} (have {ds.column_names})"
        )
    return ds


def subject_index(ds) -> dict[str, list[int]]:
    by_subject: dict[str, list[int]] = defaultdict(list)
    for i, subject in enumerate(ds["subject"]):
        by_subject[subject].append(i)
    return {s: sorted(idx) for s, idx in sorted(by_subject.items())}


def build_sample(ds, k_per_subject: int, seed: int, split: str) -> dict:
    """Equal-per-subject stratified sample; deterministic for a given seed."""
    rng = random.Random(seed)
    items = []
    for subject, indices in subject_index(ds).items():
        take = min(k_per_subject, len(indices))
        chosen = rng.sample(indices, take)
        for row_index in sorted(chosen):
            items.append(
                {
                    "question_id": f"{split}/{subject}/{row_index}",
                    "subject": subject,
                    "row_index": row_index,
                    "gold": "ABCD"[int(ds[row_index]["answer"])],
                }
            )
    payload = [it["question_id"] for it in items]
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "split": split,
        "seed": seed,
        "k_per_subject": k_per_subject,
        "subjects": len({it["subject"] for it in items}),
        "sample_size": len(items),
        "sha256": digest,
        "items": items,
    }


def subject_weights(ds) -> dict[str, float]:
    """Test-split subject shares, for the weighted (publication-comparable-ish) estimate."""
    counts = Counter(ds["subject"])
    total = sum(counts.values())
    return {s: c / total for s, c in counts.items()}


def _fingerprint(ds) -> str | None:
    value = getattr(ds, "_fingerprint", None)
    return str(value) if value else None


def load_or_create_manifest(cfg: dict, ds, path: Path) -> dict:
    fingerprint = _fingerprint(ds)
    if path.exists():
        manifest = json.loads(path.read_text())
        stored = manifest.get("dataset_fingerprint")
        if stored and fingerprint and stored != fingerprint:
            # A moved dataset with the same row indices would pair old gold labels
            # with new questions. Fail fast instead of mixing two datasets (E14).
            raise DatasetError(
                "dataset fingerprint changed since this sample was created "
                f"({stored[:12]} != {fingerprint[:12]}); use a new run directory"
            )
        if not stored and fingerprint:
            manifest["dataset_fingerprint"] = fingerprint
            path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        return manifest
    sample = build_sample(
        ds,
        k_per_subject=int(cfg["sample"]["k_per_subject"]),
        seed=int(cfg["sample"]["seed"]),
        split=cfg["dataset"]["split"],
    )
    sample["dataset_fingerprint"] = fingerprint
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sample, indent=2, sort_keys=True))
    return sample
