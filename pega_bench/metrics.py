"""Metrics definitions — normative implementation of SPEC §7."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterable

STATUS_OK = "ok"
STATUS_UNPARSEABLE = "unparseable"
STATUS_ERROR = "error"
STATUSES = (STATUS_OK, STATUS_UNPARSEABLE, STATUS_ERROR)

LETTERS = ("A", "B", "C", "D")


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def _latency_stats(
    records: list[dict], key: str = "latency_ms", include_cache_hits: bool = False
) -> dict:
    values = [
        float(r[key])
        for r in records
        if r.get(key) is not None and (include_cache_hits or not r.get("cache_hit"))
    ]
    if not values:
        return {"mean": None, "median": None, "p95": None, "n": 0}
    return {
        "mean": round(sum(values) / len(values), 2),
        "median": round(_percentile(values, 0.5), 2),
        "p95": round(_percentile(values, 0.95), 2),
        "n": len(values),
    }


def _bootstrap_ci(per_subject: dict[str, float], seed: int, iters: int = 1000) -> dict | None:
    """Stratified bootstrap over subjects with equal subject weight (SPEC §7)."""
    subjects = sorted(per_subject)
    if len(subjects) < 2:
        return None
    rng = random.Random(seed)
    values = []
    for _ in range(iters):
        draw = [rng.choice(subjects) for _ in subjects]
        values.append(sum(per_subject[s] for s in draw) / len(draw))
    values.sort()
    return {
        "low": round(values[int(0.025 * iters)], 4),
        "high": round(values[int(0.975 * iters) - 1], 4),
        "iters": iters,
        "method": "stratified_bootstrap_over_subjects",
    }


def summarize_model(
    records: list[dict],
    subject_weights: dict[str, float] | None = None,
    seed: int = 20261213,
    with_ci: bool = True,
) -> dict:
    """Pure function of prediction records (SPEC §4 inv.1)."""
    n_total = len(records)
    counts = {status: 0 for status in STATUSES}
    correct = 0
    per_subject: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    error_types: dict[str, int] = defaultdict(int)
    ties = 0

    for rec in records:
        status = rec.get("status")
        counts[status] = counts.get(status, 0) + 1
        subject = rec.get("subject") or "unknown"
        is_correct = status == STATUS_OK and rec.get("pred") == rec.get("gold")
        correct += int(is_correct)
        per_subject[subject][0] += int(is_correct)
        per_subject[subject][1] += 1
        if status == STATUS_ERROR:
            error_types[rec.get("error_type") or "adapter_error"] += 1
        if rec.get("score_margin") == 0.0:
            ties += 1

    n_ok, n_unp, n_err = counts[STATUS_OK], counts[STATUS_UNPARSEABLE], counts[STATUS_ERROR]
    answered = n_ok + n_unp

    per_subject_acc = {
        subject: (hit / total if total else None)
        for subject, (hit, total) in per_subject.items()
    }
    macro = (
        sum(a for a in per_subject_acc.values() if a is not None) / len(per_subject_acc)
        if per_subject_acc
        else None
    )

    weighted = None
    if subject_weights and per_subject_acc:
        pairs = [
            (subject_weights[s], acc)
            for s, acc in per_subject_acc.items()
            if acc is not None and s in subject_weights
        ]
        weight_sum = sum(w for w, _ in pairs)
        if weight_sum > 0:
            weighted = sum(w * a for w, a in pairs) / weight_sum

    result = {
        "n_total": n_total,
        "n_ok": n_ok,
        "n_unparseable": n_unp,
        "n_error": n_err,
        "n_correct": correct,
        "coverage": round(answered / n_total, 4) if n_total else None,
        "parse_rate": round(n_ok / answered, 4) if answered else None,
        # Synthetic baselines (random/majority) emit a letter directly: no free text to parse.
        "parse_rate_applicable": (
            records[0].get("scoring_mode") not in ("logprob", "synthetic")
            and str(records[0].get("provenance") or "").split(";")[0] not in ("random", "majority")
        )
        if records
        else None,
        "overall_accuracy": round(correct / n_total, 4) if n_total else None,
        "conditional_accuracy": round(correct / n_ok, 4) if n_ok else None,
        "macro_overall_accuracy": round(macro, 4) if macro is not None else None,
        "weighted_accuracy": round(weighted, 4) if weighted is not None else None,
        "error_types": dict(sorted(error_types.items())),
        "tie_count": ties,
        "latency_ms_measured": _latency_stats(records),
        # Includes cache hits replayed from disk, so recomputing metrics never
        # turns recorded cost into nulls (E10).
        "latency_ms_recorded": _latency_stats(records, include_cache_hits=True),
        "latency_ms_total": _latency_stats(records, key="wall_ms"),
        "attempts_mean": round(
            sum(float(r.get("attempts") or 1) for r in records) / n_total, 3
        )
        if n_total
        else None,
        "cache_hit_rate": round(
            sum(1 for r in records if r.get("cache_hit")) / n_total, 4
        )
        if n_total
        else None,
        "per_subject": {s: round(a, 4) for s, a in sorted(per_subject_acc.items()) if a is not None},
    }

    if with_ci and n_total:
        clean = {s: a for s, a in per_subject_acc.items() if a is not None}
        result["ci95_macro"] = _bootstrap_ci(clean, seed=seed)
    else:
        result["ci95_macro"] = None

    return result


def summarize(predictions: Iterable[dict], subject_weights=None, seed=20261213) -> dict:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for rec in predictions:
        by_model[rec["model_key"]].append(rec)
    return {
        "models": {
            model: summarize_model(recs, subject_weights=subject_weights, seed=seed)
            for model, recs in sorted(by_model.items())
        },
        "n_models": len(by_model),
    }


def check_invariant(summary: dict) -> None:
    for model, m in summary["models"].items():
        total = m["n_ok"] + m["n_unparseable"] + m["n_error"]
        if total != m["n_total"]:
            raise AssertionError(
                f"status partition broken for {model}: {total} != {m['n_total']}"
            )
