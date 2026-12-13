#!/usr/bin/env python3
"""Reproduce the error analysis for a finished run (docs/error_analysis.md).

Reads only artifacts of the run plus the cached MMLU dataset. Writes JSON/CSV to
`analysis/`; nothing here touches runs/, report.pdf or slides.pdf.

    .venv/bin/python scripts/error_analysis.py --run runs/34db4668ffe5
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pega_bench.prompts import LETTERS, build_prompt, extract_letter

MODELS = ("qwen2.5-1.5b-instruct", "smollm2-360m-instruct")
BASELINES = ("random_baseline", "majority_baseline")

# MMLU subject groups, Hendrycks et al. (2021) appendix. Asserted below against the
# dataset, so a typo or a missing subject fails loudly instead of skewing a category.
CATEGORIES = {
    "STEM": [
        "abstract_algebra", "anatomy", "astronomy", "college_biology",
        "college_chemistry", "college_computer_science", "college_mathematics",
        "college_physics", "computer_security", "conceptual_physics",
        "electrical_engineering", "elementary_mathematics", "high_school_biology",
        "high_school_chemistry", "high_school_computer_science",
        "high_school_mathematics", "high_school_physics", "high_school_statistics",
        "machine_learning",
    ],
    "Humanities": [
        "formal_logic", "high_school_european_history", "high_school_us_history",
        "high_school_world_history", "international_law", "jurisprudence",
        "logical_fallacies", "moral_disputes", "moral_scenarios", "philosophy",
        "prehistory", "professional_law", "world_religions",
    ],
    "Social sciences": [
        "econometrics", "high_school_geography", "high_school_government_and_politics",
        "high_school_macroeconomics", "high_school_microeconomics",
        "high_school_psychology", "human_sexuality", "professional_psychology",
        "public_relations", "security_studies", "sociology", "us_foreign_policy",
    ],
    "Other": [
        "business_ethics", "clinical_knowledge", "college_medicine", "global_facts",
        "human_aging", "management", "marketing", "medical_genetics",
        "miscellaneous", "nutrition", "professional_accounting",
        "professional_medicine", "virology",
    ],
}
SUBJECT_TO_CATEGORY = {s: c for c, subjects in CATEGORIES.items() for s in subjects}


def load_run(run_dir: Path):
    preds = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text().splitlines() if line.strip()]
    metrics = json.loads((run_dir / "metrics.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    sample = json.loads((run_dir / "sample_manifest.json").read_text())
    return preds, metrics, manifest, sample


def load_dataset():
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    dev = load_dataset("cais/mmlu", "all", split="dev")
    # question ids look like test/<subject>/<row index in the "all" config>
    rows = {f"test/{row['subject']}/{i}": row for i, row in enumerate(ds)}
    return ds, dev, rows


def chi_square_uniformity(counts: list[int], sims: int = 20000, seed: int = 20261213) -> dict:
    n = sum(counts)
    expected = n / 4
    observed = sum((c - expected) ** 2 / expected for c in counts)
    rng = random.Random(seed)
    hits = 0
    for _ in range(sims):
        draw = [0, 0, 0, 0]
        for _ in range(n):
            draw[rng.randrange(4)] += 1
        stat = sum((c - expected) ** 2 / expected for c in draw)
        hits += stat >= observed
    return {
        "chi2": round(observed, 3),
        "df": 3,
        "n_tested": n,
        "exceedances": hits,
        "monte_carlo_p": round((hits + 1) / (sims + 1), 6),
        "monte_carlo_resolution": round(1 / (sims + 1), 6),
        "sims": sims,
    }


def exact_mcnemar(b: int, c: int) -> str:
    """Two-sided exact binomial test on discordant pairs, computed in log space.

    With 144 discordant pairs the tail underflows a float, so return a readable bound
    instead of a misleading 0.0.
    """
    n = b + c
    if n == 0:
        return "1.0"
    k = min(b, c)
    log_tail = max(
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        for i in range(k + 1)
    )
    terms = sum(
        math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_tail)
        for i in range(k + 1)
    )
    log_p = math.log(2) + log_tail + math.log(terms) - n * math.log(2)
    if log_p < math.log(1e-12):
        return "< 1e-12"
    return f"{math.exp(log_p):.3g}"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(centre - half, 4), round(centre + half, 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/34db4668ffe5")
    ap.add_argument("--out", default="analysis")
    args = ap.parse_args()

    run_dir = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    preds, metrics, manifest, sample = load_run(run_dir)
    ds, dev, dataset_rows = load_dataset()

    by_model: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for p in preds:
        by_model[p["model_key"]][p["question_id"]] = p

    sample_ids = [item["question_id"] for item in sample["items"]]
    assert len(sample_ids) == 285 and len(set(sample_ids)) == 285

    # ---------- 1. predicted-letter distribution / position bias ----------
    distribution = {}
    for key in MODELS + BASELINES:
        rows = by_model[key]
        counts = [sum(1 for r in rows.values() if r["pred"] == L) for L in LETTERS]
        gold = [sum(1 for r in rows.values() if r["gold"] == L) for L in LETTERS]
        top = max(range(4), key=lambda i: counts[i])
        distribution[key] = {
            "n": len(rows),
            "n_with_letter": sum(counts),
            "counts": dict(zip(LETTERS, counts)),
            "share": {L: round(c / len(rows), 4) for L, c in zip(LETTERS, counts)},
            "gold_counts": dict(zip(LETTERS, gold)),
            "most_picked": LETTERS[top],
            "most_picked_share": round(counts[top] / len(rows), 4),
            "max_abs_deviation_pp": round(max(abs(c / len(rows) - 0.25) for c in counts) * 100, 1),
            "accuracy_when_picking": {
                L: round(sum(1 for r in rows.values() if r["pred"] == L and r["pred"] == r["gold"]) / c, 4)
                for L, c in zip(LETTERS, counts) if c
            },
        }
        if key in MODELS:
            distribution[key]["uniformity"] = chi_square_uniformity(counts)
            distribution[key]["wilson_95"] = {L: wilson(c, len(rows)) for L, c in zip(LETTERS, counts)}

    with (out / "prediction_distribution.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "letter", "count", "share", "gold_count"])
        for key, d in distribution.items():
            for L in LETTERS:
                w.writerow([key, L, d["counts"][L], d["share"][L], d["gold_counts"][L]])

    # ---------- 2. subject / category accuracy ----------
    subject_rows = []
    subject_accuracy = {}
    for key in MODELS:
        rows = by_model[key]
        acc = {}
        for subject in sorted({r["subject"] for r in rows.values()}):
            items = [r for r in rows.values() if r["subject"] == subject]
            k = sum(1 for r in items if r["status"] == "ok" and r["pred"] == r["gold"])
            acc[subject] = {"n": len(items), "correct": k, "accuracy": round(k / len(items), 4)}
            subject_rows.append([key, subject, SUBJECT_TO_CATEGORY[subject], len(items), k, round(k / len(items), 4)])
        subject_accuracy[key] = acc
    with (out / "subject_accuracy.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "subject", "category", "n", "correct", "accuracy"])
        w.writerows(subject_rows)

    assert set(SUBJECT_TO_CATEGORY) == set(subject_accuracy[MODELS[0]]), "category map != dataset subjects"

    category_accuracy = {}
    for key in MODELS:
        rows = by_model[key]
        per = {}
        for category, subjects in CATEGORIES.items():
            items = [r for r in rows.values() if SUBJECT_TO_CATEGORY[r["subject"]] == category]
            k = sum(1 for r in items if r["status"] == "ok" and r["pred"] == r["gold"])
            subject_accs = [subject_accuracy[key][s]["accuracy"] for s in subjects]
            per[category] = {
                "n": len(items),
                "correct": k,
                "pooled_accuracy": round(k / len(items), 4),
                "macro_accuracy": round(sum(subject_accs) / len(subject_accs), 4),
                "subjects": len(subjects),
            }
        category_accuracy[key] = per

    # hardest / easiest subjects per model (n=5 each)
    extremes = {}
    for key in MODELS:
        ordered = sorted(subject_accuracy[key].items(), key=lambda kv: (kv[1]["accuracy"], kv[0]))
        extremes[key] = {
            "lowest": [(s, v) for s, v in ordered[:5]],
            "highest": [(s, v) for s, v in ordered[-5:][::-1]],
        }

    # ---------- 3. unparseable inspection ----------
    unparseable = []
    for key in MODELS:
        for qid, r in sorted(by_model[key].items()):
            if r["status"] != "unparseable":
                continue
            row = dataset_rows[qid]
            text = r["raw_output"] or ""
            stripped = text.strip()
            leading = re.match(r"^\(([ABCD])\)", stripped)
            body = re.sub(r"^\([ABCD]\)\s*", "", stripped)
            unparseable.append({
                "model": key,
                "question_id": qid,
                "subject": r["subject"],
                "gold": r["gold"],
                "raw_output": r["raw_output"],
                "raw_len": len(text),
                "parse_reason": r["parse_reason"],
                "letters_seen": sorted(set(re.findall(r"(?<![A-Za-z0-9])([ABCD])(?![A-Za-z0-9])", text))),
                "equals_a_choice": stripped in [c.strip() for c in row["choices"]],
                "leading_label": leading.group(1) if leading else None,
                "complete_choice_match": [
                    L for L, c in zip(LETTERS, row["choices"]) if stripped == c.strip()
                ],
                "prefix_of_choices": [
                    L for L, c in zip(LETTERS, row["choices"]) if body and c.strip().startswith(body)
                ],
                "question_head": row["question"][:160],
                "choices": row["choices"],
            })

    # ---------- 4. pairwise outcome on the same 285 items ----------
    qwen, smol = by_model[MODELS[0]], by_model[MODELS[1]]
    both = only_qwen = only_smol = neither = 0
    for qid in sample_ids:
        q_ok = qwen[qid]["status"] == "ok" and qwen[qid]["pred"] == qwen[qid]["gold"]
        s_ok = smol[qid]["status"] == "ok" and smol[qid]["pred"] == smol[qid]["gold"]
        if q_ok and s_ok:
            both += 1
        elif q_ok:
            only_qwen += 1
        elif s_ok:
            only_smol += 1
        else:
            neither += 1
    agreement = {
        "n": len(sample_ids),
        "both_correct": both,
        "only_qwen": only_qwen,
        "only_smol": only_smol,
        "neither": neither,
        "qwen_accuracy": round((both + only_qwen) / len(sample_ids), 4),
        "smollm_accuracy": round((both + only_smol) / len(sample_ids), 4),
        "discordant": only_qwen + only_smol,
        "mcnemar_exact_p": exact_mcnemar(only_qwen, only_smol),
    }
    with (out / "agreement_2x2.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["both_correct", "only_qwen", "only_smol", "neither"])
        w.writerow([both, only_qwen, only_smol, neither])

    # ---------- 5. majority baseline provenance ----------
    gold_counts = collections.Counter(item["gold"] for item in sample["items"])
    sample_mode = max(sorted(gold_counts), key=lambda k: gold_counts[k])
    dev_counts = collections.Counter(LETTERS[row["answer"]] for row in dev)
    dev_mode = max(sorted(dev_counts), key=lambda k: dev_counts[k])
    majority_meta = (manifest["models"].get("majority_baseline", {}).get("metadata") or {})
    majority = {
        "recorded_letter": majority_meta.get("letter"),
        "sample_gold_counts": dict(gold_counts),
        "sample_mode": sample_mode,
        "dev_gold_counts": dict(dev_counts),
        "dev_mode": dev_mode,
        "sample_mode_equals_recorded": sample_mode == majority_meta.get("letter"),
        "official_accuracy": metrics["models"]["majority_baseline"]["overall_accuracy"],
        "accuracy_if_always_dev_mode": round(sum(1 for x in sample_ids if qwen[x]["gold"] == dev_mode) / len(sample_ids), 4),
        "accuracy_by_letter_on_sample": {
            L: round(sum(1 for x in sample_ids if qwen[x]["gold"] == L) / len(sample_ids), 4) for L in LETTERS
        },
        "source": "pega_bench/adapters/__init__.py:40-47 (letter from sample gold when not configured)",
    }

    # ---------- 6. spot checks: id -> row -> gold -> prompt -> parse ----------
    def first_where(predicate):
        for qid in sample_ids:
            if predicate(qid):
                return qid
        return None

    picks = [
        ("both_correct", first_where(lambda q: qwen[q]["status"] == "ok" and qwen[q]["pred"] == qwen[q]["gold"]
                                     and smol[q]["status"] == "ok" and smol[q]["pred"] == smol[q]["gold"])),
        ("only_qwen", first_where(lambda q: qwen[q]["status"] == "ok" and qwen[q]["pred"] == qwen[q]["gold"]
                                  and not (smol[q]["status"] == "ok" and smol[q]["pred"] == smol[q]["gold"]))),
        ("only_smollm", first_where(lambda q: smol[q]["status"] == "ok" and smol[q]["pred"] == smol[q]["gold"]
                                    and not (qwen[q]["status"] == "ok" and qwen[q]["pred"] == qwen[q]["gold"]))),
        ("neither", first_where(lambda q: not (qwen[q]["status"] == "ok" and qwen[q]["pred"] == qwen[q]["gold"])
                                 and not (smol[q]["status"] == "ok" and smol[q]["pred"] == smol[q]["gold"]))),
        ("qwen_unparseable", first_where(lambda q: qwen[q]["status"] == "unparseable")),
        ("smollm_unparseable", first_where(lambda q: smol[q]["status"] == "unparseable")),
    ]
    spot_checks = []
    spot_assertions = {"qid_matches_row": True, "gold_matches_dataset": True, "prompt_letters_match_choices": True,
                       "parsed_matches_raw": True}
    for label, qid in picks:
        assert qid, f"no item for {label}"
        m = re.fullmatch(r"test/([^/]+)/(\d+)", qid)
        assert m and m.group(1) in SUBJECT_TO_CATEGORY
        row = dataset_rows[qid]
        gold_letter = LETTERS[row["answer"]]
        subject_ok = row["subject"] == m.group(1) == qwen[qid]["subject"]
        gold_ok = gold_letter == qwen[qid]["gold"] == smol[qid]["gold"]
        spot_assertions["qid_matches_row"] &= subject_ok
        spot_assertions["gold_matches_dataset"] &= gold_ok
        prompt = build_prompt({"id": "zs_v1"}, row)
        letters_ok = all(f"({L}) {choice}" in prompt for L, choice in zip(LETTERS, row["choices"]))
        spot_assertions["prompt_letters_match_choices"] &= letters_ok
        for key, r in ((MODELS[0], qwen[qid]), (MODELS[1], smol[qid])):
            letter, _ = extract_letter(r["raw_output"])
            expected = letter if r["status"] in ("ok", "unparseable") else None
            if expected != r["pred"]:
                spot_assertions["parsed_matches_raw"] = False
        spot_checks.append({
            "case": label,
            "question_id": qid,
            "subject": row["subject"],
            "question": row["question"],
            "choices": dict(zip(LETTERS, row["choices"])),
            "gold": gold_letter,
            "gold_index": row["answer"],
            "qwen_raw": qwen[qid]["raw_output"],
            "qwen_pred": qwen[qid]["pred"],
            "qwen_status": qwen[qid]["status"],
            "smollm_raw": smol[qid]["raw_output"],
            "smollm_pred": smol[qid]["pred"],
            "smollm_status": smol[qid]["status"],
            "assertions": {"subject_ok": subject_ok, "gold_ok": gold_ok, "prompt_letters_ok": letters_ok},
        })
    assert all(spot_assertions.values()), spot_assertions

    result = {
        "run_id": metrics["run_id"],
        "sample_size": len(sample_ids),
        "models": list(MODELS),
        "prediction_distribution": distribution,
        "category_accuracy": category_accuracy,
        "subject_extremes": extremes,
        "unparseable": unparseable,
        "agreement": agreement,
        "majority_baseline": majority,
        "spot_checks": spot_checks,
        "spot_assertions": spot_assertions,
        "category_subject_counts": {c: len(s) for c, s in CATEGORIES.items()},
    }
    (out / "error_analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    with (out / "unparseable_cases.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "question_id", "subject", "gold", "raw_output", "parse_reason", "letters_seen"])
        for u in unparseable:
            w.writerow([u["model"], u["question_id"], u["subject"], u["gold"], repr(u["raw_output"]),
                        u["parse_reason"], "".join(u["letters_seen"])])
    print(f"wrote {out}/error_analysis.json and 4 CSVs")
    print("agreement:", agreement)
    print("majority:", majority["recorded_letter"], "== sample mode", majority["sample_mode"],
          "| dev mode", majority["dev_mode"], "| dev-letter accuracy", majority["accuracy_if_always_dev_mode"])
    print("unparseable:", len(unparseable), "spot checks:", len(spot_checks), "assertions:", spot_assertions)


if __name__ == "__main__":
    main()
