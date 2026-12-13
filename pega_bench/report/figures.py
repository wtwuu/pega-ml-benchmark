"""Figures generated from metrics.json (SPEC §13). No figure is drawn by hand."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display server on this machine

import matplotlib.pyplot as plt  # noqa: E402

LABELS = {
    "qwen2.5-1.5b-instruct": "Qwen2.5-1.5B",
    "smollm2-360m-instruct": "SmolLM2-360M",
    "random_baseline": "Random",
    "majority_baseline": "Majority",
    "gemini-2.0-flash": "Gemini 2.0 Flash",
    "mlx-qwen2.5-7b-instruct-4bit": "Qwen2.5-7B",
    "mlx-phi-4-4bit": "Phi-4",
}
SETUP_COLOR = {"cpu": "#2f6f9f", "mlx": "#d9822b", "synthetic": "#9aa7b3"}
SHORT_SETUP = {"cpu": "CPU fp32", "mlx": "MLX 4-bit", "synthetic": "synthetic"}
SETUP_NAME = {
    "cpu": "CPU / fp32 (transformers)",
    "mlx": "MLX / Metal GPU / 4-bit",
    "synthetic": "synthetic baseline",
}


def _kind(key: str, m: dict) -> str:
    setup = (m.get("setup") or "").lower()
    if key in ("random_baseline", "majority_baseline") or setup.startswith("synthetic"):
        return "synthetic"
    if key.startswith("mlx-") or setup.startswith("mlx"):
        return "mlx"
    return "cpu"


def _legend(ax, kinds, loc="lower right"):
    from matplotlib.patches import Patch

    handles = [Patch(color=SETUP_COLOR[k], label=SETUP_NAME[k]) for k in ("cpu", "mlx", "synthetic") if k in kinds]
    ax.legend(handles=handles, frameon=False, fontsize=6.5, loc=loc)


def summary_from_comparison(csv_path: Path) -> dict:
    """Unified six-model summary built from docs/comparison.csv (itself generated from the three formal runs)."""
    import csv

    def num(v):
        return None if v in ("", None) else float(v)

    models = {}
    for r in csv.DictReader(csv_path.read_text().splitlines()):
        applicable = r["parse_rate"] not in ("", None)
        models[r["model"]] = {
            "setup": r["setup"],
            "overall_accuracy": num(r["overall_acc"]),
            "ci95_macro": {"low": num(r["ci95_low"]), "high": num(r["ci95_high"])},
            "coverage": num(r["coverage"]),
            "parse_rate": num(r["parse_rate"]),
            "parse_rate_applicable": applicable,
            "latency_ms_measured": {"mean": num(r["latency_ms_mean"])},
        }
    return {"models": models}
SERIES = "#2f6f9f"
MUTED = "#9aa7b3"
GRID = "#dde3e9"


def _short(key: str) -> str:
    return LABELS.get(key, key)


def _style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors="#5b6672", labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def accuracy_figure(summary: dict, path: Path) -> None:
    models = [
        (k, m)
        for k, m in summary["models"].items()
        if m["overall_accuracy"] is not None
    ]
    models.sort(key=lambda kv: kv[1]["overall_accuracy"])
    names = [_short(k) for k, _ in models]
    values = [m["overall_accuracy"] for _, m in models]
    lows = [m["overall_accuracy"] - (m.get("ci95_macro") or {}).get("low", m["overall_accuracy"]) for _, m in models]
    highs = [(m.get("ci95_macro") or {}).get("high", m["overall_accuracy"]) - m["overall_accuracy"] for _, m in models]

    fig, ax = plt.subplots(figsize=(6.4, 2.4), dpi=200)
    _style(ax)
    kinds = [_kind(k, m) for k, m in models]
    ax.barh(names, values, color=[SETUP_COLOR[k] for k in kinds], height=0.55)
    ax.errorbar(values, names, xerr=[lows, highs], fmt="none", ecolor="#12395c", capsize=3, linewidth=1)
    for i, value in enumerate(values):
        label_x = value + highs[i] + 0.02
        ax.text(label_x, i, f"{value:.3f}", va="center", fontsize=8, color="#14171a")
    ax.axvline(0.25, color=MUTED, linestyle="--", linewidth=0.8)
    ax.text(0.262, len(values) - 0.42, "chance = 0.25", fontsize=7, color=MUTED, va="top")
    ax.set_ylim(-0.6, len(values) - 0.35)
    _legend(ax, set(kinds), loc="lower right")
    ax.set_xlim(0, min(1.0, max(values) + 0.16))
    ax.set_xlabel("Overall accuracy (failures counted as incorrect)", fontsize=8, color="#5b6672")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def reliability_figure(summary: dict, path: Path) -> None:
    models = [m for m in summary["models"].values() if m["coverage"] is not None]
    if not models:
        return
    fig, ax = plt.subplots(figsize=(6.4, 2.1), dpi=200)
    _style(ax)
    pairs = [
        (_short(k), m)
        for k, m in summary["models"].items()
        if m["coverage"] is not None
    ]
    names = [f"{name}\n({SHORT_SETUP[_kind(k, m)]})"
             for (name, m), k in zip(pairs, [k for k, mm in summary["models"].items() if mm["coverage"] is not None])]
    coverage = [m["coverage"] for _, m in pairs]
    applicable = [
        bool(m.get("parse_rate_applicable")) and k not in ("random_baseline", "majority_baseline")
        for k, m in summary["models"].items()
        if m["coverage"] is not None
    ]
    parse = [
        (m["parse_rate"] if m["parse_rate"] is not None else 0.0) if ok else 0.0
        for (_, m), ok in zip(pairs, applicable)
    ]
    x = range(len(names))
    width = 0.38
    ax.bar([i - width / 2 for i in x], coverage, width, label="coverage", color=SERIES)
    ax.bar([i + width / 2 for i in x], parse, width, label="parse rate", color="#7fb2d6")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=6.5)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2)
    for i, (c, p, ok) in enumerate(zip(coverage, parse, applicable)):
        ax.text(i - width / 2, c + 0.02, f"{c:.2f}", ha="center", fontsize=7)
        if ok:
            ax.text(i + width / 2, p + 0.02, f"{p:.2f}", ha="center", fontsize=7)
        else:  # synthetic / logprob: no free text, so no parse rate to report
            ax.text(i + width / 2, 0.03, "n/a", ha="center", fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def tradeoff_figure(summary: dict, path: Path) -> None:
    """LLMs only (synthetic baselines have no inference cost). Backend/device/precision differ across
    colours, so points are NOT a like-for-like size/latency comparison."""
    pts = [
        (k, _short(k), m["latency_ms_measured"]["mean"] / 1000, m["overall_accuracy"], _kind(k, m))
        for k, m in summary["models"].items()
        if _kind(k, m) != "synthetic" and m["latency_ms_measured"]["mean"] and m["overall_accuracy"] is not None
    ]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6.4, 2.15), dpi=200)
    _style(ax)
    for _, name, seconds, acc, kind in pts:
        ax.scatter(seconds, acc, s=46, color=SETUP_COLOR[kind], marker="o" if kind == "cpu" else "s", zorder=3)
        ax.annotate(f"{name}  {seconds:.2f}s · {acc:.3f}", (seconds, acc), textcoords="offset points",
                    xytext=(7, -3), fontsize=7, color="#14171a")
    _legend(ax, {p[4] for p in pts}, loc="lower right")
    ax.set_xlabel("measured latency per item (s, cache misses only) \u2014 different backend/device/precision per colour",
                  fontsize=7, color="#5b6672")
    ax.set_ylabel("overall accuracy", fontsize=8, color="#5b6672")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, max(p[2] for p in pts) * 1.6)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def build_all(run_dir: Path, summary: dict) -> list[str]:
    figs = run_dir / "figures"
    made = []
    csv_path = run_dir.resolve().parent.parent / "docs" / "comparison.csv"
    if csv_path.exists():  # six-model view from the verified comparison table (three formal runs)
        summary = summary_from_comparison(csv_path)
    for name, fn in (
        ("accuracy", accuracy_figure),
        ("reliability", reliability_figure),
        ("tradeoff", tradeoff_figure),
    ):
        target = figs / f"{name}.png"
        try:
            fn(summary, target)
            made.append(str(target))
        except Exception as exc:  # a missing figure must not block the PDF
            print(f"[figures] skipped {name}: {exc}")
    return made
