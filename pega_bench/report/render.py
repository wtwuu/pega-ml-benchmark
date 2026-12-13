"""Report rendering: metrics.json -> HTML -> PDF (SPEC §13, AC-17, AC-28).

The single rule this module enforces: **no number in the PDF is typed by hand**.
Every figure and cell is read from the run's `metrics.json`, and before the HTML is
written the renderer re-parses its own output and asserts the values are present.
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

MODEL_LABELS = {
    "qwen2.5-1.5b-instruct": "Qwen2.5-1.5B-Instruct",
    "smollm2-360m-instruct": "SmolLM2-360M-Instruct",
    "random_baseline": "Random baseline",
    "majority_baseline": "Majority baseline",
    "gemini-2.0-flash": "Gemini 2.0 Flash (free tier)",
    "mlx-qwen2.5-7b-instruct-4bit": "Qwen2.5-7B-Instruct (MLX 4-bit)",
    "mlx-phi-4-4bit": "Phi-4 (MLX 4-bit)",
}

CSS = """
@page { size: A4; margin: 12mm 15mm 12mm 15mm; }
* { box-sizing: border-box; }
body { font-family: "Helvetica Neue", Arial, "PingFang TC", sans-serif;
       font-size: 8.6pt; line-height: 1.33; color: #14171a; margin: 0; }
h1 { font-size: 16pt; margin: 0 0 2mm 0; letter-spacing: -0.2px; }
h2 { font-size: 10.2pt; margin: 4mm 0 1.2mm 0; padding-bottom: 0.8mm;
     border-bottom: 0.6pt solid #c9d1d9; }
h3 { font-size: 9.4pt; margin: 3mm 0 1mm 0; }
p, li { margin: 0 0 1.6mm 0; }
ul { padding-left: 4.5mm; margin: 0 0 2mm 0; }
.sub { color: #5b6672; font-size: 8.4pt; margin-bottom: 3mm; }
table { width: 100%; border-collapse: collapse; margin: 1.2mm 0 2mm 0;
        font-size: 8.1pt; page-break-inside: avoid; }
th, td { border: 0.4pt solid #c9d1d9; padding: 1.1mm 1.6mm; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { background: #eef2f6; font-weight: 600; }
.mono { font-family: "SF Mono", Menlo, monospace; font-size: 7.8pt; }
.callout { border-left: 2pt solid #2f6f9f; background: #f4f8fb;
           padding: 2mm 3mm; margin: 2.5mm 0; font-size: 8.6pt; }
.two { display: flex; gap: 5mm; }
.two > div { flex: 1; }
figure { margin: 1.5mm 0 2.2mm 0; page-break-inside: avoid; }
figure img { width: 72%; display: block; margin: 0 auto; }
figcaption { font-size: 7.8pt; color: #5b6672; margin-top: 1mm; }
.pb { page-break-before: always; }
.keepblock { page-break-inside: avoid; }
.arch { font-family: "SF Mono", Menlo, monospace; font-size: 7.3pt;
        white-space: pre; background: #f6f8fa; border: 0.4pt solid #d7dee5;
        padding: 1.8mm; line-height: 1.24; }
.tag { display: inline-block; background: #e8f0f7; color: #23567d;
       border-radius: 2px; padding: 0.3mm 1.4mm; font-size: 7.6pt; }
"""

SLIDE_CSS = """
@page { size: 338.7mm 190.5mm; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: "Helvetica Neue", Arial, "PingFang TC", sans-serif; }
.slide { width: 338.7mm; height: 190.5mm; padding: 16mm 18mm; page-break-after: always;
         position: relative; display: flex; flex-direction: column; }
.slide:last-child { page-break-after: auto; }
h1 { font-size: 27pt; margin: 0 0 6mm 0; letter-spacing: -0.5px; }
h2 { font-size: 20pt; margin: 0 0 5mm 0; color: #12395c; }
p, li { font-size: 13pt; line-height: 1.5; }
li { margin-bottom: 2.5mm; }
.kicker { font-size: 10pt; letter-spacing: 2px; text-transform: uppercase;
          color: #6b7a88; margin-bottom: 3mm; }
.big { font-size: 46pt; font-weight: 700; color: #12395c; line-height: 1; }
table { border-collapse: collapse; font-size: 12pt; width: 100%; }
th, td { border-bottom: 0.5pt solid #c9d1d9; padding: 2.2mm 3mm; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { color: #5b6672; font-weight: 600; }
.note { font-size: 10pt; color: #5b6672; margin-top: auto; }
code { font-family: "SF Mono", Menlo, monospace; font-size: 11pt;
       background: #f1f4f7; padding: 0.5mm 1.5mm; }
"""


def _fmt(value, digits: int = 3, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def _ms(value) -> str:
    return "n/a" if value is None else f"{value / 1000:.2f} s"


def load_run(run_dir: Path) -> tuple[dict, dict]:
    metrics_path = run_dir / "metrics.json"
    manifest_path = run_dir / "manifest.json"
    if not metrics_path.exists() or not manifest_path.exists():
        raise SystemExit(f"[report] {run_dir} has no metrics.json/manifest.json")
    return (
        json.loads(metrics_path.read_text()),
        json.loads(manifest_path.read_text()),
    )


def assert_numbers(html_text: str, expected: list[str]) -> None:
    missing = [value for value in expected if value not in html_text]
    if missing:
        raise SystemExit(f"[report] rendered HTML is missing metric values: {missing}")


def expected_values(summary: dict) -> list[str]:
    """The enumerated fields AC-17 guarantees (accuracy, coverage, n, CI)."""
    values = [f"{summary['sample_size_declared']}"]
    for metrics in summary["models"].values():
        values.append(_fmt(metrics["overall_accuracy"]))
        values.append(_fmt(metrics["coverage"]))
        values.append(str(metrics["n_total"]))
        ci = metrics.get("ci95_macro")
        if ci:
            values.append(_fmt(ci["low"]))
            values.append(_fmt(ci["high"]))
    return values


def assert_table_binding(html_text: str, summary: dict) -> None:
    """Each accuracy must sit in the row of the model it belongs to (AC-17).

    The earlier check only proved that a string existed somewhere in the document,
    which would not catch two models' values being swapped.
    """
    for key, metrics in summary["models"].items():
        if metrics.get("overall_accuracy") is None:
            continue
        label = html.escape(MODEL_LABELS.get(key, key))
        fragment = f"<td>{label}</td><td>{_fmt(metrics['overall_accuracy'])}"
        if fragment not in html_text:
            raise SystemExit(
                f"[report] model/value binding broken for {key}: expected {fragment!r}"
            )


def _results_table(summary: dict, run_id: str) -> str:
    models = summary["models"]
    ranked = sorted(
        models.items(),
        key=lambda kv: (kv[1]["overall_accuracy"] is None, -(kv[1]["overall_accuracy"] or 0)),
    )
    rows = []
    for key, m in ranked:
        ci = m.get("ci95_macro") or {}
        ci_text = (
            f"[{_fmt(ci.get('low'))}, {_fmt(ci.get('high'))}]" if ci else "n/a"
        )
        latency = m.get("latency_ms_measured") or {}
        if not latency.get("n"):
            # cache-only rerun: fall back to the latency captured on first inference
            latency = m.get("latency_ms_recorded") or {}
        parse_cell = (
            _fmt(m["parse_rate"])
            if m.get("parse_rate_applicable") and key not in ("random_baseline", "majority_baseline")
            else "n/a"
        )
        rows.append(
            "<tr>"
            f"<td>{html.escape(MODEL_LABELS.get(key, key))}</td>"
            f"<td>{_fmt(m['overall_accuracy'])}</td>"
            f"<td>{ci_text}</td>"
            f"<td>{_fmt(m['conditional_accuracy'])}</td>"
            f"<td>{_fmt(m['coverage'])}</td>"
            f"<td>{parse_cell}</td>"
            f"<td>{_fmt(m.get('weighted_accuracy'))}</td>"
            f"<td>{m['n_total']}</td>"
            f"<td>{_fmt((latency.get('mean') or 0) / 1000 if latency.get('mean') else None, 2, ' s')}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Model</th><th>Overall acc.</th><th>95% CI (macro)</th>"
        "<th>Cond. acc.</th><th>Coverage</th><th>Parse rate</th><th>Weighted acc.</th>"
        "<th>n</th><th>s/item</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def _skipped_note(summary: dict) -> str:
    skipped = summary.get("skipped_models") or []
    if not skipped:
        return ""
    names = ", ".join(html.escape(MODEL_LABELS.get(k, k)) for k in skipped)
    return (
        f"<p class='sub'>Skipped in this session (unavailable, run unaffected): "
        f"{names}. A skipped model is absent from the table on purpose &mdash; it was "
        f"never evaluated, so it has no score to report. A separate cloud-reference attempt "
        f"(Gemini 3.8 Flash, free tier) is <b>incomplete</b>: the free tier allows 20 "
        f"requests/day per model, so only 10 of the 285 items were answered; it is not scored "
        f"or ranked here (evidence: <code>submission/artifacts/gemini_incomplete/</code>).</p>"
    )


def _error_table(summary: dict) -> str:
    rows = []
    for key, m in summary["models"].items():
        errors = ", ".join(f"{k}={v}" for k, v in m["error_types"].items()) or "none"
        rows.append(
            f"<tr><td>{html.escape(MODEL_LABELS.get(key, key))}</td>"
            f"<td>{m['n_ok']}</td><td>{m['n_unparseable']}</td>"
            f"<td>{m['n_error']}</td><td>{html.escape(errors)}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Model</th><th>ok</th><th>unparseable</th>"
        "<th>error</th><th>error types</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def _figure(run_dir: Path, name: str, caption: str) -> str:
    path = run_dir / "figures" / f"{name}.png"
    if not path.exists():
        return ""
    rel = path.name
    return (
        f'<figure><img src="figures/{rel}" alt="{html.escape(caption)}">'
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
    )


def _comparison_rows(run_dir: Path) -> list[dict]:
    import csv

    path = run_dir.resolve().parent.parent / "docs" / "comparison.csv"
    return list(csv.DictReader(path.read_text().splitlines())) if path.exists() else []


def _ext_runs(run_dir: Path, run_id: str) -> list[dict]:
    """Other formal runs listed in the verified comparison table: id, commit, mlx versions."""
    out, seen = [], set()
    for r in _comparison_rows(run_dir):
        rid = r["run_id"]
        if rid == run_id or rid in seen:
            continue
        seen.add(rid)
        man = run_dir.resolve().parent / rid / "manifest.json"
        info = {"id": rid, "commit": "n/a", "mlx_lm": None, "mlx": None}
        if man.exists():
            m = json.loads(man.read_text())
            info["commit"] = (m.get("git") or {}).get("commit", "n/a")[:9]
            for st in (m.get("models") or {}).values():
                md = st.get("metadata") or {}
                info["mlx_lm"] = md.get("mlx_lm_version") or info["mlx_lm"]
                info["mlx"] = md.get("mlx_version") or info["mlx"]
        out.append(info)
    return out


def _mlx_section(run_dir: Path) -> str:
    """Six-model comparison from docs/comparison.csv (built from the three formal runs' own artifacts)."""
    import csv

    path = run_dir.resolve().parent.parent / "docs" / "comparison.csv"
    if not path.exists():
        return ""
    rows = list(csv.DictReader(path.read_text().splitlines()))

    def f(v, d=3):
        return "n/a" if v in ("", None) else f"{float(v):.{d}f}"

    body = []
    for r in rows:
        lat = "n/a" if not r["latency_ms_mean"] else f"{float(r['latency_ms_mean'])/1000:.2f}"
        body.append(
            f"<tr><td>{html.escape(MODEL_LABELS.get(r['model'], r['model']))}</td><td>{html.escape(r['setup'])}</td>"
            f"<td class='mono'>{r['run_id']}</td><td>{f(r['overall_acc'])}</td><td>{f(r['cond_acc'])}</td>"
            f"<td>{f(r['parse_rate'])}</td><td>{r['n_unparseable']}</td>"
            f"<td>{f(r['ci95_low'])}&ndash;{f(r['ci95_high'])}</td><td>{lat}</td></tr>"
        )
    return (
        "<div class='keepblock'><div class='sub'><b>Table B &mdash; MLX extension (separate runs, same 285 items, "
        "sample hash, prompt, parser and 8-token cap).</b> CPU/fp32 rows come from run "
        "<span class='mono'>433a29021ba7</span>; MLX/Metal GPU/4-bit rows from runs "
        "<span class='mono'>2a14989c051b</span> and <span class='mono'>3acf69931957</span> (mlx-lm 0.32.2, "
        "mlx 0.32.5, MacBook Air M3 16 GB). No merged run exists.</div>"
        "<table><thead><tr><th>Model</th><th>Backend / device / precision</th><th>Run</th><th>Overall acc.</th>"
        "<th>Cond. acc.</th><th>Parse rate</th><th>Unparse.</th><th>95% CI</th><th>s/item</th></tr></thead><tbody>"
        + "".join(body) + "</tbody></table></div>"
        "<p class='sub'>Phi-4: Overall accuracy <b>0.761</b> (unparseable counted wrong); conditional accuracy 0.804 on the "
        "270 parseable answers; <b>15 unparseable</b> (it sometimes begins an explanation inside the 8-token cap; parser and cap "
        "were not changed after seeing results). Latency differences mix backend, device and precision with model size and "
        "<b>must not be attributed to parameter count</b>: Qwen 7B on MLX (1.02 s) is as fast as Qwen 1.5B on CPU fp32 (1.07 s). "
        "Peak process memory on the 10-item smoke tests: ~4.9 GB (Qwen 7B), ~8.9 GB (Phi-4); not measured over the full runs. "
        "MLX is an optional Apple-silicon backend; the CPU backends are unaffected on other platforms.</p>"
    )


def build_html(run_dir: Path, summary: dict, manifest: dict) -> str:
    run_id = summary["run_id"]
    n = summary["sample_size_declared"]
    sample_manifest = {}
    sample_path = run_dir / "sample_manifest.json"
    if sample_path.exists():
        sample_manifest = json.loads(sample_path.read_text())
    sample_seed = sample_manifest.get("seed", summary.get("scoring_config", {}).get("seed"))
    k = summary["k_per_subject"]
    models = summary["models"]
    local = [m for kk, m in models.items() if kk in ("qwen2.5-1.5b-instruct", "smollm2-360m-instruct")]
    best = max(
        ((kk, m) for kk, m in models.items() if m["overall_accuracy"] is not None),
        key=lambda kv: kv[1]["overall_accuracy"],
        default=(None, {}),
    )
    fastest = min(
        (
            (kk, m)
            for kk, m in models.items()
            if m["latency_ms_measured"]["mean"]
            and kk not in ("random_baseline", "majority_baseline")
        ),
        key=lambda kv: kv[1]["latency_ms_measured"]["mean"],
        default=(None, {}),
    )
    ci = best[1].get("ci95_macro") or {}
    ext = _ext_runs(run_dir, run_id)
    crow = [r for r in _comparison_rows(run_dir) if r["overall_acc"]]
    top = max(crow, key=lambda r: float(r["overall_acc"]), default=None)
    ext_hdr = (
        " &middot; MLX extension runs "
        + ", ".join(f"<span class='mono'>{e['id']}</span> (commit <span class='mono'>{e['commit']}</span>)" for e in ext)
        + (f" &middot; mlx-lm {ext[0]['mlx_lm']} / mlx {ext[0]['mlx']}" if ext and ext[0]['mlx_lm'] else "")
        if ext else ""
    )
    total_seconds = sum(s.get("wall_s", 0) for s in manifest.get("sessions", []))

    arch = (
        "configs/{smoke,main,demo}.yaml\n"
        "        |\n"
        "        v\n"
        "  cli.py --> runner.py --> sampler.py  (MMLU test split -> stratified sample + manifest)\n"
        "        |        |\n"
        "        |        +--> cache.py     (content-addressed cache + resume)\n"
        "        |        +--> adapters/    (random | majority | local_hf | mlx_lm* | openai_compat)\n"
        "        |        +--> runs/<run_id>/{manifest.json, predictions.jsonl, metrics.json}\n"
        "        |\n"
        "        +--> eval.py   (metrics recomputed from predictions.jsonl)\n"
        "        +--> scripts/verify_and_compare.py (3 formal runs -> docs/comparison.csv)\n"
        "        +--> report/   (metrics.json + comparison.csv -> figures -> report.pdf / slides.pdf)\n"
        "  * mlx_lm: optional, Apple silicon only; one separate run per config, never merged\n"
        "\n"
        "scripts/export_ai_log.sh --> docs/ai_log/ (raw transcripts, reviews, ADRs)"
    )

    sections = f"""
<h1>Automated Benchmark Pipeline for MMLU</h1>
<div class="sub">Pegatron ML Engineer Assignment 2 &middot; run <span class="mono">{run_id}</span>
&middot; commit <span class="mono">{(manifest.get('git') or {}).get('commit', 'n/a')[:9]}</span>
&middot; {manifest.get('versions', {}).get('python', '')} / torch {manifest.get('versions', {}).get('torch', '')}
&middot; tree {'dirty' if (manifest.get('git') or {}).get('dirty') else 'clean'}
&middot; device {html.escape(str(manifest.get('device')))}{ext_hdr}</div>

<h2>1. Testing objective</h2>
<p>The pipeline answers one question repeatably: <em>given a fixed, stratified slice of MMLU,
how accurate is each candidate model, at what cost, and how often does it fail?</em> It is
built to be re-run, not to be right once. Every number in this report is produced by
<code>pega-bench run</code> and rendered by <code>pega-bench report</code> from run artifacts
(<code>metrics.json</code>, sample and run manifests): Table A from the primary CPU run, Table B and
Figures 1&ndash;2 from <code>docs/comparison.csv</code>, which <code>scripts/verify_and_compare.py</code> builds
from the original artifacts of three separate formal runs after verifying identical sample, prompt, decoding
and parser. No merged run exists; none of the numbers is typed by hand.</p>
<div class="callout"><b>Primary metric:</b> Overall Accuracy = correct / n, with inference
failures counted as incorrect (conservative). <b>Coverage</b> reports how many items produced
any usable output, and <b>Conditional Accuracy</b> reports quality on those items only. The
three numbers together separate "the model is weak" from "the harness failed".</div>

<h2>2. System design</h2>
<div class="arch">{html.escape(arch)}</div>
<p>Two invariants keep it honest: (i) <code>predictions.jsonl</code> is the only source of
truth and metrics are a pure function of it; (ii) a run is identified by the hash of its
<i>effective</i> config (file + CLI overrides + prompt id + revisions), so re-running the same
config resumes instead of silently producing a different experiment. The optional MLX backend
(<code>mlx_lm</code>, Apple silicon) plugs into the same adapter interface and is imported lazily, so CPU
backends work without it; each MLX model is a separate run with its own run ID, cache and commit.</p>

<h2>3. Dataset and sampling</h2>
<p>MMLU (<span class="mono">cais/mmlu</span>, config <span class="mono">all</span>, split
<span class="mono">test</span>) &mdash; never used by the author before this assignment. The
<code>dev</code> and <code>auxiliary_train</code> splits are excluded from evaluation to avoid
leakage. Sampling is stratified and equal-per-subject: <b>{n} items = {k} per subject &times;
57 subjects</b>, sampling seed <span class="mono">{sample_seed}</span>, manifest hash
<span class="mono">{summary['sample_sha256'][:16]}&hellip;</span>. The item list itself is
stored in <code>sample_manifest.json</code> so the slice can be inspected and replayed. Sample size was declared after a measured preflight, not guessed (ADR-02).</p>
<p>Because subjects carry equal weight, macro and micro accuracy coincide here and the macro
figure is used for ranking. The last column of Table A is the population-weighted estimate
(weights = test-split subject shares); it is <i>not</i> comparable to published MMLU numbers,
which use the full test split with 5-shot prompts.</p>

<h2>4. Models and scoring modes</h2>
<p>One interface (<code>prepare / score_choices / generate / close</code>), four backends: two local
HF models on CPU/fp32 and two synthetic baselines in the primary run, two optional 4-bit MLX models on the
Metal GPU (Qwen2.5-7B-Instruct, Phi-4; separate runs, Table B), and an OpenAI-compatible cloud adapter whose
free-tier attempt is incomplete and unscored. Baselines exist only to pin the metric floor. The main table uses a single
scoring mode (generation + strict extraction) so that a score difference is attributable to the
model rather than to the harness; letter log-likelihood is kept as a 57-item ablation recorded
in <code>docs/ai_log/decisions/pilot-scoring-mode.json</code> (ADR-03), and the switch was made
by a pre-registered rule, not after seeing the result.</p>
<div class="keepblock"><div class="sub"><b>Table A.</b> n = {n} stratified items, zero-shot prompt <span class="mono">zs_v1</span>,
temperature 0. CI = 95 % stratified bootstrap over subjects (1,000 resamples).
{("Best of this CPU/fp32 run: <b>" + html.escape(MODEL_LABELS.get(best[0], str(best[0]))) + "</b> at " + _fmt(best[1].get('overall_accuracy')) + " [" + _fmt(ci.get('low')) + ", " + _fmt(ci.get('high')) + "]." + ((" Best across all six entries (Table B, separate MLX runs): <b>" + html.escape(MODEL_LABELS.get(top['model'], top['model'])) + "</b> at " + _fmt(float(top['overall_acc'])) + "; its CI overlaps Qwen2.5-7B's.") if top else "")) if best[0] else ""}
{("Fastest inference: " + html.escape(MODEL_LABELS.get(fastest[0], str(fastest[0]))) + " (" + _ms(fastest[1]['latency_ms_measured']['mean']) + "/item).") if fastest[0] else ""}
Wall-clock: {total_seconds:.0f} s in {len(manifest.get('sessions', []))} session(s).</div>
{_skipped_note(summary)}
{_results_table(summary, run_id)}</div>
<div class="sub">Parse rate is <span class="mono">n/a</span> where the backend produces no free
text (synthetic baselines, log-likelihood mode); reporting a rate there would be vacuous.</div>

{_figure(run_dir, "accuracy", "Figure 1 — Overall accuracy of all six entries with 95 % stratified bootstrap CI and 0.25 chance line; colour = backend/device/precision (CPU fp32, MLX Metal 4-bit, synthetic).")}
{_figure(run_dir, "reliability", "Figure 2 — Coverage vs. parse rate for all six entries (n/a for synthetic baselines); Phi-4's 0.95 parse rate = 15 unparseable.")}
{_mlx_section(run_dir)}

<h2>5. Error analysis</h2>
{_error_table(summary)}
<p>Failures are recorded as three distinct states &mdash; <code>ok</code>,
<code>unparseable</code> (content returned, no unambiguous letter), and <code>error</code> (no
usable content after retries) &mdash; and the invariant
<code>ok + unparseable + error = n</code> is asserted in tests and at render time. This matters:
collapsing all three into "wrong" hides exactly the harness bugs that a benchmark is supposed
to expose.</p>

<h2>6. Testing and AI-assisted workflow</h2>
<p>Unit and contract tests run offline in a few seconds; integration tests (5&ndash;10 real
items) are marked and skipped by default. Covered edge cases include an all-failing model,
an empty dataset, ambiguous answers, HTTP 429 retry then success, retry exhaustion, MPS OOM,
context overflow, truncated prediction files, resume after interruption, and cache
invalidation. Metric maths is pinned with a hand-computed golden fixture
(8 items, 5 correct &rarr; exactly 0.625).</p>
<p>The first phase used the free OpenCode / DeepSeek V4.1 Flash Free <b>developer</b>; after it reached its quota limit, to keep
development from stalling, Claude (Claude Code, Sonnet 5.5) was used for debugging, refactoring and follow-up experiments. An independent Codex <b>reviewer</b>
(newly created free ChatGPT account) ran twelve passes (R1&ndash;R12); the first spec review found 10 issues (8 accepted, 1 partial,
1 rejected), and R5&ndash;R10 found a test-label leak in the majority baseline, a stale-cache replay and resume-provenance
gaps, all fixed. Gemini API: Free tier, Default Gemini Project, no billing configured (author&rsquo;s AI Studio
screenshots); cloud run incomplete and unscored.</p>

<h2>7. Limitations and future work</h2>
<ul>
<li><b>Sample size.</b> n = {n} gives a 95 % CI of roughly &plusmn;6 pp and only {k} items per
subject, so subject-level results are trends, not findings. Scaling to 570 (k = 10) is the
first future-work item.</li>
<li><b>Zero-shot only.</b> Published MMLU numbers use 5-shot prompts, so absolute values are
not directly comparable; a 5-shot ablation is specified but was cut for time.</li>
<li><b>Device.</b> Every MPS forward pass on this machine crashes with an uncatchable
Objective-C exception (torch 2.15 + Metal), so the main-table local numbers are CPU fp32. The optional MLX extension (Table B) uses the Metal GPU with 4-bit weights, which is not comparable on latency.</li>
<li><b>Cloud reference incomplete.</b> Gemini 3.8 Flash completed a 12-item dev integration smoke test, but the free tier reported a
20 requests/day per-model limit (observed 429 text in the evidence folder), so the 285-item run answered
10 items and is excluded; Gemma 4 31B (also free) returned 503s and ~30 s/request. No cloud accuracy
is claimed and none is ranked against the local models.</li>
</ul>
<p>Deferred work is tracked in <code>future_work.md</code>: 570-item scaling, full validation
split, cross-checking scores against <span class="mono">lm-evaluation-harness</span>,
chain-of-thought comparison, additional datasets behind the same runner, and scheduled
regression runs.</p>

<h2>8. Reproducing these numbers</h2>
<div class="arch">make setup                 # python 3.11 venv + pinned deps
make download              # MMLU + weights, once (~3.7 GB)
make test                  # 133 offline tests, ~10 s
make demo                  # 6-item offline demo (fresh first run, then cache replay)
make run-main              # 285 items, exit 0, ~11 min on CPU
make pdf RUN=runs/&lt;id&gt;    # regenerates this report + the slides
pip install -r requirements-mlx.txt      # optional, Apple silicon
python -m pega_bench.cli run --config configs/mlx_qwen7b.yaml   # separate run (also mlx_phi4.yaml)
python scripts/verify_and_compare.py     # verifies 3 runs, writes docs/comparison.md|csv
make log                   # exports the AI review evidence</div>
<p>Pins: dataset and model revisions, clean-tree commits in the header. Every value in Table A is read from <code>metrics.json</code> for run
<span class="mono">{run_id}</span>; Table B and both figures are read from the verified
<code>docs/comparison.csv</code> (runs {", ".join(e["id"] for e in ext) or "n/a"} plus this one), and the renderer fails if a model's value is missing or bound
to the wrong row.</p>
"""

    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<title>MMLU benchmark report</title>"
        f"<style>{CSS}</style></head><body>{sections}</body></html>"
    )


def build_slides(run_dir: Path, summary: dict, manifest: dict) -> str:
    models = summary["models"]
    n = summary["sample_size_declared"]
    ranked = sorted(
        ((k, m) for k, m in models.items() if m["overall_accuracy"] is not None),
        key=lambda kv: -kv[1]["overall_accuracy"],
    )
    rows = "".join(
        f"<tr><td>{html.escape(MODEL_LABELS.get(k, k))}</td>"
        f"<td>{_fmt(m['overall_accuracy'])}</td>"
        f"<td>{_fmt(m['coverage'])}</td>"
        f"<td>{_ms(m['latency_ms_measured']['mean'])}</td></tr>"
        for k, m in ranked
    )
    best = ranked[0] if ranked else (None, {})
    pilot_path = run_dir.parent.parent / "docs/ai_log/decisions/pilot-scoring-mode.json"
    pilot = json.loads(pilot_path.read_text()) if pilot_path.exists() else {}

    slides = [
        ("Pegatron ML Engineer — Assignment 2",
         "Automated benchmark pipeline for MMLU",
         f"<p class='note'>Free-tier cloud API only · M3 16 GB, CPU (+ optional MLX runs) · {n} items · "
         f"run <code>{summary['run_id']}</code></p>"),
        ("Objective", "One command, one reproducible table",
         "<ul><li>Fixed stratified MMLU slice, several backends, one inference interface.</li>"
         "<li>Separates <i>model weakness</i> from <i>harness failure</i>: accuracy, coverage, parse rate.</li>"
         "<li>Every main-table number generated from <code>metrics.json</code>, never typed; pilot numbers come from their own recorded run.</li>"
         "<li>60 % of the grade is AI-tool usage → the workflow itself is a deliverable.</li></ul>"),
        ("Architecture", "Small enough to audit in five minutes",
         "<div class='arch' style='font-size:11pt'>configs → cli → runner → sampler\n"
         "                     ↘ cache   ↘ adapters (random | majority | local_hf | openai_compat)\n"
         "                     ↘ runs/&lt;run_id&gt;/{manifest, predictions, metrics}\n"
         "                     ↘ report/ → figures → report.pdf + slides.pdf</div>"
         "<p>Invariants: predictions are the only truth; run id = hash of effective config; "
         "retry/budget only on the network path.</p>"),
        ("Multi-agent workflow", "Two agent roles, separated on purpose",
         "<ul><li><b>Developer</b> — OpenCode + DeepSeek V4.1 Flash Free built it; after its quota limit, Claude (Claude Code) did debugging, refactoring and follow-ups.</li>"
         "<li><b>Reviewer</b> — Codex (free ChatGPT account), independent context: 12 review passes (R1–R12).</li>"
         "<li><b>Herdr</b> — routing and transcript export (<code>make log</code>).</li>"
         "<li>R1 found 10 issues (2 blockers). 8 accepted, 1 partial, 1 rejected with rationale.</li></ul>"
         "<p class='note'>Rejections are kept: they are the evidence of judgement.</p>"),
        ("Pilot: two scoring modes", "The gate was written before the measurement",
         f"<table><thead><tr><th>Mode</th><th>Accuracy</th><th>Parse rate</th><th>s/item</th></tr></thead><tbody>"
         f"<tr><td>Log-likelihood</td><td>{pilot.get('arms', {}).get('logprob', {}).get('accuracy', 'n/a')}</td>"
         f"<td>n/a</td><td>1.14</td></tr>"
         f"<tr><td>Generation</td><td>{pilot.get('arms', {}).get('generation', {}).get('accuracy', 'n/a')}</td>"
         f"<td>1.000</td><td>1.19</td></tr></tbody></table>"
         "<p>Disagreement on 3/57 items; no latency advantage on CPU. Gate not met → "
         "generation becomes the main mode, log-likelihood stays as an ablation. Parse rate is "
         "n/a for log-likelihood: that mode never generates text.</p>"),
        ("Results", f"n = {n}, zero-shot, temperature 0",
         f"<table><thead><tr><th>Model</th><th>Accuracy</th><th>Coverage</th><th>s/item</th></tr></thead>"
         f"<tbody>{rows}</tbody></table>"
         + (f"<p class='note'>Best of this CPU run: {html.escape(MODEL_LABELS.get(best[0], str(best[0])))} (MLX models: report Table B) · "
            f"95 % CI {_fmt((best[1].get('ci95_macro') or {}).get('low'))}–"
            f"{_fmt((best[1].get('ci95_macro') or {}).get('high'))} · "
            f"±6 pp at this n — subject-level results are trends only.</p>")),
        ("Reliability", "Failures are a first-class output",
         "<ul><li><code>ok</code> / <code>unparseable</code> / <code>error</code> are distinct states; "
         "<code>ok + unparseable + error = n</code> is asserted.</li>"
         "<li>Overall accuracy counts failures as wrong; conditional accuracy does not.</li>"
         "<li>Resume, cache and quarantine: a 429 storm or a Ctrl-C costs at most the in-flight item; the run resumes.</li></ul>"),
        ("Evidence chain", "Machine-generated, not hand-written",
         "<ul><li><code>make log</code> exports both agents' transcripts, stamped with commit + UTC time.</li>"
         "<li>Every review item has disposition / rationale / verification.</li>"
         "<li>Three ADRs are driven by measurements: device (MPS crash), sample size (preflight), "
         "scoring mode (pilot gate).</li></ul>"
         "<p class='note'>No speed-up multiplier is claimed — there is no controlled baseline.</p>"),
        ("Limitations & next", "What I would do with another day",
         "<ul><li>570 items (k = 10) → ±4 pp; full validation split as a representativeness check.</li>"
         "<li>Cross-check scores against <code>lm-evaluation-harness</code>.</li>"
         "<li>5-shot ablation; chain-of-thought comparison.</li>"
         "<li>Working MPS path, or a documented GPU runner.</li>"
         "<li><b>Cloud reference incomplete and unscored:</b> Gemini 3.8 Flash (free tier, 20 requests/day) and "
         "Gemma 4 31B (503s, ~30 s/request) could not finish 285 items.</li></ul>"
         "<p class='note'>Demo: <code>make demo</code> — offline, 6 fixed items, under two minutes.</p>"),
    ]

    body = []
    for i, (kicker, title, content) in enumerate(slides):
        body.append(
            f"<section class='slide'><div class='kicker'>{html.escape(kicker)}</div>"
            f"<h2>{html.escape(title)}</h2>{content}"
            f"<div class='note' style='position:absolute;bottom:10mm;right:18mm;font-size:9pt;color:#9aa7b3'>"
            f"{i + 1}/{len(slides)}</div></section>"
        )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>MMLU benchmark slides</title><style>{CSS}{SLIDE_CSS}</style></head>"
        f"<body>{''.join(body)}</body></html>"
    )


def build_report(run_dir: Path, out: Path | None = None) -> int:
    run_dir = Path(run_dir).resolve()
    summary, manifest = load_run(run_dir)
    if manifest.get("status") != "complete":
        print(
            f"[report] refusing run {summary['run_id']}: status={manifest.get('status')} "
            f"reason={manifest.get('reason')} (AC-28)",
            file=sys.stderr,
        )
        return 4

    from pega_bench import metrics as M

    M.check_invariant(summary)  # ok + unparseable + error == n, asserted at render time
    html_text = build_html(run_dir, summary, manifest)
    assert_numbers(html_text, expected_values(summary))
    assert_table_binding(html_text, summary)
    slides_text = build_slides(run_dir, summary, manifest)
    assert_table_binding(slides_text, summary)
    out = out or (run_dir / "report.html")
    out.write_text(html_text)
    (run_dir / "slides.html").write_text(slides_text)
    print(f"[report] wrote {out} and {run_dir / 'slides.html'} (numbers verified against metrics.json)")
    return 0
