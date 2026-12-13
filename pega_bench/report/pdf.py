"""HTML -> PDF via Chrome headless (SPEC §13, docs/env.md §4). No LaTeX required.

`make pdf RUN=...` goes through this module so the report and the slides share one
pipeline and one verification step.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from pega_bench.report import figures, render

CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
)


def find_chrome() -> str | None:
    for candidate in CHROME_CANDIDATES:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def html_to_pdf(chrome: str, html_path: Path, pdf_path: Path, *, slide: bool = False) -> None:
    args = [
        chrome,
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        "--virtual-time-budget=4000",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={pdf_path}",
    ]
    if slide:
        args.append("--print-to-pdf-no-header")
    args.append(html_path.resolve().as_uri())
    result = subprocess.run(args, capture_output=True, text=True, timeout=180)
    if not pdf_path.exists():
        raise SystemExit(
            f"[pdf] Chrome failed for {html_path.name}: {result.stderr[-500:] or result.stdout[-500:]}"
        )


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="pega-bench-pdf")
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)

    run_dir = Path(args.run).resolve()
    summary, manifest = render.load_run(run_dir)

    figures.build_all(run_dir, summary)
    code = render.build_report(run_dir, run_dir / "report.html")
    if code != 0:
        return code

    chrome = find_chrome()
    if not chrome:
        print("[pdf] no Chrome/Chromium found; HTML written, PDF skipped", file=sys.stderr)
        return 4

    # Deliverables live at the repository root so they are easy to hand over.
    root = run_dir.parent.parent
    report_pdf = root / "report.pdf"
    slides_pdf = root / "slides.pdf"

    html_to_pdf(chrome, run_dir / "report.html", report_pdf)
    html_to_pdf(chrome, run_dir / "slides.html", slides_pdf, slide=True)
    print(f"[pdf] {report_pdf} ({report_pdf.stat().st_size // 1024} KB)")
    print(f"[pdf] {slides_pdf} ({slides_pdf.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
