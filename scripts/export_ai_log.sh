#!/usr/bin/env bash
# Export the AI collaboration evidence chain (SPEC §12.3).
# Deliberately thin: Herdr owns the transcripts, this script only stamps and indexes them.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

TS="$(date -u +%Y%m%dT%H%M%SZ)"
COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo no-git)"
BRANCH="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo no-git)"
OUT="docs/ai_log/raw"
mkdir -p "$OUT" docs/ai_log/reviews

AGENTS="$(herdr agent list 2>/dev/null | python3 -c \
  'import json,sys; print(" ".join(a["name"] for a in json.load(sys.stdin)["result"]["agents"]))' \
  2>/dev/null)"

if [ -z "${AGENTS:-}" ]; then
  echo "[log] no Herdr agents found (run inside a Herdr session) — nothing exported"
  exit 0
fi

for agent in $AGENTS; do
  file="$OUT/${TS}-${agent}.md"
  {
    echo "# AI transcript — ${agent}"
    echo
    echo "- exported_at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "- git_commit: ${COMMIT}"
    echo "- branch: ${BRANCH}"
    echo
    echo '```text'
  } > "$file"
  # An agent that is currently working cannot expose its alternate-screen history;
  # fall back to the visible buffer instead of shipping an empty stub.
  if ! herdr agent read "$agent" --source recent-unwrapped --lines 20000 --format text >> "$file" 2>/dev/null; then
    herdr agent read "$agent" --source visible --lines 20000 --format text >> "$file" 2>/dev/null || \
      echo "(transcript unavailable while the agent is working)" >> "$file"
  fi
  echo '```' >> "$file"
  echo "[log] wrote $file ($(wc -l < "$file" | tr -d ' ') lines)"
  # keep the newest snapshot per agent so the index stays readable
  ls -t "$OUT"/*-"${agent}".md 2>/dev/null | sed -n '2,$p' | while read -r old; do rm -f "$old"; done
done

python3 - "$OUT" <<'PY'
import pathlib, sys, datetime
out = pathlib.Path(sys.argv[1])
raw = sorted(out.glob("*.md"))
reviews = sorted((out.parent / "reviews").glob("*.md"))
lines = [
    "# AI collaboration evidence index",
    "",
    f"Generated: {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
    "",
    "Raw transcripts are stamped with the git commit they were captured at, so each",
    "claim in the report can be traced to a point in history.",
    "",
    "## Reviewer nodes",
    "",
    "| Artifact | File |",
    "|---|---|",
]
lines += [f"| {p.stem} | `docs/ai_log/reviews/{p.name}` |" for p in reviews] or ["| (none yet) | |"]
lines += ["", "## Raw transcript snapshots", "", "| Snapshot | File |", "|---|---|"]
lines += [f"| {p.stem} | `docs/ai_log/raw/{p.name}` |" for p in raw] or ["| (none yet) | |"]
(out.parent / "index.md").write_text("\n".join(lines) + "\n")
print(f"[log] index rebuilt: {len(raw)} snapshots, {len(reviews)} review files")
PY
