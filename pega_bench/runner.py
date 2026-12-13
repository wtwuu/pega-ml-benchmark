"""Run orchestration: preflight, resume, inference, finalisation (SPEC §4, §8, §9)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from pega_bench import metrics as M
from pega_bench.adapters import build_adapter
from pega_bench.adapters.base import AdapterAborted, AdapterError, AdapterUnavailable
from pega_bench.cache import ResponseCache, cache_key
from pega_bench.config import (
    ConfigError,
    compute_run_id,
    effective_config_sha256,
    snapshot_versions,
)
from pega_bench.prompts import LETTERS, build_prompt, choose_from_scores, extract_letter
from pega_bench.sampler import (
    DatasetError,
    load_or_create_manifest,
    load_split,
    subject_weights,
)

EXIT_OK = 0
EXIT_EMPTY_DATASET = 2
EXIT_NO_USABLE = 3
EXIT_CONFIG = 4

RETRYABLE_ON_RESUME = ("budget_exhausted",)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_info() -> dict:
    def run(*args):
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, check=False
            ).stdout.strip()
        except OSError:  # pragma: no cover
            return ""

    commit = run("rev-parse", "HEAD")
    dirty = bool(run("status", "--porcelain"))
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    return {"commit": commit, "dirty": dirty, "branch": branch}


def _atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    os.replace(tmp, path)


def read_predictions(
    path: Path, repair: bool = True
) -> tuple[dict[tuple[str, str], dict], list[str]]:
    """Last-wins dedupe + quarantine of malformed/truncated trailing lines.

    `repair=False` parses only: it never touches the file (used by resume validation).
    """
    records: dict[tuple[str, str], dict] = {}
    warnings: list[str] = []
    if not path.exists():
        return records, warnings

    bad_lines: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records[(rec["model_key"], rec["question_id"])] = rec
            except (json.JSONDecodeError, KeyError) as exc:
                bad_lines.append(line)
                warnings.append(f"line {lineno} quarantined: {exc}")

    if bad_lines and repair:
        # Quarantine the bytes *and* rewrite the file without them. Appending to a
        # file whose last line is a truncated fragment would splice the next JSON
        # onto that fragment and silently lose a prediction on the next read (E13).
        bad_path = path.with_suffix(path.suffix + ".bad")
        with bad_path.open("a", encoding="utf-8") as fh:
            for line in bad_lines:
                fh.write(line + "\n")
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in records.values():
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    return records, warnings


class Runner:
    def __init__(
        self,
        cfg: dict,
        root: Path | None = None,
        dataset=None,
        sample: dict | None = None,
        adapter_factory=None,
    ):
        """`dataset` / `sample` / `adapter_factory` exist so failure paths are testable
        without network access or multi-GB weights (E1, E2, AC-07, AC-08)."""
        self.cfg = cfg
        self._dataset = dataset
        self._sample = sample
        self._adapter_factory = adapter_factory
        self.root = Path(root) if root else Path.cwd()
        self.run_id = compute_run_id(cfg)
        self.run_dir = self.root / cfg["paths"]["runs"] / self.run_id
        self.cache = ResponseCache(self.root / cfg["paths"]["cache"])
        self.dataset = dataset
        self.sample: dict = sample or {}
        self.dev_label_counts: dict | None = None
        self.weights: dict[str, float] = {}
        self.warnings: list[str] = []
        self.model_status: dict[str, dict] = {}

    # ---------------------------------------------------------------- preflight
    def preflight(self) -> None:
        offline = bool(self.cfg["runtime"].get("offline"))
        if self.dataset is None:
            self.dataset = load_split(self.cfg, offline=offline)
        self.weights = subject_weights(self.dataset)

        needs_dev = any(
            m.get("backend") == "majority" and not m.get("letter")
            for m in self.cfg["models"]
        )
        if needs_dev:
            dev = load_split(self.cfg, offline=offline, split="dev")
            counts = {L: 0 for L in LETTERS}
            for answer in dev["answer"]:
                if isinstance(answer, bool) or not isinstance(answer, int) \
                        or answer not in range(len(LETTERS)):
                    raise DatasetError(f"dev split has an invalid answer index: {answer!r}")
                counts[LETTERS[answer]] += 1
            if not sum(counts.values()):
                raise DatasetError(
                    "dev split is empty: refusing to pick a majority letter without dev labels"
                )
            self.dev_label_counts = counts

        # Read-only provenance check precedes every write, including the sample manifest's
        # fingerprint back-fill, so a refused resume leaves the run directory untouched.
        self._check_resume_provenance()
        if not self.sample:
            self.sample = load_or_create_manifest(
                self.cfg, self.dataset, self.run_dir / "sample_manifest.json"
            )

        limit = self.cfg["runtime"].get("limit")
        if limit:
            self.sample = dict(self.sample)
            truncated = self.sample["items"][: int(limit)]
            self.sample["items"] = truncated
            self.sample["sample_size_full"] = self.sample.get("sample_size")
            self.sample["sample_size"] = len(truncated)

    # ---------------------------------------------------------------- main loop
    def run(self) -> dict:
        started = utc_now()
        t0 = time.time()
        pred_path = self.run_dir / "predictions.jsonl"
        self._check_resume_provenance()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(self.run_dir / "config.resolved.json", self.cfg)
        self._open_session(started)

        n_total = len(self.sample["items"])
        if self.cfg["runtime"].get("force"):
            # --force: discard prior predictions for this run and start clean.
            pred_path.write_text("")
        existing, warnings = read_predictions(pred_path)
        self.warnings.extend(warnings)

        if n_total == 0:
            return self._finalise(
                existing, started, t0, exit_code=EXIT_EMPTY_DATASET, reason="EMPTY_DATASET"
            )

        skipped_models = []
        for spec in self.cfg["models"]:
            key = spec["key"]
            pending = self._pending_items(key, existing)
            if not pending:  # everything already answered: do not even load weights
                self.model_status[key] = {"status": "cached", "pending": 0}
                continue
            try:
                adapter = (
                    self._adapter_factory(spec, self.cfg, self.sample)
                    if self._adapter_factory
                    else build_adapter(
                        spec, self.cfg, self.sample,
                        dev_label_counts=self.dev_label_counts,
                    )
                )
                adapter.prepare()
            except AdapterUnavailable as exc:
                if exc.fatal:  # corrupt/missing local weights => preflight failure (E14)
                    self.model_status[key] = {"status": "failed", "reason": str(exc)}
                    return self._finalise(
                        existing, started, t0, exit_code=EXIT_CONFIG,
                        reason="MODEL_UNAVAILABLE",
                    )
                self.model_status[key] = {"status": "skipped", "reason": str(exc)}
                skipped_models.append(key)
                continue
            except Exception as exc:  # a bad model must not kill the other models
                self.model_status[key] = {"status": "failed", "reason": str(exc)}
                skipped_models.append(key)
                continue
            self.model_status[key] = {
                "status": "prepared",
                "metadata": adapter.record_metadata(),
            }
            try:
                self._run_model(adapter, existing, pred_path)
            finally:
                adapter.close()

        summary_appendix = {"skipped_models": skipped_models}
        return self._finalise(
            existing,
            started,
            t0,
            exit_code=EXIT_OK,
            reason=None,
            appendix=summary_appendix,
        )

    def _pending_items(self, model_key: str, existing: dict) -> list[dict]:
        retry_errors = bool(self.cfg["runtime"].get("retry_errors"))
        pending = []
        for item in self.sample["items"]:
            prior = existing.get((model_key, item["question_id"]))
            if prior is None:
                pending.append(item)
                continue
            retryable = prior.get("status") != M.STATUS_OK and (
                retry_errors or prior.get("error_type") in RETRYABLE_ON_RESUME
            )
            if retryable:
                pending.append(item)
        return pending

    def _run_model(self, adapter, existing: dict, pred_path: Path) -> None:
        items = self.sample["items"]
        retry_errors = bool(self.cfg["runtime"].get("retry_errors"))
        budget_hit = False

        for position, item in enumerate(items):
            key = (adapter.key, item["question_id"])
            prior = existing.get(key)
            if prior is not None:
                retryable = prior.get("status") != M.STATUS_OK and (
                    retry_errors
                    or prior.get("error_type") in RETRYABLE_ON_RESUME
                )
                if not retryable:
                    continue

            if budget_hit:
                self._append(pred_path, existing, self._record(
                    adapter, item, status=M.STATUS_ERROR,
                    error_type="budget_exhausted", raw=None,
                ))
                continue

            try:
                record = self._infer(adapter, item)
            except AdapterAborted as exc:
                self.model_status[adapter.key] = {
                    "status": "aborted", "reason": str(exc),
                    "metadata": adapter.record_metadata(),
                }
                for rest in items[position:]:
                    if (adapter.key, rest["question_id"]) in existing:
                        continue
                    self._append(pred_path, existing, self._record(
                        adapter, rest, status=M.STATUS_ERROR,
                        error_type="adapter_error", note="oom_aborted",
                    ))
                return
            except AdapterError as exc:
                record = self._record(
                    adapter, item, status=M.STATUS_ERROR, error_type=exc.error_type,
                    raw=None, attempts=None,
                )
                if exc.error_type == "budget_exhausted":
                    budget_hit = True
            except Exception as exc:  # never let one item kill the run
                record = self._record(
                    adapter, item, status=M.STATUS_ERROR, error_type="adapter_error",
                    raw=None, note=str(exc),
                )
            self._append(pred_path, existing, record)

    def _open_session(self, started: str) -> None:
        """Append a session record before any work, so an interrupted run is auditable."""
        path = self.run_dir / "manifest.json"
        manifest = json.loads(path.read_text()) if path.exists() else {}
        manifest.setdefault("sessions", [])
        manifest.setdefault("created_at", started)
        manifest["run_id"] = self.run_id
        manifest["sessions"].append(
            {"started_at": started, "status": "running", "git": git_info()}
        )
        _atomic_write_json(path, manifest)

    # ---------------------------------------------------------------- inference
    def _infer(self, adapter, item: dict) -> dict:
        row = self.dataset[item["row_index"]]
        prompt = build_prompt(self.cfg["prompt"], {
            "question": row["question"],
            "choices": list(row["choices"]),
            "subject": item["subject"],
        })
        decoding = self.cfg["decoding"]
        mode = adapter.effective_mode()
        meta = adapter.metadata
        key = cache_key(
            model_key=adapter.key,
            model_revision=meta.get("resolved_revision")
            or meta.get("requested_revision")
            # Synthetic baselines have no revision: their identity is the chosen letter and
            # its provenance, otherwise a changed letter would silently replay stale cache.
            or (
                f"letter={meta['selected_letter']};split={meta.get('source_split')}"
                if meta.get("selected_letter")
                else None
            ),
            scoring_mode=mode,
            prompt_id=self.cfg["prompt"]["id"],
            chat_template_id=meta.get("chat_template_id"),
            prompt=prompt,
            decoding=decoding,
            max_tokens=int(getattr(adapter, "max_tokens", None) or decoding.get("max_tokens", 8)),
        )
        max_tokens = int(getattr(adapter, "max_tokens", None) or decoding.get("max_tokens", 8))

        cached = self.cache.get(mode, key)
        if cached is not None:
            started = time.time()
            record = self._from_payload(adapter, item, cached)
            # Keep the originally measured latency so recomputed metrics are stable
            # (E10); `cache_hit` keeps it out of the measured-latency aggregate.
            record.update(cache_hit=True, latency_ms=cached.get("latency_ms"),
                          wall_ms=round((time.time() - started) * 1000, 2))
            return record

        started = time.time()
        if mode == "logprob":
            result = adapter.score_choices(prompt, list(LETTERS))
            if result is not None:
                payload = {
                    "kind": "score",
                    # full precision: rounding before argmax can turn a close call
                    # into a tie, and the tie rule then picks the wrong letter (E4/AC-05)
                    "scores": list(result.scores),
                    "margin": result.margin,
                    "tokens_in": result.tokens_in,
                }
            else:  # capability advertised but not delivered -> generation
                gen = adapter.generate(prompt, max_tokens)
                payload = {"kind": "gen", "text": gen.text,
                           "tokens_in": gen.tokens_in, "tokens_out": gen.tokens_out,
                           "tokens_thinking": gen.tokens_thinking,
                           "model_version": gen.model_version}
        else:
            gen = adapter.generate(prompt, max_tokens)
            payload = {"kind": "gen", "text": gen.text,
                       "tokens_in": gen.tokens_in, "tokens_out": gen.tokens_out,
                           "tokens_thinking": gen.tokens_thinking,
                           "model_version": gen.model_version}

        payload["latency_ms"] = round((time.time() - started) * 1000, 2)
        self.cache.set(mode, key, payload)
        elapsed = payload["latency_ms"]
        record = self._from_payload(adapter, item, payload)
        record.update(cache_hit=False, latency_ms=elapsed, wall_ms=elapsed,
                      attempts=int(getattr(adapter, "last_attempts", 1) or 1))
        return record

    def _from_payload(self, adapter, item: dict, payload: dict) -> dict:
        if payload["kind"] == "score":
            pred, computed_margin = choose_from_scores(payload["scores"])
            status, reason, raw = M.STATUS_OK, "argmax", None
            margin = payload.get("margin", computed_margin)
        else:
            raw = payload.get("text") or ""
            pred, reason = extract_letter(raw)
            if pred is None:
                status = (
                    M.STATUS_ERROR if reason == "empty_response" else M.STATUS_UNPARSEABLE
                )
            else:
                status = M.STATUS_OK
            margin = None

        used_mode = "logprob" if payload["kind"] == "score" else "generate"
        return {
            "model_key": adapter.key,
            "question_id": item["question_id"],
            "subject": item["subject"],
            "gold": item["gold"],
            "pred": pred,
            "status": status,
            "scoring_mode": used_mode,
            "raw_output": raw,
            "latency_ms": None,
            "wall_ms": None,
            "tokens_in": payload.get("tokens_in", 0),
            "tokens_out": payload.get("tokens_out", 0),
            "tokens_thinking": payload.get("tokens_thinking", 0),
            "model_version": payload.get("model_version"),
            "attempts": int(getattr(adapter, "last_attempts", 1) or 1),
            "cache_hit": False,
            "score_margin": margin,
            "fallback_reason": adapter.metadata.get("fallback_reason"),
            "error_type": (
                "empty_response" if status == M.STATUS_ERROR and reason == "empty_response"
                else None
            ),
            "parse_reason": reason,
            "ts": utc_now(),
        }

    def _record(self, adapter, item, *, status, error_type=None, raw=None,
                attempts=None, note=None) -> dict:
        return {
            "model_key": adapter.key,
            "question_id": item["question_id"],
            "subject": item["subject"],
            "gold": item["gold"],
            "pred": None,
            "status": status,
            "scoring_mode": adapter.scoring_mode,
            "raw_output": raw,
            "latency_ms": None,
            "wall_ms": None,
            "tokens_in": 0,
            "tokens_out": 0,
            "attempts": attempts or int(getattr(adapter, "last_attempts", 1) or 1),
            "cache_hit": False,
            "score_margin": None,
            "fallback_reason": adapter.metadata.get("fallback_reason"),
            "error_type": error_type,
            "parse_reason": note or error_type,
            "ts": utc_now(),
        }

    def _model_identity(self, spec: dict) -> str | None:
        """What a model's predictions depend on, derived from config (+ dev labels).

        None means "cannot be established without loading the model": an unpinned local
        model, whose upstream snapshot may change between sessions.
        """
        backend = spec.get("backend")
        if backend == "majority":
            if spec.get("letter"):
                return f"majority;letter={spec['letter'].upper()};split=config"
            counts = self.dev_label_counts
            if not counts:
                return "majority;unresolved"
            letter = max(sorted(counts), key=lambda k: counts[k])
            return f"majority;letter={letter};split=dev"
        if backend == "random":
            return f"random;seed={spec.get('seed', 20261213)}"
        if backend in ("local_hf", "mlx_lm"):
            # Only an immutable commit id counts as pinned; a branch/tag name like "main" moves.
            if not re.fullmatch(r"[0-9a-f]{40}", str(spec.get("revision") or "")):
                return None
            return f"{backend};{spec.get('model_id')}@{spec['revision']}"
        return (f"{backend};{spec.get('model') or spec.get('model_id')};{spec.get('base_url')}"
                f";max_tokens={spec.get('max_tokens')};reasoning={spec.get('reasoning_effort')}")

    def _resume_provenance_problems(self, existing: dict) -> dict[str, str]:
        problems: dict[str, str] = {}
        for spec in self.cfg["models"]:
            key = spec["key"]
            records = [r for (m, _), r in existing.items() if m == key]
            if not records:
                continue
            seen = {r.get("provenance") for r in records}
            expected = self._model_identity(spec)
            if None in seen:
                problems[key] = (
                    "existing predictions carry no provenance (written by an older version); "
                    "cannot verify their source — use --force to discard them"
                )
            elif expected is None:
                problems[key] = (
                    "model revision is not pinned, so earlier predictions cannot be tied to "
                    "the current weights — pin `revision` in the config or use --force"
                )
            elif seen != {expected}:
                problems[key] = (
                    f"existing predictions were produced as {sorted(seen)}, "
                    f"current config expects {expected!r} — use --force to discard them"
                )
        return problems

    def _check_resume_provenance(self) -> None:
        """Read-only. Raises before anything in the run directory is created or changed."""
        pred_path = self.run_dir / "predictions.jsonl"
        if self.cfg["runtime"].get("force") or not pred_path.exists():
            return
        prior, _ = read_predictions(pred_path, repair=False)
        problems = self._resume_provenance_problems(prior)
        if problems:
            raise ConfigError(
                "RESUME_PROVENANCE_MISMATCH: "
                + "; ".join(f"{k}: {v}" for k, v in problems.items())
            )

    def _append(self, path: Path, existing: dict, record: dict) -> None:
        record["run_id"] = self.run_id
        spec = next((m for m in self.cfg["models"] if m["key"] == record["model_key"]), None)
        if spec is not None:
            record["provenance"] = (
                self._model_identity(spec) or f"{spec.get('backend')};{spec.get('model_id')}@unpinned"
            )
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        existing[(record["model_key"], record["question_id"])] = record

    # ---------------------------------------------------------------- finalise
    def _finalise(self, existing, started, t0, *, exit_code, reason, appendix=None):
        records = list(existing.values())
        summary = M.summarize(
            records,
            subject_weights=self.weights,
            seed=int(self.cfg["sample"]["seed"]),
        )
        summary["run_id"] = self.run_id
        summary["sample_sha256"] = self.sample.get("sha256")
        summary["sample_size_declared"] = self.sample.get("sample_size")
        summary["k_per_subject"] = self.sample.get("k_per_subject")
        summary["scoring_config"] = {
            "prompt_id": self.cfg["prompt"]["id"],
            "shots": self.cfg["prompt"].get("shots", 0),
            "decoding": self.cfg["decoding"],
        }
        if appendix:
            summary.update(appendix)

        no_usable = not records or all(
            m["n_ok"] == 0 for m in summary["models"].values()
        )
        if no_usable and exit_code == EXIT_OK:
            exit_code, reason = EXIT_NO_USABLE, "NO_USABLE_PREDICTIONS"

        _atomic_write_json(self.run_dir / "metrics.json", summary)

        manifest_path = self.run_dir / "manifest.json"
        manifest = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        )
        manifest.setdefault("sessions", [])
        manifest.update(
            {
                "run_id": self.run_id,
                "effective_config_sha256": effective_config_sha256(self.cfg),
                "created_at": manifest.get("created_at") or started,
                "versions": snapshot_versions(),
                "git": git_info(),
                "device": self.cfg["runtime"].get("device"),
                "sample_manifest_sha256": self.sample.get("sha256"),
                "sample_size_declared": self.sample.get("sample_size"),
                "n_total": len(self.sample.get("items", [])),
                "models": self.model_status,
                "warnings": self.warnings,
                "status": "complete" if exit_code == EXIT_OK else "incomplete",
                "exit_code": exit_code,
                "reason": reason,
                "prompt_id": self.cfg["prompt"]["id"],
            }
        )
        session = manifest["sessions"][-1] if manifest["sessions"] else {"started_at": started}
        session.update(
            {
                "finished_at": utc_now(),
                "wall_s": round(time.time() - t0, 2),
                "exit_code": exit_code,
                "records": len(records),
                "status": "complete" if exit_code == EXIT_OK else "incomplete",
                "git": git_info(),
            }
        )
        if not manifest["sessions"]:
            manifest["sessions"].append(session)
        _atomic_write_json(manifest_path, manifest)
        _atomic_write_json(
            self.run_dir / "report_data.json",
            {"summary": summary, "manifest": manifest},
        )
        return {
            "exit_code": exit_code,
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "reason": reason,
            "summary": summary,
        }
