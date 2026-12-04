"""Run local-fixture-v1 and write the artifact directory."""

from __future__ import annotations

import hashlib
import importlib
import shutil
import tempfile
import time
import traceback
from pathlib import Path

from bench.harvest.adapters import ADAPTERS
from bench.harvest.artifacts import (
    command_line,
    hardware_info,
    make_run_id,
    read_git,
    write_run,
)
from bench.harvest.corpus import (
    CACHE_SCOPE,
    ENCRYPTION_MODES,
    N_SAMPLES,
    PASSES,
    PATTERNS,
    SLICE,
    STEP_DEFINITION,
    SCHEMA_VERSION,
    pattern_ids,
    write_corpus,
)
from bench.harvest.schema import (
    SchemaError,
    comparable_allowed,
    nearest_rank_p95,
    validate_corpus_manifest,
    validate_git,
    validate_hardware,
    validate_runs,
    validate_samples,
    validate_summary,
)

WORKTREE = Path(__file__).resolve().parents[2]


class HarvestError(RuntimeError):
    """A cell failed and the harness must exit 1."""


def run_harvest(out_root: Path, argv: list[str]) -> int:
    out_root = out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    git_info = read_git(WORKTREE)
    run_id = make_run_id(git_info.commit if git_info.ok else None)
    run_dir = out_root / run_id
    if run_dir.exists():
        raise HarvestError(f"run directory already exists: {run_dir}")

    sample_rows: list[dict] = []
    run_rows: list[dict] = []
    corpus_manifest: dict = {}
    exit_code = 0 if git_info.ok else 1

    with tempfile.TemporaryDirectory(prefix="harvest-fixture-") as scratch:
        scratch_path = Path(scratch)
        corpus = write_corpus(scratch_path / "corpus")
        corpus_manifest = corpus.manifest_json()
        for adapter in ADAPTERS:
            for mode in ENCRYPTION_MODES:
                cell_dir = scratch_path / adapter.name / mode
                if cell_dir.exists():
                    shutil.rmtree(cell_dir)
                cell_dir.mkdir(parents=True, exist_ok=True)
                prepared = _prepare(adapter, corpus, cell_dir, mode)
                if prepared["status"] != "ready":
                    for pattern in PATTERNS:
                        for pass_name in PASSES:
                            run_rows.append(
                                _inactive_row(run_id, adapter.name, mode, pattern, pass_name, prepared)
                            )
                    if prepared["status"] == "failed":
                        exit_code = 1
                    continue
                reader = None
                for pattern in PATTERNS:
                    for pass_name in PASSES:
                        if pass_name == "cold" or reader is None:
                            opened = _open(adapter, prepared["container"], mode)
                            if opened["status"] != "ready":
                                reader = None
                                run_rows.append(
                                    _inactive_row(
                                        run_id,
                                        adapter.name,
                                        mode,
                                        pattern,
                                        pass_name,
                                        opened,
                                        open_s=opened.get("open_s"),
                                    )
                                )
                                if opened["status"] == "failed":
                                    exit_code = 1
                                continue
                            reader = opened["reader"]
                            open_s = opened["open_s"]
                        else:
                            open_s = None
                        row, samples = _measure(
                            run_id=run_id,
                            adapter_name=adapter.name,
                            mode=mode,
                            pattern=pattern,
                            pass_name=pass_name,
                            reader=reader,
                            corpus=corpus,
                            container_bytes=prepared["container_bytes"],
                            open_s=open_s,
                        )
                        sample_rows.extend(samples)
                        run_rows.append(row)
                        if row["status"] == "failed":
                            exit_code = 1

    summary = _summary(
        argv=argv,
        git_info=git_info,
        corpus_digest=corpus_manifest["corpus_digest"],
        runs=run_rows,
    )
    try:
        validate_corpus_manifest(corpus_manifest)
        validate_hardware(hardware_info())
        validate_git(git_info.as_dict())
        validate_runs(run_rows)
        validate_samples(sample_rows, run_rows)
        validate_summary(summary, run_rows)
    except SchemaError:
        exit_code = 1
        summary["comparable"] = False
    write_run(
        run_dir,
        command=command_line(argv),
        git_info=git_info,
        hardware=hardware_info(),
        corpus_manifest=corpus_manifest,
        sample_rows=sample_rows,
        run_rows=run_rows,
        summary=summary,
    )
    return exit_code


def _prepare(adapter, corpus, directory: Path, mode: str) -> dict:
    if not adapter.supports_encryption(mode):
        return _skipped("encryption_unsupported")
    try:
        importlib.import_module(adapter.import_name)
    except ModuleNotFoundError as exc:
        if adapter.required or exc.name == adapter.import_name:
            if adapter.required:
                return _failed(f"dependency_missing: {exc}")
            return _skipped(f"dependency_missing: {exc}")
        return _failed(_error_text(exc))
    except ImportError as exc:
        if adapter.required:
            return _failed(f"dependency_missing: {exc}")
        return _skipped(f"dependency_missing: {exc}")
    try:
        started = time.perf_counter()
        container = adapter.pack(corpus.samples, directory, mode)
        _ = time.perf_counter() - started
        return {
            "container": container,
            "container_bytes": int(adapter.container_bytes(container)),
            "status": "ready",
        }
    except _EncryptionUnsupported as exc:
        return _skipped(f"encryption_unsupported: {exc}")
    except Exception as exc:
        return _failed(_error_text(exc))


def _open(adapter, container: Path, mode: str) -> dict:
    started = time.perf_counter()
    try:
        reader = adapter.open(container, mode)
    except _EncryptionUnsupported as exc:
        return _skipped(f"encryption_unsupported: {exc}")
    except Exception as exc:
        return _failed(_error_text(exc), open_s=time.perf_counter() - started)
    return {"open_s": time.perf_counter() - started, "reader": reader, "status": "ready"}


def _measure(
    *,
    run_id: str,
    adapter_name: str,
    mode: str,
    pattern: str,
    pass_name: str,
    reader,
    corpus,
    container_bytes: int,
    open_s: float | None,
) -> tuple[dict, list[dict]]:
    expected = corpus.by_id()
    order = pattern_ids(pattern)
    latencies: list[float] = []
    sample_rows: list[dict] = []
    seen: set[str] = set()
    identity_ok = True
    error = None
    ttfb_s = None
    started = time.perf_counter()
    try:
        for sample_id in order:
            sample_started = time.perf_counter()
            payload = reader.read_sample(sample_id)
            if not isinstance(payload, (bytes, bytearray)):
                payload = bytes(payload)
            payload = bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            latency = time.perf_counter() - sample_started
            if ttfb_s is None:
                ttfb_s = latency
            latencies.append(latency)
            wanted = expected.get(sample_id)
            row_ok = (
                wanted is not None
                and digest == wanted.sha256
                and len(payload) == wanted.size
                and sample_id not in seen
            )
            seen.add(sample_id)
            if not row_ok:
                identity_ok = False
            sample_rows.append(
                {
                    "adapter": adapter_name,
                    "encryption_mode": mode,
                    "identity_ok": row_ok,
                    "latency_s": latency,
                    "pass": pass_name,
                    "pattern": pattern,
                    "sample_id": sample_id,
                    "sha256": digest,
                    "size": len(payload),
                }
            )
    except Exception as exc:
        error = _error_text(exc)
        identity_ok = False
    wall_s = time.perf_counter() - started
    complete = (
        error is None
        and identity_ok
        and seen == set(expected)
        and len(sample_rows) == N_SAMPLES
    )
    if complete:
        payload_mean = sum(row["size"] for row in sample_rows) / float(N_SAMPLES)
        if payload_mean != corpus.mean_size():
            complete = False
            error = "identity_mismatch: payload_bytes_per_sample"
    if not complete and error is None:
        error = "identity_mismatch"
    if complete:
        row = _base_row(run_id, adapter_name, mode, pattern, pass_name)
        row.update(
            {
                "bytes_per_sample": container_bytes / float(N_SAMPLES),
                "error": None,
                "identity_ok": True,
                "n_samples": N_SAMPLES,
                "open_s": open_s,
                "p95_s": nearest_rank_p95(latencies),
                "payload_bytes_per_sample": corpus.mean_size(),
                "skip_reason": None,
                "status": "ok",
                "steps_per_s": N_SAMPLES / wall_s,
                "ttfb_s": ttfb_s,
            }
        )
        return row, sample_rows
    row = _base_row(run_id, adapter_name, mode, pattern, pass_name)
    row.update(
        {
            "bytes_per_sample": None,
            "error": error or "identity_mismatch",
            "identity_ok": False,
            "n_samples": N_SAMPLES if sample_rows else None,
            "open_s": open_s,
            "p95_s": nearest_rank_p95(latencies) if len(latencies) == N_SAMPLES else None,
            "payload_bytes_per_sample": None,
            "skip_reason": None,
            "status": "failed",
            "steps_per_s": None,
            "ttfb_s": ttfb_s,
        }
    )
    return row, sample_rows


def _inactive_row(
    run_id: str,
    adapter_name: str,
    mode: str,
    pattern: str,
    pass_name: str,
    prepared: dict,
    open_s: float | None = None,
) -> dict:
    row = _base_row(run_id, adapter_name, mode, pattern, pass_name)
    status = prepared["status"]
    row.update(
        {
            "bytes_per_sample": None,
            "error": prepared.get("error") if status == "failed" else None,
            "identity_ok": False,
            "n_samples": None,
            "open_s": open_s,
            "p95_s": None,
            "payload_bytes_per_sample": None,
            "skip_reason": prepared.get("skip_reason") if status == "skipped" else None,
            "status": status,
            "steps_per_s": None,
            "ttfb_s": None,
        }
    )
    return row


def _base_row(run_id: str, adapter_name: str, mode: str, pattern: str, pass_name: str) -> dict:
    return {
        "adapter": adapter_name,
        "bytes_per_sample": None,
        "cache_scope": CACHE_SCOPE,
        "cpu_system_s": None,
        "cpu_user_s": None,
        "egress_status": "not_measured",
        "egress_usd": None,
        "encryption_mode": mode,
        "error": None,
        "identity_ok": False,
        "n_samples": None,
        "open_s": None,
        "p95_s": None,
        "p95_stable": False,
        "pass": pass_name,
        "pattern": pattern,
        "payload_bytes_per_sample": None,
        "rss_bytes": None,
        "run_id": run_id,
        "schema_version": SCHEMA_VERSION,
        "skip_reason": None,
        "slice": SLICE,
        "status": "failed",
        "step_definition": STEP_DEFINITION,
        "steps_per_s": None,
        "ttfb_s": None,
    }


def _summary(
    *,
    argv: list[str],
    git_info,
    corpus_digest: str,
    runs: list[dict],
) -> dict:
    return {
        "command": command_line(argv),
        "commit": git_info.commit,
        "comparable": comparable_allowed(
            dirty=git_info.dirty,
            commit=git_info.commit,
            runs=runs,
        ),
        "corpus_digest": corpus_digest,
        "dirty": git_info.dirty,
        "runs_file": "runs.jsonl",
        "schema_version": SCHEMA_VERSION,
        "slice": SLICE,
        "win_claimed": False,
    }


def _skipped(reason: str) -> dict:
    return {"error": None, "skip_reason": reason, "status": "skipped"}


def _failed(message: str, open_s: float | None = None) -> dict:
    payload = {"error": message, "skip_reason": None, "status": "failed"}
    if open_s is not None:
        payload["open_s"] = open_s
    return payload


def _error_text(exc: BaseException) -> str:
    text = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    lowered = text.lower()
    if "identity" in lowered:
        return text
    if isinstance(exc, (KeyError, ValueError, AssertionError)):
        return f"identity_mismatch: {text}"
    return text


class _EncryptionUnsupported(RuntimeError):
    """Marker re-raised from adapters that decline AES."""
