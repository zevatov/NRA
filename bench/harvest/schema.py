"""Validators for local-fixture-v1 artifacts.

Unknown measurements stay JSON null. FPS-style keys and numeric egress are
rejected at every nesting level.
"""

from __future__ import annotations

import math
import re
from typing import Any

from bench.harvest.corpus import (
    CACHE_SCOPE,
    CORPUS_ID,
    ENCRYPTION_MODES,
    N_SAMPLES,
    PASSES,
    PATTERNS,
    SLICE,
    STEP_DEFINITION,
    SCHEMA_VERSION,
    build_samples,
    corpus_digest,
)

FORBIDDEN_KEYS = frozenset(
    {
        "fps",
        "images_per_s",
        "images_per_second",
        "marketed_speedup",
        "throughput_fps",
        "win",
    }
)

ADAPTER_NAMES = frozenset(
    {
        "ffcv",
        "lance",
        "litdata",
        "mosaic_mds",
        "nra",
        "webdataset",
        "wids",
    }
)

RUN_KEYS = frozenset(
    {
        "adapter",
        "bytes_per_sample",
        "cache_scope",
        "cpu_system_s",
        "cpu_user_s",
        "egress_status",
        "egress_usd",
        "encryption_mode",
        "error",
        "identity_ok",
        "n_samples",
        "open_s",
        "p95_s",
        "p95_stable",
        "pass",
        "pattern",
        "payload_bytes_per_sample",
        "rss_bytes",
        "run_id",
        "schema_version",
        "skip_reason",
        "slice",
        "status",
        "step_definition",
        "steps_per_s",
        "ttfb_s",
    }
)

SUMMARY_KEYS = frozenset(
    {
        "command",
        "commit",
        "comparable",
        "corpus_digest",
        "dirty",
        "runs_file",
        "schema_version",
        "slice",
        "win_claimed",
    }
)

SAMPLE_KEYS = frozenset(
    {
        "adapter",
        "encryption_mode",
        "identity_ok",
        "latency_s",
        "pass",
        "pattern",
        "sample_id",
        "sha256",
        "size",
    }
)

METRIC_KEYS = (
    "bytes_per_sample",
    "open_s",
    "p95_s",
    "payload_bytes_per_sample",
    "steps_per_s",
    "ttfb_s",
)

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-(?:[0-9a-f]{12}|nogit)$")


class SchemaError(ValueError):
    """Raised when a harvest artifact violates the Phase 2 schema."""


def nearest_rank_p95(latencies: list[float]) -> float:
    count = len(latencies)
    if count < 1:
        raise SchemaError("p95 requires at least one latency")
    ordered = sorted(latencies)
    rank = (95 * count + 99) // 100
    if rank < 1 or rank > count:
        raise SchemaError("p95 rank out of range")
    return ordered[rank - 1]


def reject_forbidden(node: Any) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in FORBIDDEN_KEYS:
                raise SchemaError(f"forbidden key: {key}")
            reject_forbidden(value)
    elif isinstance(node, list):
        for item in node:
            reject_forbidden(item)
    elif isinstance(node, float) and not math.isfinite(node):
        raise SchemaError("non-finite number")


def _require_keys(node: dict, expected: frozenset[str], label: str) -> None:
    if not isinstance(node, dict):
        raise SchemaError(f"{label} must be an object")
    present = set(node)
    missing = expected - present
    unknown = present - expected
    if missing:
        raise SchemaError(f"{label} missing keys: {sorted(missing)}")
    if unknown:
        raise SchemaError(f"{label} unknown keys: {sorted(unknown)}")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_finite(value: Any, key: str) -> None:
    if not _is_number(value) or isinstance(value, float) and not math.isfinite(value):
        raise SchemaError(f"{key} must be a finite number")
    if value < 0:
        raise SchemaError(f"{key} must be >= 0")


def _skip_reason_ok(reason: str) -> bool:
    return reason.startswith("dependency_missing") or reason.startswith(
        "encryption_unsupported"
    )


def nra_modes_green(runs: list[dict]) -> bool:
    needed = {
        (mode, pattern, pass_name)
        for mode in ENCRYPTION_MODES
        for pattern in PATTERNS
        for pass_name in PASSES
    }
    seen: dict[tuple[str, str, str], list[dict]] = {}
    for row in runs:
        if row.get("adapter") != "nra":
            continue
        key = (row.get("encryption_mode"), row.get("pattern"), row.get("pass"))
        if key not in needed:
            continue
        seen.setdefault(key, []).append(row)
    if set(seen) != needed:
        return False
    for grouped in seen.values():
        for row in grouped:
            if row.get("status") != "ok" or row.get("identity_ok") is not True:
                return False
    return True


def validate_run(row: dict) -> None:
    reject_forbidden(row)
    _require_keys(row, RUN_KEYS, "run")
    if row["schema_version"] != SCHEMA_VERSION or isinstance(row["schema_version"], bool):
        raise SchemaError("schema_version must be 1")
    if row["slice"] != SLICE:
        raise SchemaError("slice must be local-fixture-v1")
    if not isinstance(row["run_id"], str) or _RUN_ID_RE.fullmatch(row["run_id"]) is None:
        raise SchemaError("run_id is invalid")
    if row["adapter"] not in ADAPTER_NAMES:
        raise SchemaError("adapter is not in the Phase 2 matrix")
    if row["encryption_mode"] not in ENCRYPTION_MODES:
        raise SchemaError("encryption_mode is invalid")
    if row["pattern"] not in PATTERNS:
        raise SchemaError("pattern is invalid")
    if row["pass"] not in PASSES:
        raise SchemaError("pass is invalid")
    if row["cache_scope"] != CACHE_SCOPE:
        raise SchemaError("cache_scope must be process")
    if row["status"] not in {"ok", "skipped", "failed"}:
        raise SchemaError("status is invalid")
    if row["step_definition"] != STEP_DEFINITION:
        raise SchemaError("step_definition must be read_and_verify")
    if row["egress_usd"] is not None:
        raise SchemaError("egress_usd must be null")
    if row["egress_status"] != "not_measured":
        raise SchemaError("egress_status must be not_measured")
    if row["p95_stable"] is not False:
        raise SchemaError("p95_stable must be false")
    for key in ("rss_bytes", "cpu_user_s", "cpu_system_s"):
        if row[key] is not None:
            raise SchemaError(f"{key} must be null")
    if not isinstance(row["identity_ok"], bool):
        raise SchemaError("identity_ok must be bool")

    status = row["status"]
    if status == "ok":
        if row["skip_reason"] is not None or row["error"] is not None:
            raise SchemaError("ok row must not carry skip_reason or error")
        if row["identity_ok"] is not True:
            raise SchemaError("ok row requires identity_ok")
        if row["n_samples"] != N_SAMPLES:
            raise SchemaError("ok row requires n_samples 32")
        for key in METRIC_KEYS:
            if key == "open_s" and row["pass"] == "warm" and row[key] is None:
                continue
            _require_finite(row[key], key)
    elif status == "skipped":
        if not isinstance(row["skip_reason"], str) or not _skip_reason_ok(row["skip_reason"]):
            raise SchemaError("skipped row requires a dependency or encryption reason")
        if row["error"] is not None:
            raise SchemaError("skipped row must not carry error")
        if row["identity_ok"] is not False:
            raise SchemaError("skipped row cannot claim identity_ok")
        if row["n_samples"] is not None:
            raise SchemaError("skipped row n_samples must be null")
        for key in METRIC_KEYS:
            if row[key] is not None:
                raise SchemaError(f"skipped row {key} must be null")
    else:
        if row["skip_reason"] is not None:
            raise SchemaError("failed row must not carry skip_reason")
        if not isinstance(row["error"], str) or not row["error"].strip():
            raise SchemaError("failed row requires error")
        if row["identity_ok"] is not False:
            raise SchemaError("failed row cannot claim identity_ok")
        if row["n_samples"] not in (None, N_SAMPLES):
            raise SchemaError("failed row n_samples must be null or 32")
        for key in METRIC_KEYS:
            if row[key] is not None:
                _require_finite(row[key], key)


def validate_runs(rows: list[dict]) -> None:
    if not isinstance(rows, list) or not rows:
        raise SchemaError("runs must be a non-empty list")
    run_ids: set[str] = set()
    for row in rows:
        validate_run(row)
        run_ids.add(row["run_id"])
    if len(run_ids) != 1:
        raise SchemaError("runs do not share one run_id")


def validate_summary(summary: dict, runs: list[dict] | None = None) -> None:
    reject_forbidden(summary)
    _require_keys(summary, SUMMARY_KEYS, "summary")
    if summary["schema_version"] != SCHEMA_VERSION or isinstance(summary["schema_version"], bool):
        raise SchemaError("schema_version must be 1")
    if summary["slice"] != SLICE:
        raise SchemaError("slice must be local-fixture-v1")
    if summary["win_claimed"] is not False:
        raise SchemaError("win_claimed must be false")
    if not isinstance(summary["comparable"], bool):
        raise SchemaError("comparable must be bool")
    if not isinstance(summary["dirty"], bool):
        raise SchemaError("dirty must be bool")
    commit = summary["commit"]
    if commit is not None and (
        not isinstance(commit, str) or _COMMIT_RE.fullmatch(commit) is None
    ):
        raise SchemaError("commit must be 40 lowercase hex or null")
    if not isinstance(summary["command"], str) or not summary["command"]:
        raise SchemaError("command must be a non-empty string")
    if not isinstance(summary["corpus_digest"], str) or _SHA256_RE.fullmatch(
        summary["corpus_digest"]
    ) is None:
        raise SchemaError("corpus_digest must be 64 lowercase hex")
    if summary["runs_file"] != "runs.jsonl":
        raise SchemaError("runs_file must be runs.jsonl")
    if summary["comparable"] is True:
        if summary["dirty"] is not False:
            raise SchemaError("comparable requires dirty false")
        if not isinstance(commit, str) or _COMMIT_RE.fullmatch(commit) is None:
            raise SchemaError("comparable requires a full commit")
        if runs is None:
            raise SchemaError("comparable requires runs")
        if not nra_modes_green(runs):
            raise SchemaError("comparable requires both NRA modes green")


def validate_sample_row(row: dict) -> None:
    reject_forbidden(row)
    _require_keys(row, SAMPLE_KEYS, "sample")
    if row["adapter"] not in ADAPTER_NAMES:
        raise SchemaError("sample adapter is invalid")
    if row["encryption_mode"] not in ENCRYPTION_MODES:
        raise SchemaError("sample encryption_mode is invalid")
    if row["pattern"] not in PATTERNS:
        raise SchemaError("sample pattern is invalid")
    if row["pass"] not in PASSES:
        raise SchemaError("sample pass is invalid")
    if not isinstance(row["sample_id"], str) or not row["sample_id"]:
        raise SchemaError("sample_id is invalid")
    _require_finite(row["latency_s"], "latency_s")
    if not isinstance(row["sha256"], str) or _SHA256_RE.fullmatch(row["sha256"]) is None:
        raise SchemaError("sample sha256 is invalid")
    if isinstance(row["size"], bool) or not isinstance(row["size"], int) or row["size"] < 0:
        raise SchemaError("sample size is invalid")
    if not isinstance(row["identity_ok"], bool):
        raise SchemaError("sample identity_ok must be bool")


def validate_samples(rows: list[dict], runs: list[dict]) -> None:
    if not isinstance(rows, list):
        raise SchemaError("samples must be a list")
    for row in rows:
        validate_sample_row(row)
    for run in runs:
        matched = [
            row
            for row in rows
            if row["adapter"] == run["adapter"]
            and row["encryption_mode"] == run["encryption_mode"]
            and row["pattern"] == run["pattern"]
            and row["pass"] == run["pass"]
        ]
        if run["status"] == "ok" and len(matched) != N_SAMPLES:
            raise SchemaError("ok run does not have 32 sample rows")
        if run["status"] == "ok" and not all(row["identity_ok"] is True for row in matched):
            raise SchemaError("ok run has a sample that failed identity")


def validate_corpus_manifest(manifest: dict) -> None:
    reject_forbidden(manifest)
    expected_keys = {"corpus_digest", "formula_id", "samples"}
    _require_keys(manifest, expected_keys, "corpus_manifest")
    if manifest["formula_id"] != CORPUS_ID:
        raise SchemaError("formula_id must be harvest-fixture-v1")
    samples = manifest["samples"]
    if not isinstance(samples, list) or len(samples) != N_SAMPLES:
        raise SchemaError("corpus must list 32 samples")
    expected = build_samples()
    for index, (got, sample) in enumerate(zip(samples, expected)):
        if not isinstance(got, dict):
            raise SchemaError(f"corpus sample {index} is not an object")
        if set(got) != {"sample_id", "sha256", "size"}:
            raise SchemaError(f"corpus sample {index} keys are invalid")
        if got["sample_id"] != sample.sample_id:
            raise SchemaError(f"corpus sample order mismatch at {index}")
        if got["size"] != sample.size or got["sha256"] != sample.sha256:
            raise SchemaError(f"corpus sample {sample.sample_id} does not match the formula")
    digest = corpus_digest(expected)
    if manifest["corpus_digest"] != digest:
        raise SchemaError("corpus_digest does not match the formula")


def validate_hardware(hardware: dict) -> None:
    reject_forbidden(hardware)
    _require_keys(hardware, frozenset({"machine", "platform", "python_version"}), "hardware")
    for key, value in hardware.items():
        if not isinstance(value, str) or not value:
            raise SchemaError(f"hardware.{key} must be a non-empty string")


def validate_git(git_info: dict) -> None:
    reject_forbidden(git_info)
    _require_keys(
        git_info,
        frozenset({"commit", "dirty", "rev_parse_HEAD", "status_porcelain"}),
        "git",
    )
    commit = git_info["commit"]
    if commit is not None and (
        not isinstance(commit, str) or _COMMIT_RE.fullmatch(commit) is None
    ):
        raise SchemaError("git commit must be 40 lowercase hex or null")
    if not isinstance(git_info["dirty"], bool):
        raise SchemaError("git dirty must be bool")
    if not isinstance(git_info["status_porcelain"], str):
        raise SchemaError("git status_porcelain must be a string")
    if not isinstance(git_info["rev_parse_HEAD"], str):
        raise SchemaError("git rev_parse_HEAD must be a string")


def comparable_allowed(*, dirty: bool, commit: str | None, runs: list[dict]) -> bool:
    if dirty or not isinstance(commit, str) or _COMMIT_RE.fullmatch(commit) is None:
        return False
    if any(row.get("status") == "failed" for row in runs):
        return False
    return nra_modes_green(runs)
