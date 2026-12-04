"""Schema rejects for local-fixture-v1."""

from __future__ import annotations

import pytest

from bench.harvest.schema import SchemaError, validate_run, validate_summary


def _ok_row() -> dict:
    return {
        "adapter": "nra",
        "bytes_per_sample": 1.0,
        "cache_scope": "process",
        "cpu_system_s": None,
        "cpu_user_s": None,
        "egress_status": "not_measured",
        "egress_usd": None,
        "encryption_mode": "plain",
        "error": None,
        "identity_ok": True,
        "n_samples": 32,
        "open_s": 0.0,
        "p95_s": 0.0,
        "p95_stable": False,
        "pass": "cold",
        "pattern": "sequential",
        "payload_bytes_per_sample": 80.0,
        "rss_bytes": None,
        "run_id": "20260924T000000Z-" + "a" * 12,
        "schema_version": 1,
        "skip_reason": None,
        "slice": "local-fixture-v1",
        "status": "ok",
        "step_definition": "read_and_verify",
        "steps_per_s": 1.0,
        "ttfb_s": 0.0,
    }


def _summary() -> dict:
    return {
        "command": "python3 -m bench.harvest --out bench/harvest/artifacts",
        "commit": "a" * 40,
        "comparable": False,
        "corpus_digest": "b" * 64,
        "dirty": True,
        "runs_file": "runs.jsonl",
        "schema_version": 1,
        "slice": "local-fixture-v1",
        "win_claimed": False,
    }


@pytest.mark.parametrize(
    "key",
    [
        "fps",
        "images_per_s",
        "images_per_second",
        "throughput_fps",
        "marketed_speedup",
        "win",
    ],
)
def test_forbidden_keys_rejected(key: str) -> None:
    row = _ok_row()
    row[key] = 1
    with pytest.raises(SchemaError, match="forbidden key"):
        validate_run(row)


def test_numeric_egress_usd_rejected() -> None:
    row = _ok_row()
    row["egress_usd"] = 0
    with pytest.raises(SchemaError, match="egress_usd"):
        validate_run(row)


def test_win_claimed_true_rejected() -> None:
    summary = _summary()
    summary["win_claimed"] = True
    with pytest.raises(SchemaError, match="win_claimed"):
        validate_summary(summary)


def test_wrong_step_definition_rejected() -> None:
    row = _ok_row()
    row["step_definition"] = "images_per_second"
    with pytest.raises(SchemaError, match="step_definition"):
        validate_run(row)
