"""NRA fixture identity. A missing wheel fails this module; it is not skipped."""

from __future__ import annotations

import hashlib
from pathlib import Path

import nra
import pytest

from bench.harvest.adapters.nra_adapter import NraAdapter
from bench.harvest.corpus import FIXTURE_KEY, N_SAMPLES, make_corpus, pattern_ids


def test_plain_and_aes_identity(tmp_path: Path) -> None:
    corpus = make_corpus()
    adapter = NraAdapter()
    for mode in ("plain", "aes-256-gcm"):
        directory = tmp_path / mode
        directory.mkdir()
        container = adapter.pack(corpus.samples, directory, mode)
        reader = adapter.open(container, mode)
        for pattern in ("sequential", "pinned_access"):
            seen = []
            for sample_id in pattern_ids(pattern):
                payload = reader.read_sample(sample_id)
                wanted = corpus.by_id()[sample_id]
                assert hashlib.sha256(payload).hexdigest() == wanted.sha256
                assert len(payload) == wanted.size
                seen.append(sample_id)
            assert seen == pattern_ids(pattern)
            assert len(seen) == N_SAMPLES


def test_aes_without_key_fails(tmp_path: Path) -> None:
    corpus = make_corpus()
    adapter = NraAdapter()
    directory = tmp_path / "aes"
    directory.mkdir()
    container = adapter.pack(corpus.samples, directory, "aes-256-gcm")
    archive = nra.BetaArchive(str(container))
    with pytest.raises(Exception):
        archive.read_file("s00")
    archive.set_decryption_key(FIXTURE_KEY)
    payload = archive.read_file("s00")
    assert hashlib.sha256(bytes(payload)).hexdigest() == corpus.by_id()["s00"].sha256


def test_format_guard_version_and_header(tmp_path: Path) -> None:
    corpus = make_corpus()
    adapter = NraAdapter()
    directory = tmp_path / "guard"
    directory.mkdir()
    container = adapter.pack(corpus.samples, directory, "plain")
    raw = container.read_bytes()
    assert raw[:4] == b"NRA\0"
    assert int.from_bytes(raw[4:6], "little") == 3
    assert len(raw) >= 32
    short = directory / "short.nra"
    short.write_bytes(b"NRA\0" + (3).to_bytes(2, "little"))
    from bench.harvest.adapters.nra_adapter import _format_guard

    with pytest.raises(RuntimeError, match="format_guard"):
        _format_guard(short)
