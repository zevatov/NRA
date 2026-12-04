"""NRA adapter for harvest-fixture-v1.

Packs with the default BetaWriter and reads only BetaArchive.read_file.
Writer knobs other than the fixture encryption key are left untouched.
"""

from __future__ import annotations

from pathlib import Path

from bench.harvest.corpus import FIXTURE_KEY, N_SAMPLES, Sample

FORMAT_MAGIC = b"NRA\0"
FORMAT_VERSION = 3
HEADER_SIZE = 32


class NraAdapter:
    name = "nra"
    import_name = "nra"
    required = True

    def supports_encryption(self, mode: str) -> bool:
        return mode in {"plain", "aes-256-gcm"}

    def pack(self, samples: tuple[Sample, ...], directory: Path, mode: str) -> Path:
        if len(samples) != N_SAMPLES:
            raise RuntimeError("nra pack requires the 32-sample fixture")
        nra = _import_nra()
        writer = nra.BetaWriter()
        if mode == "aes-256-gcm":
            writer.set_encryption_key(FIXTURE_KEY)
        elif mode != "plain":
            raise RuntimeError(f"unsupported encryption_mode: {mode}")
        for sample in samples:
            writer.add_file(sample.sample_id, sample.payload)
        path = directory / "corpus.nra"
        writer.save(str(path))
        _format_guard(path)
        if mode == "aes-256-gcm":
            _require_key_rejection(_import_nra().BetaArchive(str(path)))
        return path

    def open(self, container: Path, mode: str):
        nra = _import_nra()
        archive = nra.BetaArchive(str(container))
        if mode == "aes-256-gcm":
            archive.set_decryption_key(FIXTURE_KEY)
        elif mode != "plain":
            raise RuntimeError(f"unsupported encryption_mode: {mode}")
        return _NraReader(archive)

    def container_bytes(self, container: Path) -> int:
        return container.stat().st_size


class _NraReader:
    def __init__(self, archive) -> None:
        self._archive = archive

    def read_sample(self, sample_id: str) -> bytes:
        data = self._archive.read_file(sample_id)
        if not isinstance(data, (bytes, bytearray)):
            data = bytes(data)
        return bytes(data)


def _import_nra():
    import nra

    return nra


def _format_guard(path: Path) -> None:
    size = path.stat().st_size
    if size < HEADER_SIZE:
        raise RuntimeError("format_guard: file shorter than 32 bytes")
    header = path.read_bytes()[:6]
    if header[:4] != FORMAT_MAGIC:
        raise RuntimeError("format_guard: magic is not NRA\\0")
    version = int.from_bytes(header[4:6], "little")
    if version != FORMAT_VERSION:
        raise RuntimeError(f"format_guard: version {version} is not 3")


def _require_key_rejection(archive) -> None:
    try:
        archive.read_file("s00")
    except Exception:
        return
    raise RuntimeError("encryption_not_applied")
