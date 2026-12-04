"""WebDataset adapter. AES-256-GCM is not part of this format."""

from __future__ import annotations

import importlib
import tarfile
from pathlib import Path

from bench.harvest.corpus import N_SAMPLES, Sample


class WebdatasetAdapter:
    name = "webdataset"
    import_name = "webdataset"
    required = False

    def supports_encryption(self, mode: str) -> bool:
        return mode == "plain"

    def pack(self, samples: tuple[Sample, ...], directory: Path, mode: str) -> Path:
        _reject_aes(mode)
        if len(samples) != N_SAMPLES:
            raise RuntimeError("webdataset pack requires the 32-sample fixture")
        webdataset = importlib.import_module(self.import_name)
        path = directory / "corpus.tar"
        writer = webdataset.TarWriter(str(path), encoder=False)
        try:
            for sample in samples:
                writer.write({"__key__": sample.sample_id, "bin": sample.payload})
        finally:
            writer.close()
        return path

    def open(self, container: Path, mode: str):
        _reject_aes(mode)
        importlib.import_module(self.import_name)
        return _TarReader(container)

    def container_bytes(self, container: Path) -> int:
        return container.stat().st_size


class _TarReader:
    def __init__(self, path: Path) -> None:
        self._members: dict[str, bytes] = {}
        with tarfile.open(path, "r:") as archive:
            for member in archive.getmembers():
                if not member.isfile() or not member.name.endswith(".bin"):
                    continue
                sample_id = Path(member.name).name[: -len(".bin")]
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise RuntimeError(f"webdataset missing payload for {sample_id}")
                self._members[sample_id] = extracted.read()

    def read_sample(self, sample_id: str) -> bytes:
        try:
            return self._members[sample_id]
        except KeyError as exc:
            raise KeyError(sample_id) from exc


def _reject_aes(mode: str) -> None:
    if mode == "aes-256-gcm":
        raise _EncryptionUnsupported("webdataset has no aes-256-gcm container")
    if mode != "plain":
        raise RuntimeError(f"unsupported encryption_mode: {mode}")


class _EncryptionUnsupported(RuntimeError):
    """Raised when a present adapter has no AES-256-GCM container."""
