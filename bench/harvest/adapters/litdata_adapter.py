"""litdata adapter. AES-256-GCM is not part of this format."""

from __future__ import annotations

import importlib
from pathlib import Path

from bench.harvest.corpus import N_SAMPLES, Sample


class LitdataAdapter:
    name = "litdata"
    import_name = "litdata"
    required = False

    def supports_encryption(self, mode: str) -> bool:
        return mode == "plain"

    def pack(self, samples: tuple[Sample, ...], directory: Path, mode: str) -> Path:
        _reject_aes(mode)
        if len(samples) != N_SAMPLES:
            raise RuntimeError("litdata pack requires the 32-sample fixture")
        litdata = importlib.import_module(self.import_name)
        out = directory / "litdata"
        writer = litdata.BinaryWriter(str(out), chunk_bytes=8 * 1024 * 1024)
        try:
            for index, sample in enumerate(samples):
                writer.add_item(index, {"payload": sample.payload, "sample_id": sample.sample_id})
        finally:
            writer.done()
        return out

    def open(self, container: Path, mode: str):
        _reject_aes(mode)
        litdata = importlib.import_module(self.import_name)
        dataset = litdata.StreamingDataset(str(container), shuffle=False)
        return _LitdataReader(dataset)

    def container_bytes(self, container: Path) -> int:
        return _tree_bytes(container)


class _LitdataReader:
    def __init__(self, dataset) -> None:
        self._by_id: dict[str, bytes] = {}
        for index in range(len(dataset)):
            row = dataset[index]
            sample_id = row["sample_id"]
            payload = row["payload"]
            if isinstance(payload, memoryview):
                payload = payload.tobytes()
            elif not isinstance(payload, (bytes, bytearray)):
                payload = bytes(payload)
            self._by_id[str(sample_id)] = bytes(payload)

    def read_sample(self, sample_id: str) -> bytes:
        try:
            return self._by_id[sample_id]
        except KeyError as exc:
            raise KeyError(sample_id) from exc


def _tree_bytes(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


def _reject_aes(mode: str) -> None:
    if mode == "aes-256-gcm":
        raise _EncryptionUnsupported("litdata has no aes-256-gcm container")
    if mode != "plain":
        raise RuntimeError(f"unsupported encryption_mode: {mode}")


class _EncryptionUnsupported(RuntimeError):
    """Raised when a present adapter has no AES-256-GCM container."""
