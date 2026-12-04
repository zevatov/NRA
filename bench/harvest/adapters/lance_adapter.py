"""Lance adapter. AES-256-GCM is not part of this format."""

from __future__ import annotations

import importlib
from pathlib import Path

from bench.harvest.corpus import N_SAMPLES, Sample


class LanceAdapter:
    name = "lance"
    import_name = "lance"
    required = False

    def supports_encryption(self, mode: str) -> bool:
        return mode == "plain"

    def pack(self, samples: tuple[Sample, ...], directory: Path, mode: str) -> Path:
        _reject_aes(mode)
        if len(samples) != N_SAMPLES:
            raise RuntimeError("lance pack requires the 32-sample fixture")
        lance = importlib.import_module(self.import_name)
        pyarrow = importlib.import_module("pyarrow")
        table = pyarrow.table(
            {
                "payload": pyarrow.array(
                    [sample.payload for sample in samples],
                    type=pyarrow.binary(),
                ),
                "sample_id": pyarrow.array([sample.sample_id for sample in samples]),
            }
        )
        path = directory / "corpus.lance"
        lance.write_dataset(table, str(path), mode="create")
        return path

    def open(self, container: Path, mode: str):
        _reject_aes(mode)
        lance = importlib.import_module(self.import_name)
        dataset = lance.dataset(str(container))
        return _LanceReader(dataset)

    def container_bytes(self, container: Path) -> int:
        return _tree_bytes(container)


class _LanceReader:
    def __init__(self, dataset) -> None:
        self._by_id: dict[str, bytes] = {}
        table = dataset.to_table(columns=["sample_id", "payload"])
        sample_ids = table.column("sample_id").to_pylist()
        payloads = table.column("payload").to_pylist()
        for sample_id, payload in zip(sample_ids, payloads):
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
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


def _reject_aes(mode: str) -> None:
    if mode == "aes-256-gcm":
        raise _EncryptionUnsupported("lance has no aes-256-gcm container")
    if mode != "plain":
        raise RuntimeError(f"unsupported encryption_mode: {mode}")


class _EncryptionUnsupported(RuntimeError):
    """Raised when a present adapter has no AES-256-GCM container."""
