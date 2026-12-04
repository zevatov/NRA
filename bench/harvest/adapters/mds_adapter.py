"""MosaicML streaming MDS adapter. AES-256-GCM is not part of this format."""

from __future__ import annotations

import importlib
from pathlib import Path

from bench.harvest.corpus import N_SAMPLES, Sample


class MdsAdapter:
    name = "mosaic_mds"
    import_name = "streaming"
    required = False

    def supports_encryption(self, mode: str) -> bool:
        return mode == "plain"

    def pack(self, samples: tuple[Sample, ...], directory: Path, mode: str) -> Path:
        _reject_aes(mode)
        if len(samples) != N_SAMPLES:
            raise RuntimeError("mosaic_mds pack requires the 32-sample fixture")
        streaming = importlib.import_module(self.import_name)
        out = directory / "mds"
        out.mkdir(parents=True, exist_ok=True)
        with streaming.MDSWriter(
            columns={"payload": "bytes", "sample_id": "str"},
            out=str(out),
            compression=None,
            size_limit=None,
        ) as writer:
            for sample in samples:
                writer.write({"payload": sample.payload, "sample_id": sample.sample_id})
        return out

    def open(self, container: Path, mode: str):
        _reject_aes(mode)
        streaming = importlib.import_module(self.import_name)
        dataset = streaming.StreamingDataset(local=str(container), shuffle=False, batch_size=1)
        return _MdsReader(dataset)

    def container_bytes(self, container: Path) -> int:
        return _tree_bytes(container)


class _MdsReader:
    def __init__(self, dataset) -> None:
        self._by_id: dict[str, bytes] = {}
        for index in range(len(dataset)):
            row = dataset.get_item(index)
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
        raise _EncryptionUnsupported("mosaic_mds has no aes-256-gcm container")
    if mode != "plain":
        raise RuntimeError(f"unsupported encryption_mode: {mode}")


class _EncryptionUnsupported(RuntimeError):
    """Raised when a present adapter has no AES-256-GCM container."""
