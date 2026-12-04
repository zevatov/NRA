"""Indexed WebDataset (wids) adapter. AES-256-GCM is not part of this format."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from bench.harvest.corpus import N_SAMPLES, Sample


class WidsAdapter:
    name = "wids"
    import_name = "wids"
    required = False

    def supports_encryption(self, mode: str) -> bool:
        return mode == "plain"

    def pack(self, samples: tuple[Sample, ...], directory: Path, mode: str) -> Path:
        _reject_aes(mode)
        if len(samples) != N_SAMPLES:
            raise RuntimeError("wids pack requires the 32-sample fixture")
        webdataset = importlib.import_module("webdataset")
        importlib.import_module(self.import_name)
        shard = directory / "corpus.tar"
        writer = webdataset.TarWriter(str(shard), encoder=False)
        try:
            for sample in samples:
                writer.write({"__key__": sample.sample_id, "bin": sample.payload})
        finally:
            writer.close()
        descriptor = {
            "name": "harvest-fixture-v1",
            "shardlist": [{"nsamples": N_SAMPLES, "url": shard.name}],
        }
        index_path = directory / "shardindex.json"
        index_path.write_text(json.dumps(descriptor), encoding="utf-8")
        return directory

    def open(self, container: Path, mode: str):
        _reject_aes(mode)
        wids = importlib.import_module(self.import_name)
        dataset = wids.ShardListDataset(
            str(container / "shardindex.json"),
            transformations=[],
            cache_dir=str(container / "wids-cache"),
        )
        return _WidsReader(dataset)

    def container_bytes(self, container: Path) -> int:
        return _tree_bytes(container)


class _WidsReader:
    def __init__(self, dataset) -> None:
        self._by_id: dict[str, bytes] = {}
        for index in range(len(dataset)):
            sample = dataset[index]
            key = sample.get("__key__")
            payload = sample.get(".bin")
            if not isinstance(key, str) or payload is None:
                raise RuntimeError("wids sample is missing __key__ or .bin")
            if isinstance(payload, memoryview):
                payload = payload.tobytes()
            elif not isinstance(payload, (bytes, bytearray)):
                payload = bytes(payload)
            self._by_id[Path(key).name] = bytes(payload)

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
        if child.is_file() and "wids-cache" not in child.parts:
            total += child.stat().st_size
    return total


def _reject_aes(mode: str) -> None:
    if mode == "aes-256-gcm":
        raise _EncryptionUnsupported("wids has no aes-256-gcm container")
    if mode != "plain":
        raise RuntimeError(f"unsupported encryption_mode: {mode}")


class _EncryptionUnsupported(RuntimeError):
    """Raised when a present adapter has no AES-256-GCM container."""
