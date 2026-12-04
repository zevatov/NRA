"""FFCV adapter. AES-256-GCM is not part of this format."""

from __future__ import annotations

import importlib
from pathlib import Path

from bench.harvest.corpus import N_SAMPLES, Sample


class FfcvAdapter:
    name = "ffcv"
    import_name = "ffcv"
    required = False

    def supports_encryption(self, mode: str) -> bool:
        return mode == "plain"

    def pack(self, samples: tuple[Sample, ...], directory: Path, mode: str) -> Path:
        _reject_aes(mode)
        if len(samples) != N_SAMPLES:
            raise RuntimeError("ffcv pack requires the 32-sample fixture")
        ffcv = importlib.import_module(self.import_name)
        path = directory / "corpus.beton"
        fields = {
            "payload": ffcv.BytesField(),
            "sample_id": ffcv.BytesField(),
        }
        writer = ffcv.DatasetWriter(str(path), fields, num_workers=1)
        writer.from_indexed_dataset(_Indexed(samples), shuffle_indices=False)
        return path

    def open(self, container: Path, mode: str):
        _reject_aes(mode)
        ffcv = importlib.import_module(self.import_name)
        order = ffcv.loader.OrderOption.SEQUENTIAL
        loader = ffcv.Loader(
            str(container),
            batch_size=1,
            num_workers=1,
            order=order,
            drop_last=False,
            batches_ahead=1,
            os_cache=True,
        )
        return _FfcvReader(loader)

    def container_bytes(self, container: Path) -> int:
        return container.stat().st_size


class _Indexed:
    def __init__(self, samples: tuple[Sample, ...]) -> None:
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int):
        sample = self._samples[index]
        return (sample.payload, sample.sample_id.encode("ascii"))


class _FfcvReader:
    def __init__(self, loader) -> None:
        self._by_id: dict[str, bytes] = {}
        for batch in loader:
            payload_batch, id_batch = batch
            payload = _as_bytes(payload_batch[0])
            sample_id = _as_bytes(id_batch[0]).decode("ascii")
            self._by_id[sample_id] = payload

    def read_sample(self, sample_id: str) -> bytes:
        try:
            return self._by_id[sample_id]
        except KeyError as exc:
            raise KeyError(sample_id) from exc


def _as_bytes(value) -> bytes:
    if isinstance(value, memoryview):
        return value.tobytes()
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    tobytes = getattr(value, "tobytes", None)
    if callable(tobytes):
        return bytes(tobytes())
    return bytes(value)


def _reject_aes(mode: str) -> None:
    if mode == "aes-256-gcm":
        raise _EncryptionUnsupported("ffcv has no aes-256-gcm container")
    if mode != "plain":
        raise RuntimeError(f"unsupported encryption_mode: {mode}")


class _EncryptionUnsupported(RuntimeError):
    """Raised when a present adapter has no AES-256-GCM container."""
