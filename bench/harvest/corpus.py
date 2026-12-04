"""Deterministic harvest-fixture-v1 corpus.

Payload for index i is:

    b"NRA-FIXTURE-v1\\n" || i.to_bytes(4, "little") || bytes([i % 251]) * (64 + i)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

SLICE = "local-fixture-v1"
SCHEMA_VERSION = 1
CORPUS_ID = "harvest-fixture-v1"
N_SAMPLES = 32
FIXTURE_KEY = bytes((0x42,)) * 32
ENCRYPTION_MODES = ("plain", "aes-256-gcm")
PATTERNS = ("sequential", "pinned_access")
PASSES = ("cold", "warm")
CACHE_SCOPE = "process"
STEP_DEFINITION = "read_and_verify"

PINNED_INDICES = (
    31,
    0,
    15,
    7,
    23,
    3,
    19,
    11,
    27,
    5,
    21,
    9,
    25,
    1,
    17,
    13,
    29,
    4,
    20,
    8,
    24,
    2,
    18,
    10,
    26,
    6,
    22,
    12,
    28,
    14,
    30,
    16,
)

if len(FIXTURE_KEY) != 32:
    raise RuntimeError("fixture key must be 32 bytes")
if sorted(PINNED_INDICES) != list(range(N_SAMPLES)):
    raise RuntimeError("pinned_access indices are not a permutation of 0..31")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    size: int
    sha256: str
    payload: bytes


@dataclass(frozen=True)
class Corpus:
    formula_id: str
    corpus_digest: str
    samples: tuple[Sample, ...]
    root: Path | None

    def manifest_json(self) -> dict:
        return {
            "corpus_digest": self.corpus_digest,
            "formula_id": self.formula_id,
            "samples": [sample_record(sample) for sample in self.samples],
        }

    def by_id(self) -> dict[str, Sample]:
        return {sample.sample_id: sample for sample in self.samples}

    def mean_size(self) -> float:
        if len(self.samples) != N_SAMPLES:
            raise RuntimeError("corpus must contain 32 samples")
        return sum(sample.size for sample in self.samples) / float(N_SAMPLES)


def sample_id_for(index: int) -> str:
    if index < 0 or index >= N_SAMPLES:
        raise ValueError(f"sample index out of range: {index}")
    return f"s{index:02d}"


def payload_for(index: int) -> bytes:
    if index < 0 or index >= N_SAMPLES:
        raise ValueError(f"sample index out of range: {index}")
    prefix = b"NRA-FIXTURE-v1\n" + index.to_bytes(4, "little")
    return prefix + bytes((index % 251,)) * (64 + index)


def build_samples() -> tuple[Sample, ...]:
    samples: list[Sample] = []
    for index in range(N_SAMPLES):
        payload = payload_for(index)
        samples.append(
            Sample(
                sample_id=sample_id_for(index),
                size=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
                payload=payload,
            )
        )
    return tuple(samples)


def sample_record(sample: Sample) -> dict:
    return {
        "sample_id": sample.sample_id,
        "sha256": sample.sha256,
        "size": sample.size,
    }


def corpus_digest(samples: tuple[Sample, ...] | list[Sample]) -> str:
    hasher = hashlib.sha256()
    ordered = sorted(samples, key=lambda sample: sample.sample_id)
    for sample in ordered:
        hasher.update(sample.sample_id.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(sample.sha256.encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def make_corpus() -> Corpus:
    samples = build_samples()
    return Corpus(
        formula_id=CORPUS_ID,
        corpus_digest=corpus_digest(samples),
        samples=samples,
        root=None,
    )


def write_corpus(directory: Path) -> Corpus:
    directory.mkdir(parents=True, exist_ok=True)
    samples = build_samples()
    for sample in samples:
        target = directory / sample.sample_id
        target.write_bytes(sample.payload)
        written = target.read_bytes()
        if written != sample.payload:
            raise RuntimeError(f"corpus file mismatch for {sample.sample_id}")
    return Corpus(
        formula_id=CORPUS_ID,
        corpus_digest=corpus_digest(samples),
        samples=samples,
        root=directory,
    )


def pattern_ids(pattern: str) -> list[str]:
    if pattern == "sequential":
        return [sample_id_for(index) for index in range(N_SAMPLES)]
    if pattern == "pinned_access":
        return [sample_id_for(index) for index in PINNED_INDICES]
    raise ValueError(f"unknown pattern: {pattern}")


def load_payload(corpus: Corpus, sample_id: str) -> bytes:
    if corpus.root is None:
        raise RuntimeError("corpus has not been written to disk")
    path = corpus.root / sample_id
    if not path.is_file():
        raise FileNotFoundError(f"missing corpus file: {sample_id}")
    return path.read_bytes()
