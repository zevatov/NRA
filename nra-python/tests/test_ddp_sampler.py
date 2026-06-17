"""
DDP Sampler tests for NRADistributedSampler.

Tests deterministic sharding, non-overlap guarantees, full coverage,
epoch permutation, and drop_last behavior.

All tests run without GPU or distributed init by using num_replicas/rank explicitly.
"""

import os
import sys
import math
import pickle
import tempfile
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nra_datasets.pure_python_reader import PurePythonBetaWriter, mock_nra_module

try:
    import nra
except ImportError:
    mock_nra_module()
    import nra

import torch
from nra_datasets.pytorch import NRAMapDataset
from nra_datasets.pytorch_ddp import NRADistributedSampler


# ──────────────────────────── Fixtures ────────────────────────────


@pytest.fixture
def archive_100(tmp_path):
    """Create a 100-file NRA archive for sampler tests."""
    archive_path = str(tmp_path / "ddp_test.nra")
    writer = PurePythonBetaWriter(archive_path, raw_mode=True)
    for i in range(100):
        writer.write_file(f"file_{i:04d}.bin", os.urandom(64))
    writer.close()
    return archive_path


@pytest.fixture
def dataset_100(archive_100):
    """Return a 100-element NRAMapDataset."""
    return NRAMapDataset(archive_100, return_tensors=False)


# ──────────────────────────── Tests ───────────────────────────────


class TestShardDeterminism:
    """Repeated calls with the same epoch/rank/world_size produce identical indices."""

    def test_same_epoch_same_result(self, dataset_100):
        sampler = NRADistributedSampler(
            dataset_100, num_replicas=4, rank=0, shuffle=True, seed=42
        )
        sampler.set_epoch(0)
        run1 = list(iter(sampler))
        sampler.set_epoch(0)
        run2 = list(iter(sampler))
        assert run1 == run2

    def test_same_across_instances(self, dataset_100):
        """Two separate sampler instances with same params produce same indices."""
        s1 = NRADistributedSampler(
            dataset_100, num_replicas=4, rank=1, shuffle=True, seed=42
        )
        s2 = NRADistributedSampler(
            dataset_100, num_replicas=4, rank=1, shuffle=True, seed=42
        )
        s1.set_epoch(3)
        s2.set_epoch(3)
        assert list(iter(s1)) == list(iter(s2))


class TestShardNoOverlap:
    """Shards from different ranks must not contain overlapping indices."""

    def test_no_overlap_2_replicas(self, dataset_100):
        samplers = [
            NRADistributedSampler(
                dataset_100, num_replicas=2, rank=r, shuffle=True, seed=42
            )
            for r in range(2)
        ]
        for s in samplers:
            s.set_epoch(0)
        sets = [set(iter(s)) for s in samplers]
        assert sets[0] & sets[1] == set()

    def test_no_overlap_4_replicas(self, dataset_100):
        num_replicas = 4
        samplers = [
            NRADistributedSampler(
                dataset_100, num_replicas=num_replicas, rank=r,
                shuffle=True, seed=42, drop_last=True
            )
            for r in range(num_replicas)
        ]
        for s in samplers:
            s.set_epoch(1)
        index_lists = [list(iter(s)) for s in samplers]
        # Each index list must be disjoint from all others
        for i in range(num_replicas):
            for j in range(i + 1, num_replicas):
                overlap = set(index_lists[i]) & set(index_lists[j])
                assert overlap == set(), f"Ranks {i} and {j} overlap: {overlap}"


class TestShardFullCoverage:
    """Union of all shard indices must cover the full dataset (when drop_last=False)."""

    def test_union_equals_full_dataset(self, dataset_100):
        num_replicas = 3
        samplers = [
            NRADistributedSampler(
                dataset_100, num_replicas=num_replicas, rank=r,
                shuffle=True, seed=42, drop_last=False
            )
            for r in range(num_replicas)
        ]
        for s in samplers:
            s.set_epoch(0)
        all_indices = []
        for s in samplers:
            all_indices.extend(iter(s))
        # All original dataset indices must appear at least once
        full_set = set(range(len(dataset_100)))
        assert full_set.issubset(set(all_indices))


class TestSetEpoch:
    """Different epochs must produce different permutations."""

    def test_different_epochs_different_order(self, dataset_100):
        sampler = NRADistributedSampler(
            dataset_100, num_replicas=2, rank=0, shuffle=True, seed=42
        )
        sampler.set_epoch(0)
        epoch0 = list(iter(sampler))
        sampler.set_epoch(1)
        epoch1 = list(iter(sampler))
        # Very unlikely to be identical with shuffle=True and different epochs
        assert epoch0 != epoch1

    def test_no_shuffle_same_across_epochs(self, dataset_100):
        """With shuffle=False, order should be the same regardless of epoch."""
        sampler = NRADistributedSampler(
            dataset_100, num_replicas=2, rank=0, shuffle=False, seed=42
        )
        sampler.set_epoch(0)
        e0 = list(iter(sampler))
        sampler.set_epoch(5)
        e5 = list(iter(sampler))
        assert e0 == e5


class TestDropLast:
    """drop_last=True must truncate to perfectly divisible count."""

    def test_drop_last_exact_count(self, dataset_100):
        num_replicas = 3
        sampler = NRADistributedSampler(
            dataset_100, num_replicas=num_replicas, rank=0,
            shuffle=True, seed=42, drop_last=True
        )
        expected_per_replica = 100 // num_replicas  # 33
        assert len(sampler) == expected_per_replica
        indices = list(iter(sampler))
        assert len(indices) == expected_per_replica

    def test_no_drop_last_pads(self, dataset_100):
        """Without drop_last, each replica gets ceil(N/replicas) samples."""
        num_replicas = 3
        sampler = NRADistributedSampler(
            dataset_100, num_replicas=num_replicas, rank=0,
            shuffle=True, seed=42, drop_last=False
        )
        expected_per_replica = math.ceil(100 / num_replicas)  # 34
        assert len(sampler) == expected_per_replica
        indices = list(iter(sampler))
        assert len(indices) == expected_per_replica


class TestSamplerPickle:
    """DDP sampler must survive pickle roundtrip."""

    def test_pickle_roundtrip(self, dataset_100):
        sampler = NRADistributedSampler(
            dataset_100, num_replicas=2, rank=0, shuffle=True, seed=42
        )
        sampler.set_epoch(7)
        blob = pickle.dumps(sampler)
        restored = pickle.loads(blob)
        restored.set_epoch(7)
        assert list(iter(sampler)) == list(iter(restored))
