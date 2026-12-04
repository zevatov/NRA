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

try:
    import torch
except ImportError:
    pytest.skip("torch extra not available", allow_module_level=True)
from nra_datasets.pytorch import NRAMapDataset
from nra_datasets.pytorch_ddp import NRADistributedSampler


class SizedDataset:
    """Minimal map-style dataset used for sampler edge-case tests."""

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size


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


class TestSamplerEdgeCases:
    """Validate distributed padding and invalid-argument behavior."""

    @pytest.mark.parametrize("shuffle", [False, True])
    @pytest.mark.parametrize("drop_last", [False, True])
    @pytest.mark.parametrize("seed,epoch", [(42, 0), (17, 3)])
    @pytest.mark.parametrize(
        "size,num_replicas",
        [(0, 4), (1, 4), (2, 7), (3, 5), (5, 3), (8, 4), (7, 1)],
    )
    def test_shards_match_global_epoch_order(
        self, size, num_replicas, seed, epoch, drop_last, shuffle
    ):
        dataset = SizedDataset(size)
        order = (
            nra.DeterministicSampler(seed, size).permutation(epoch)
            if shuffle else list(range(size))
        )
        samples = (
            size // num_replicas if drop_last
            else (size + num_replicas - 1) // num_replicas
        )
        padded_size = samples * num_replicas
        # Independent oracle: positions in the virtual cyclic global order.
        expected_order = [order[pos % size] for pos in range(padded_size)]
        shards = []
        for rank in range(num_replicas):
            sampler = NRADistributedSampler(
                dataset, num_replicas=num_replicas, rank=rank,
                shuffle=shuffle, seed=seed, drop_last=drop_last,
            )
            sampler.set_epoch(epoch)
            actual = list(sampler)
            expected = expected_order[rank::num_replicas]
            assert actual == expected
            assert len(sampler) == len(actual) == samples
            assert all(0 <= index < size for index in actual)
            assert list(sampler) == actual
            twin = NRADistributedSampler(
                dataset, num_replicas=num_replicas, rank=rank,
                shuffle=shuffle, seed=seed, drop_last=drop_last,
            )
            twin.set_epoch(epoch)
            assert list(twin) == actual
            if not shuffle:
                # torch uses a different RNG, but sequential semantics match.
                reference = torch.utils.data.DistributedSampler(
                    dataset, num_replicas=num_replicas, rank=rank,
                    shuffle=False, drop_last=drop_last,
                )
                assert actual == list(reference)
            shards.append(actual)
        interleaved = [
            index for batch in zip(*shards) for index in batch
        ]
        assert interleaved == expected_order
        if not drop_last:
            assert set(interleaved) == set(range(size))
        else:
            assert len(set(interleaved)) == padded_size

    def test_non_divisible_padding_repeats_global_prefix(self):
        shards = [
            list(NRADistributedSampler(
                SizedDataset(5), num_replicas=3, rank=rank, shuffle=False
            ))
            for rank in range(3)
        ]
        assert shards == [[0, 3], [1, 4], [2, 0]]

    @pytest.mark.parametrize("drop_last", [False, True])
    def test_empty_dataset_returns_empty_shards(self, drop_last):
        samplers = [
            NRADistributedSampler(
                SizedDataset(0),
                num_replicas=4,
                rank=rank,
                shuffle=False,
                drop_last=drop_last,
            )
            for rank in range(4)
        ]

        assert all(len(sampler) == 0 for sampler in samplers)
        assert all(list(sampler) == [] for sampler in samplers)

    def test_world_size_larger_than_dataset_uses_global_padding(self):
        samplers = [
            NRADistributedSampler(
                SizedDataset(1),
                num_replicas=4,
                rank=rank,
                shuffle=False,
            )
            for rank in range(4)
        ]

        assert [list(sampler) for sampler in samplers] == [[0], [0], [0], [0]]

    def test_padding_matches_global_order_for_non_divisible_dataset(self):
        samplers = [
            NRADistributedSampler(
                SizedDataset(3),
                num_replicas=5,
                rank=rank,
                shuffle=False,
            )
            for rank in range(5)
        ]

        assert [list(sampler) for sampler in samplers] == [
            [0], [1], [2], [0], [1]
        ]

    def test_drop_last_discards_global_tail(self):
        samplers = [
            NRADistributedSampler(
                SizedDataset(3),
                num_replicas=2,
                rank=rank,
                shuffle=False,
                drop_last=True,
            )
            for rank in range(2)
        ]

        assert [list(sampler) for sampler in samplers] == [[0], [1]]

    @pytest.mark.parametrize(
        ("num_replicas", "rank", "message"),
        [
            (0, 0, "world_size"),
            (-1, 0, "world_size"),
            (4, 4, "rank"),
            (4, 9, "rank"),
            (4, -1, "rank"),
        ],
    )
    def test_invalid_distribution_arguments_raise_value_error(
        self, num_replicas, rank, message
    ):
        with pytest.raises(ValueError, match=message):
            NRADistributedSampler(
                SizedDataset(1),
                num_replicas=num_replicas,
                rank=rank,
            )


class TestCoreSamplerValidation:
    """Native shard entry points reject invalid distribution arguments."""

    @pytest.mark.parametrize("method", ["shard", "shard_block_window"])
    @pytest.mark.parametrize("size", [0, 1])
    @pytest.mark.parametrize("rank,world_size", [(0, 0), (4, 4), (8, 4)])
    def test_invalid_shard_arguments(self, method, size, rank, world_size):
        sampler = nra.DeterministicSampler(42, size)
        kwargs = {"window_size": 2, "files_per_block": 2} if (
            method == "shard_block_window"
        ) else {}
        with pytest.raises(ValueError, match="world_size|rank"):
            getattr(sampler, method)(0, rank, world_size, **kwargs)

    @pytest.mark.parametrize("window_size,files_per_block", [(0, 1), (1, 0)])
    def test_invalid_block_window_arguments(
        self, window_size, files_per_block
    ):
        sampler = nra.DeterministicSampler(42, 1)
        with pytest.raises(ValueError, match="window_size"):
            sampler.shard_block_window(
                0, 0, 1, window_size, files_per_block
            )

    @pytest.mark.parametrize("size", [0, 1, 3, 8])
    def test_native_shards_are_unpadded_strides(self, size):
        sampler = nra.DeterministicSampler(42, size)
        order = sampler.permutation(3)
        for rank in range(5):
            assert sampler.shard(3, rank, 5) == order[rank::5]


class TestSamplerFallback:
    """Use the real fallback sampler without leaking its module into tests."""

    def test_fallback_padding_and_validation(self, monkeypatch):
        from nra_datasets import pytorch_ddp

        with monkeypatch.context() as context:
            context.setitem(sys.modules, "nra", nra)
            mock_nra_module()
            fallback = sys.modules["nra"]
            context.setattr(pytorch_ddp, "nra", fallback)
            order = fallback.DeterministicSampler(17, 3).permutation(2)
            for rank in range(5):
                sampler = NRADistributedSampler(
                    SizedDataset(3), num_replicas=5, rank=rank,
                    shuffle=True, seed=17,
                )
                sampler.set_epoch(2)
                assert list(sampler) == [order[rank % 3]]
            with pytest.raises(ValueError, match="world_size"):
                fallback.DeterministicSampler(42, 1).shard(0, 0, 0)
            with pytest.raises(ValueError, match="rank"):
                fallback.DeterministicSampler(42, 1).shard(0, 4, 4)
            with pytest.raises(ValueError, match="window_size"):
                fallback.DeterministicSampler(42, 1).shard_block_window(
                    0, 0, 1, 0, 1
                )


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
