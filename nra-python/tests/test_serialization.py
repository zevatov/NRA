"""
Serialization tests for NRA Dataset and Sampler classes.

Verifies pickle roundtrip safety, fork-safe lazy initialization,
and proper exclusion of non-serializable Rust/GPU/eBPF fields.
"""

import os
import sys
import pickle
import tempfile
import pytest

# Ensure pure_python_reader mock is available before importing pytorch modules
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nra_datasets.pure_python_reader import (
    PurePythonBetaWriter,
    PurePythonBetaReader,
    mock_nra_module,
    encode_varint,
    decode_varint,
)

# Install mock nra module if Rust extension is not available
try:
    import nra
except ImportError:
    mock_nra_module()
    import nra

try:
    import torch
except ImportError:
    pytest.skip("torch extra not available", allow_module_level=True)
from nra_datasets.pytorch import NRAMapDataset, NRAIterableDataset


# ──────────────────────────── Fixtures ────────────────────────────


@pytest.fixture
def small_archive(tmp_path):
    """Create a minimal NRA archive with 5 files using the pure-Python writer."""
    archive_path = str(tmp_path / "test_serial.nra")
    writer = PurePythonBetaWriter(archive_path, raw_mode=True)
    test_data = {}
    for i in range(5):
        fid = f"sample_{i:03d}.bin"
        data = os.urandom(128)
        writer.write_file(fid, data)
        test_data[fid] = data
    writer.close()
    return archive_path, test_data


# ──────────────────── NRAMapDataset pickle tests ──────────────────


class TestMapDatasetSerialization:
    """Pickle roundtrip tests for NRAMapDataset."""

    def test_pickle_roundtrip(self, small_archive):
        """NRAMapDataset must survive a pickle dump/load cycle."""
        path, _ = small_archive
        ds = NRAMapDataset(path, return_tensors=False)
        blob = pickle.dumps(ds)
        ds2 = pickle.loads(blob)
        assert len(ds2) == len(ds)
        assert ds2.archive_path == ds.archive_path

    def test_getstate_nullifies_archive(self, small_archive):
        """__getstate__ must set _archive to None so it is not pickled."""
        path, _ = small_archive
        ds = NRAMapDataset(path)
        # Force archive initialization
        _ = ds._get_archive()
        state = ds.__getstate__()
        assert state["_archive"] is None

    def test_getstate_nullifies_ebpf(self, small_archive):
        """__getstate__ must nullify _ebpf_prefetcher and reset _ebpf_fd."""
        path, _ = small_archive
        ds = NRAMapDataset(path, use_ebpf=True)
        state = ds.__getstate__()
        assert state["_ebpf_prefetcher"] is None
        assert state["_ebpf_fd"] == -1

    def test_getstate_nullifies_markov(self, small_archive):
        """__getstate__ must nullify _markov_predictor."""
        path, _ = small_archive
        ds = NRAMapDataset(path)
        state = ds.__getstate__()
        assert state["_markov_predictor"] is None

    def test_getstate_clears_gpu_cache(self, small_archive):
        """__getstate__ must reset _gpu_cached_blocks to empty set."""
        path, _ = small_archive
        ds = NRAMapDataset(path, use_gpu_decompress=True)
        ds._gpu_cached_blocks.add(12345)
        state = ds.__getstate__()
        assert state["_gpu_cached_blocks"] == set()

    def test_setstate_reconstructs_lazy_fields(self, small_archive):
        """__setstate__ must restore all lazy fields to safe defaults."""
        path, _ = small_archive
        ds = NRAMapDataset(path)
        blob = pickle.dumps(ds)
        ds2 = pickle.loads(blob)
        assert ds2._archive is None
        assert ds2._markov_predictor is None
        assert ds2._ebpf_prefetcher is None
        assert ds2._ebpf_fd == -1
        assert ds2._gpu_cached_blocks == set()

    def test_pickle_then_read(self, small_archive):
        """After pickle roundtrip, dataset must still be able to read files."""
        path, test_data = small_archive
        ds = NRAMapDataset(path, return_tensors=False)
        blob = pickle.dumps(ds)
        ds2 = pickle.loads(blob)
        file_id, data = ds2[0]
        assert file_id in test_data
        assert data == test_data[file_id]


# ──────────────── NRAIterableDataset pickle tests ─────────────────


class TestIterableDatasetSerialization:
    """Pickle roundtrip tests for NRAIterableDataset."""

    def test_pickle_roundtrip(self, small_archive):
        """NRAIterableDataset must survive pickle dump/load."""
        path, _ = small_archive
        ds = NRAIterableDataset(path, return_tensors=False, shuffle_mode=None)
        blob = pickle.dumps(ds)
        ds2 = pickle.loads(blob)
        assert ds2.source == ds.source
        assert len(ds2.file_ids) == len(ds.file_ids)

    def test_getstate_nullifies_sampler(self, small_archive):
        """__getstate__ must nullify _sampler (Rust DeterministicSampler)."""
        path, _ = small_archive
        ds = NRAIterableDataset(path, shuffle_mode=None)
        state = ds.__getstate__()
        assert state["_sampler"] is None

    def test_setstate_recreates_sampler(self, small_archive):
        """__setstate__ must reconstruct a working _sampler."""
        path, _ = small_archive
        ds = NRAIterableDataset(path, shuffle_mode=None)
        blob = pickle.dumps(ds)
        ds2 = pickle.loads(blob)
        # _sampler should be reconstructed by __setstate__
        assert ds2._sampler is not None

    def test_pickle_then_iterate(self, small_archive):
        """After pickle roundtrip, dataset must still produce samples."""
        path, test_data = small_archive
        ds = NRAIterableDataset(path, return_tensors=False, shuffle_mode=None)
        blob = pickle.dumps(ds)
        ds2 = pickle.loads(blob)
        count = 0
        for file_id, data in ds2:
            assert file_id in test_data
            count += 1
        assert count == len(test_data)


# ─────────────────── Fork-safety simulation test ──────────────────


class TestForkSafety:
    """Simulate fork-safe lazy initialization patterns."""

    def test_archive_not_shared_across_pickle(self, small_archive):
        """
        Simulates DataLoader fork: archive opened in parent must NOT leak
        to child. After pickle roundtrip _archive must be None.
        """
        path, _ = small_archive
        ds = NRAMapDataset(path)
        # Simulate parent opening the archive
        _ = ds._get_archive()
        assert ds._archive is not None

        # Simulate fork via pickle
        blob = pickle.dumps(ds)
        child_ds = pickle.loads(blob)
        assert child_ds._archive is None

        # Child can lazily re-open
        archive = child_ds._get_archive()
        assert archive is not None
