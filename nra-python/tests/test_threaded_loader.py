"""
Unit and integration tests for NRAThreadedDataLoader.

Verifies correct batch retrieval, fallback behavior under GIL,
and execution of ThreadPoolExecutor tasks.
"""

import os
import sys
import pytest
try:
    import torch
except ImportError:
    pytest.skip("torch extra not available", allow_module_level=True)
from torch.utils.data import DataLoader, SequentialSampler

# Ensure nra-python modules are on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nra_datasets.pure_python_reader import PurePythonBetaWriter, mock_nra_module

try:
    import nra
except ImportError:
    mock_nra_module()
    import nra

from nra_datasets.pytorch import NRAMapDataset, NRAIterableDataset
from nra_datasets.threaded_loader import NRAThreadedDataLoader, is_gil_disabled


@pytest.fixture
def test_archive(tmp_path):
    """Create a temporary NRA archive with 7 files containing deterministic contents."""
    archive_path = str(tmp_path / "test_loader.nra")
    writer = PurePythonBetaWriter(archive_path, raw_mode=True)
    test_data = {}
    for i in range(7):
        fid = f"sample_{i}.bin"
        # Store index as the first byte to easily verify contents
        data = bytes([i]) + os.urandom(63)
        writer.write_file(fid, data)
        test_data[fid] = data
    writer.close()
    return archive_path, test_data


def test_is_gil_disabled_type():
    """Verify is_gil_disabled returns a boolean."""
    val = is_gil_disabled()
    assert isinstance(val, bool)


def test_threaded_loader_map_dataset_force(test_archive):
    """Verify NRAThreadedDataLoader loads all batches correctly from MapDataset."""
    path, test_data = test_archive
    ds = NRAMapDataset(path, return_tensors=True)

    # Force=True to bypass GIL check in standard interpreter
    loader = ds.to_threaded_loader(batch_size=2, num_workers=2, force=True, drop_last=False)
    assert isinstance(loader, NRAThreadedDataLoader)

    batches = list(loader)
    # 7 samples, batch_size=2 => 4 batches (sizes: 2, 2, 2, 1)
    assert len(batches) == 4
    
    # Verify contents
    all_loaded_bytes = []
    for batch in batches:
        fids, tensors = batch
        assert len(fids) in (1, 2)
        assert len(tensors) == len(fids)
        for fid, t in zip(fids, tensors):
            original = test_data[fid]
            assert bytes(t.tolist()) == original
            all_loaded_bytes.append(original)

    assert len(all_loaded_bytes) == 7


def test_threaded_loader_iterable_dataset_force(test_archive):
    """Verify NRAThreadedDataLoader loads all batches correctly from NRAIterableDataset."""
    path, test_data = test_archive
    ds = NRAIterableDataset(path, return_tensors=True, shuffle_mode=None)

    loader = ds.to_threaded_loader(batch_size=2, num_workers=2, force=True, drop_last=False)
    assert isinstance(loader, NRAThreadedDataLoader)

    batches = list(loader)
    # 7 samples, batch_size=2 => 4 batches
    assert len(batches) == 4

    all_loaded_bytes = []
    for batch in batches:
        fids, tensors = batch
        assert len(fids) in (1, 2)
        for fid, t in zip(fids, tensors):
            original = test_data[fid]
            assert bytes(t.tolist()) == original
            all_loaded_bytes.append(original)

    assert len(all_loaded_bytes) == 7


def test_threaded_loader_fallback_behavior(test_archive):
    """Verify that to_threaded_loader falls back to standard DataLoader by default when GIL is active."""
    path, _ = test_archive
    ds = NRAMapDataset(path)

    # If GIL is active (typically true for pytest run), should return PyTorch DataLoader
    if not is_gil_disabled():
        loader = ds.to_threaded_loader(batch_size=2, num_workers=2, force=False)
        assert isinstance(loader, DataLoader)
        assert not isinstance(loader, NRAThreadedDataLoader)
    else:
        # If running in no-GIL, should return NRAThreadedDataLoader
        loader = ds.to_threaded_loader(batch_size=2, num_workers=2, force=False)
        assert isinstance(loader, NRAThreadedDataLoader)


def test_threaded_loader_iterable_fallback_behavior(test_archive):
    """Verify NRAIterableDataset falls back to standard DataLoader by default when GIL is active."""
    path, _ = test_archive
    ds = NRAIterableDataset(path)

    if not is_gil_disabled():
        loader = ds.to_threaded_loader(batch_size=2, num_workers=2, force=False)
        assert isinstance(loader, DataLoader)
        assert not isinstance(loader, NRAThreadedDataLoader)
    else:
        loader = ds.to_threaded_loader(batch_size=2, num_workers=2, force=False)
        assert isinstance(loader, NRAThreadedDataLoader)


def test_threaded_loader_drop_last_map(test_archive):
    """Verify drop_last drops incomplete final batch in MapDataset mode."""
    path, _ = test_archive
    ds = NRAMapDataset(path)

    loader = ds.to_threaded_loader(batch_size=3, num_workers=2, force=True, drop_last=True)
    batches = list(loader)
    # 7 samples, batch_size=3, drop_last=True => 2 batches of 3
    assert len(batches) == 2
    for batch in batches:
        fids, _ = batch
        assert len(fids) == 3


def test_threaded_loader_drop_last_iterable(test_archive):
    """Verify drop_last drops incomplete final batch in IterableDataset mode."""
    path, _ = test_archive
    ds = NRAIterableDataset(path)

    loader = ds.to_threaded_loader(batch_size=3, num_workers=2, force=True, drop_last=True)
    batches = list(loader)
    assert len(batches) == 2
    for batch in batches:
        fids, _ = batch
        assert len(fids) == 3


def test_threaded_loader_custom_collate(test_archive):
    """Verify custom collate function is executed correctly."""
    path, _ = test_archive
    ds = NRAMapDataset(path, return_tensors=True)

    def custom_collate(batch):
        # batch is a list of (file_id, tensor) tuples
        fids = [item[0] for item in batch]
        # Just return the file ids list
        return fids

    loader = ds.to_threaded_loader(batch_size=2, num_workers=1, force=True, collate_fn=custom_collate)
    batches = list(loader)
    assert len(batches) == 4
    assert isinstance(batches[0], list)
    assert len(batches[0]) == 2
    assert isinstance(batches[0][0], str)


def test_threaded_loader_sampler(test_archive):
    """Verify custom sampler is used for NRAMapDataset."""
    path, _ = test_archive
    ds = NRAMapDataset(path)
    # Sample only indices 1, 3, 5
    sampler = [1, 3, 5]

    loader = ds.to_threaded_loader(batch_size=1, num_workers=1, force=True, sampler=sampler)
    batches = list(loader)
    assert len(batches) == 3
    fids = [b[0][0] for b in batches]
    expected_fids = [ds.file_ids[1], ds.file_ids[3], ds.file_ids[5]]
    assert fids == expected_fids
