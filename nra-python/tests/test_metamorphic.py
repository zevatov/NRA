import os
import unittest
import tempfile
import time
import shutil
import pytest
try:
    import torch  # noqa: F401
except ImportError:
    pytest.skip("torch extra not available", allow_module_level=True)
import nra
from nra_datasets.pytorch import NRAMapDataset, NRAIterableDataset
from nra_datasets.metamorphic import MetamorphicManager

class TestMetamorphicCodec(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.archive_path = os.path.join(self.temp_dir, "test_metamorphic.nra")
        self.hot_dir = os.path.join(self.temp_dir, "hot_cache")
        
        # Create a test archive with 10 files (small size to map to standard blocks)
        writer = nra.BetaWriter()
        writer.set_name("test_metamorphic_archive")
        writer.set_codec("zstd")
        
        self.file_ids = [f"file_{i}.bin" for i in range(10)]
        self.test_data = {}
        for fid in self.file_ids:
            data = bytes([ord(fid[-5])] * 4096)  # 4 KB files
            self.test_data[fid] = data
            writer.add_file(fid, data)
        writer.save(self.archive_path)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def _wait_for_writes(self, manager, timeout=5.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with manager._lock:
                if not manager._active_writes:
                    break
            time.sleep(0.02)

    def test_metamorphic_manager_basic(self):
        # Retrieve archive UUID
        archive = nra.BetaArchive(self.archive_path)
        uuid_str = archive.uuid()
        
        manager = MetamorphicManager(
            archive_path=self.archive_path,
            archive_uuid=uuid_str,
            hot_cache_dir=self.hot_dir,
            codec="raw"
        )
        
        # Verify block isn't hot yet
        block_offset = archive.get_file_block_offset("file_0.bin")
        self.assertIsNotNone(block_offset)
        self.assertFalse(manager.is_block_hot(block_offset))
        
        # Read block decompressed from Rust and save it via metamorphic manager
        block_data = archive.read_block_decompressed(block_offset)
        manager.write_hot_block_async(block_offset, block_data)
        
        self._wait_for_writes(manager)
        
        # Verify block is now hot and can be read
        self.assertTrue(manager.is_block_hot(block_offset))
        read_data = manager.read_hot_block(block_offset)
        self.assertEqual(read_data, block_data)
        
        manager.shutdown()

    def test_map_dataset_metamorphic_lazy(self):
        # Initialize NRAMapDataset with auto_metamorphic enabled
        dataset = NRAMapDataset(
            self.archive_path,
            auto_metamorphic=True,
            hot_cache_dir=self.hot_dir,
            return_tensors=False
        )
        
        # First epoch: read all files (triggers background caching)
        dataset.set_epoch(1)
        for i in range(len(self.file_ids)):
            fid, data = dataset[i]
            self.assertEqual(data, self.test_data[fid])
            
        # Wait for background pool writes to complete
        self.assertIsNotNone(dataset._metamorphic_manager)
        self._wait_for_writes(dataset._metamorphic_manager)
        
        # Verify at least one block was cached
        block_offset = dataset._archive.get_file_block_offset("file_0.bin")
        self.assertTrue(dataset._metamorphic_manager.is_block_hot(block_offset))
        
        # Second epoch: intercept and read from hot block
        dataset.set_epoch(2)
        for i in range(len(self.file_ids)):
            fid, data = dataset[i]
            self.assertEqual(data, self.test_data[fid])

    def test_iterable_dataset_metamorphic_lazy(self):
        # Initialize NRAIterableDataset with auto_metamorphic enabled
        dataset = NRAIterableDataset(
            self.archive_path,
            auto_metamorphic=True,
            hot_cache_dir=self.hot_dir,
            return_tensors=False,
            shuffle_mode=None
        )
        
        # First epoch: iterate and trigger background caching
        dataset.set_epoch(1)
        for fid, data in dataset:
            self.assertEqual(data, self.test_data[fid])
            
        self.assertIsNotNone(dataset._metamorphic_manager)
        self._wait_for_writes(dataset._metamorphic_manager)
        
        # Second epoch: iterate (intercepts blocks)
        dataset.set_epoch(2)
        for fid, data in dataset:
            self.assertEqual(data, self.test_data[fid])

    def test_fallback_when_hot_block_missing(self):
        dataset = NRAMapDataset(
            self.archive_path,
            auto_metamorphic=True,
            hot_cache_dir=self.hot_dir,
            return_tensors=False
        )
        
        # Epoch 1: triggers caching
        dataset.set_epoch(1)
        _, _ = dataset[0]
        self._wait_for_writes(dataset._metamorphic_manager)
        
        # Verify block is hot
        block_offset = dataset._archive.get_file_block_offset("file_0.bin")
        self.assertTrue(dataset._metamorphic_manager.is_block_hot(block_offset))
        
        # Manually delete cached block file to simulate missing/corrupt hot cache
        hot_path = dataset._metamorphic_manager.get_hot_block_path(block_offset)
        os.remove(hot_path)
        
        # Epoch 2: should gracefully fallback to standard read
        dataset.set_epoch(2)
        fid, data = dataset[0]
        self.assertEqual(data, self.test_data[fid])

if __name__ == "__main__":
    unittest.main()
