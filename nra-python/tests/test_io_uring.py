import os
import unittest
import tempfile
import pytest
try:
    import torch
except ImportError:
    pytest.skip("torch extra not available", allow_module_level=True)
import nra
from nra_datasets.pytorch import NRAMapDataset, NRAIterableDataset

class TestIoUringIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.archive_path = os.path.join(self.temp_dir, "test_io_uring.nra")
        
        # Create a test archive with some files
        writer = nra.BetaWriter()
        writer.set_name("test_io_uring_dataset")
        writer.set_codec("zstd")
        writer.set_zstd_level(3)
        
        self.test_data = {}
        for i in range(10):
            file_id = f"file_{i}.bin"
            data = bytes([i % 256] * 1024)  # 1 KB of repeating values
            self.test_data[file_id] = data
            writer.add_file(file_id, data)
            
        writer.save(self.archive_path)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_beta_archive_with_io_uring(self):
        # Directly test BetaArchive instantiation with use_io_uring=True
        archive = nra.BetaArchive(self.archive_path, use_io_uring=True)
        self.assertEqual(len(archive.file_ids()), 10)
        
        for file_id, expected_data in self.test_data.items():
            actual_data = archive.read_file(file_id)
            self.assertEqual(actual_data, expected_data)

    def test_map_dataset_with_io_uring(self):
        # Instantiate dataset with use_io_uring enabled
        dataset = NRAMapDataset(
            self.archive_path,
            use_io_uring=True,
            return_tensors=True,
        )
        
        self.assertEqual(len(dataset), 10)
        
        # Verify we can read all files and they match
        for idx in range(len(dataset)):
            file_id, tensor_data = dataset[idx]
            self.assertTrue(file_id in self.test_data)
            self.assertTrue(isinstance(tensor_data, torch.Tensor))
            
            # Check content matches
            self.assertEqual(tensor_data.cpu().numpy().tobytes(), self.test_data[file_id])

    def test_iterable_dataset_with_io_uring(self):
        # Instantiate iterable dataset with use_io_uring enabled
        dataset = NRAIterableDataset(
            self.archive_path,
            use_io_uring=True,
            return_tensors=True,
            shuffle_mode="global",
        )
        
        read_data = {}
        for file_id, tensor_data in dataset:
            self.assertTrue(file_id in self.test_data)
            self.assertTrue(isinstance(tensor_data, torch.Tensor))
            read_data[file_id] = tensor_data.cpu().numpy().tobytes()
            
        self.assertEqual(len(read_data), 10)
        for file_id, data in self.test_data.items():
            self.assertEqual(read_data[file_id], data)

if __name__ == "__main__":
    unittest.main()
