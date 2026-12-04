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

class TestGpuEbpfIntegration(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.archive_path = os.path.join(self.temp_dir, "test_gpu_ebpf.nra")
        
        # Create a test archive with some files
        writer = nra.BetaWriter()
        writer.set_name("test_gpu_ebpf_dataset")
        writer.set_codec("zstd")
        writer.set_zstd_level(3)
        
        # Optional: set encryption key to test GPU decryption kernel logic
        self.key = [0x55] * 32
        writer.set_encryption_key(self.key)
        
        self.test_data = {}
        for i in range(10):
            file_id = f"file_{i}.bin"
            data = bytes([i % 256] * 4096)  # 4 KB of repeating values
            self.test_data[file_id] = data
            writer.add_file(file_id, data)
            
        writer.save(self.archive_path)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_map_dataset_gpu_ebpf(self):
        # Instantiate dataset with GPU decompression and eBPF enabled
        dataset = NRAMapDataset(
            self.archive_path,
            use_gpu_decompress=True,
            use_ebpf=True,
            return_tensors=True,
            prefetch_lookahead=4,
            decryption_key=self.key
        )
        
        self.assertEqual(len(dataset), 10)
        
        # Verify we can read all files and they match
        for idx in range(len(dataset)):
            file_id, tensor_data = dataset[idx]
            self.assertTrue(file_id in self.test_data)
            self.assertTrue(isinstance(tensor_data, torch.Tensor))
            
            # Check content matches
            self.assertEqual(tensor_data.cpu().numpy().tobytes(), self.test_data[file_id])

    def test_iterable_dataset_gpu_ebpf(self):
        # Instantiate iterable dataset
        dataset = NRAIterableDataset(
            self.archive_path,
            use_gpu_decompress=True,
            use_ebpf=True,
            return_tensors=True,
            prefetch_lookahead=4,
            shuffle_mode="global",
            decryption_key=self.key
        )
        
        read_data = {}
        for file_id, tensor_data in dataset:
            self.assertTrue(file_id in self.test_data)
            self.assertTrue(isinstance(tensor_data, torch.Tensor))
            read_data[file_id] = tensor_data.cpu().numpy().tobytes()
            
        self.assertEqual(len(read_data), 10)
        for file_id, data in self.test_data.items():
            self.assertEqual(read_data[file_id], data)

    def test_gpu_ebpf_fd_leak(self):
        import gc
        def get_open_fds_count():
            try:
                if os.path.exists("/dev/fd"):
                    return len(os.listdir("/dev/fd"))
                elif os.path.exists("/proc/self/fd"):
                    return len(os.listdir("/proc/self/fd"))
            except Exception:
                pass
            return None

        gc.collect()
        initial_fds = get_open_fds_count()
        if initial_fds is None:
            self.skipTest("FD tracking not supported on this platform")

        for _ in range(3):
            dataset = NRAIterableDataset(
                self.archive_path,
                use_ebpf=True,
                return_tensors=True,
                prefetch_lookahead=2,
                decryption_key=self.key
            )
            # Run iteration and consume it completely
            list(dataset)
            del dataset
            gc.collect()

        gc.collect()
        final_fds = get_open_fds_count()
        # Verify no file descriptor leakage occurs.
        self.assertLessEqual(final_fds, initial_fds + 1)

    def test_gpu_cache_reset(self):
        dataset = NRAIterableDataset(
            self.archive_path,
            use_gpu_decompress=True,
            return_tensors=True,
            prefetch_lookahead=4,
            decryption_key=self.key
        )
        
        # Add some mock cache block
        dataset._gpu_cached_blocks.add(100)
        self.assertEqual(len(dataset._gpu_cached_blocks), 1)
        
        # 1. Test set_epoch clearing
        dataset.set_epoch(1)
        self.assertEqual(len(dataset._gpu_cached_blocks), 0)

        # 2. Test __iter__ clearing (must pull one item to start generator execution)
        dataset.use_gpu_decompress = False
        dataset.prefetch_lookahead = 0
        dataset._gpu_cached_blocks.add(200)
        self.assertEqual(len(dataset._gpu_cached_blocks), 1)
        it = iter(dataset)
        next(it)
        self.assertEqual(len(dataset._gpu_cached_blocks), 0)

if __name__ == "__main__":
    unittest.main()
