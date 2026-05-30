import os
import shutil
import tempfile
import unittest
import subprocess

import torch
from torch.utils.data import DataLoader

import nra
import nra_datasets
from nra_datasets import NRAMapDataset, NRADistributedSampler, load_nra_as_hf, NRAHFAdapter

class TestDdpAndHfAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp()
        cls.src_dir = os.path.join(cls.tmp_dir, "src_data")
        os.makedirs(cls.src_dir)
        
        # Create a set of synthetic text files
        cls.num_files = 12
        cls.file_content = {}
        for i in range(cls.num_files):
            name = f"sample_{i:03d}.txt"
            content = f"DDP and HF test data block {i} repeat: hello! " * 10
            cls.file_content[name] = content.encode("utf-8")
            with open(os.path.join(cls.src_dir, name), "wb") as f:
                f.write(cls.file_content[name])
                
        # Pack the files using nra-cli
        cls.nra_path = os.path.join(cls.tmp_dir, "test_ddp_hf.nra")
        cli_bin = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "target", "debug", "nra-cli"))
        
        cmd = [cli_bin, "pack-beta", "--input", cls.src_dir, "--output", cls.nra_path]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"nra-cli pack-beta failed with code {result.returncode}: {result.stderr}")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir)

    def test_nra_distributed_sampler_non_overlapping(self):
        """Test NRADistributedSampler partitions indices correctly and without overlaps."""
        dataset = NRAMapDataset(self.nra_path)
        
        # Simulate a 2-GPU DDP setup
        world_size = 2
        sampler_rank0 = NRADistributedSampler(dataset, num_replicas=world_size, rank=0, shuffle=False)
        sampler_rank1 = NRADistributedSampler(dataset, num_replicas=world_size, rank=1, shuffle=False)
        
        self.assertEqual(len(sampler_rank0), self.num_files // world_size)
        self.assertEqual(len(sampler_rank1), self.num_files // world_size)
        
        indices_rank0 = list(sampler_rank0)
        indices_rank1 = list(sampler_rank1)
        
        # Verify no overlap
        overlap = set(indices_rank0).intersection(set(indices_rank1))
        self.assertEqual(len(overlap), 0, f"Found overlapping indices in DDP shards: {overlap}")
        
        # Verify complete coverage
        all_indices = sorted(indices_rank0 + indices_rank1)
        self.assertEqual(all_indices, list(range(self.num_files)))

    def test_nra_distributed_sampler_shuffling(self):
        """Test NRADistributedSampler reshuffles deterministically per epoch."""
        dataset = NRAMapDataset(self.nra_path)
        
        world_size = 2
        sampler = NRADistributedSampler(dataset, num_replicas=world_size, rank=0, shuffle=True, seed=42)
        
        sampler.set_epoch(0)
        indices_epoch0 = list(sampler)
        
        sampler.set_epoch(1)
        indices_epoch1 = list(sampler)
        
        # Verify shuffling yields different paths per epoch
        self.assertNotEqual(indices_epoch0, indices_epoch1)
        
        # Verify same epoch is perfectly deterministic
        sampler.set_epoch(0)
        indices_epoch0_retry = list(sampler)
        self.assertEqual(indices_epoch0, indices_epoch0_retry)

    def test_huggingface_adapter_streaming(self):
        """Test load_nra_as_hf adapter returning a streaming IterableDataset."""
        # Load as a streaming Hugging Face Dataset
        hf_dataset = load_nra_as_hf(self.nra_path, streaming=True)
        
        items = list(hf_dataset)
        self.assertEqual(len(items), self.num_files)
        
        for item in items:
            self.assertIn("file_id", item)
            self.assertIn("data", item)
            file_id = item["file_id"]
            self.assertEqual(item["data"], self.file_content[file_id])

    def test_huggingface_adapter_map_style(self):
        """Test load_nra_as_hf adapter returning a standard map-style Dataset."""
        # Load as a standard Hugging Face Dataset (streaming=False)
        hf_dataset = load_nra_as_hf(self.nra_path, streaming=False)
        
        self.assertEqual(len(hf_dataset), self.num_files)
        
        for i in range(self.num_files):
            item = hf_dataset[i]
            self.assertIn("file_id", item)
            self.assertIn("data", item)
            file_id = item["file_id"]
            self.assertEqual(item["data"], self.file_content[file_id])

    def test_huggingface_class_adapter(self):
        """Test NRAHFAdapter.to_hf method works identically."""
        dataset = NRAMapDataset(self.nra_path)
        hf_dataset = NRAHFAdapter.to_hf(dataset, streaming=True)
        
        items = list(hf_dataset)
        self.assertEqual(len(items), self.num_files)
        file_id = items[0]["file_id"]
        self.assertEqual(items[0]["data"], self.file_content[file_id])

if __name__ == "__main__":
    unittest.main()
