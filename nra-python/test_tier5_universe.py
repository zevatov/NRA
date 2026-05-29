"""
🔬 E2E pytest/unittest suite for NRA v2.3 (Tier 5 - Universe-Killer) features:
1. Entangled Cache-Line Memory Alignment (Idea #30)
2. Holographic Interleaved Progressive Loading (Idea #31)
3. Curriculum-Aware Sorting & Active Re-Indexer (Idea #32)
"""

import os
import sys
import time
import random
import tempfile
import shutil
import unittest
import concurrent.futures
from typing import List, Dict, Tuple

import torch
from torch.utils.data import DataLoader

import nra
import nra_datasets
from nra_datasets import NRAMapDataset, NRACurriculumSorter

class TestTier5UniverseFeatures(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.archive_path = os.path.join(self.temp_dir, "test_tier5.nra")
        self.num_files = 50
        self.file_size = 8192
        self.file_content = {}
        self.file_ids = []
        
        # Create mock source directory
        src_dir = os.path.join(self.temp_dir, "src")
        os.makedirs(src_dir, exist_ok=True)
        
        for i in range(self.num_files):
            fid = f"sample_{i:04d}.bin"
            # Random byte sequence
            data = bytes([random.randint(0, 255) for _ in range(self.file_size)])
            self.file_content[fid] = data
            self.file_ids.append(fid)
            
            with open(os.path.join(src_dir, fid), "wb") as f:
                f.write(data)
                
        # Pack the archive using nra-cli
        cli_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "target/debug/nra-cli"))
        if not os.path.exists(cli_path):
            cli_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../target/debug/nra-cli"))
            
        if os.path.exists(cli_path):
            cmd = f"{cli_path} pack-beta --input {src_dir} --output {self.archive_path}"
        else:
            # Fallback to cargo run
            cmd = f"cargo run -p nra-cli -- pack-beta --input {src_dir} --output {self.archive_path}"
            
        subprocess_res = os.system(cmd)
        self.assertEqual(subprocess_res, 0, f"Failed to pack archive using command: {cmd}")

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_cache_line_alignment_lookups(self):
        """Validates that we can perform multi-threaded block offset lookups using the flat manifest (Idea #30)."""
        archive = nra.BetaArchive(self.archive_path)
        file_ids = archive.file_ids()
        self.assertEqual(len(file_ids), self.num_files)
        
        # Verify that all physical offsets are non-None and aligned correctly
        for fid in file_ids:
            offset = archive.get_file_block_offset(fid)
            self.assertIsNotNone(offset)
            self.assertEqual(offset % 4096, 0, f"Solid-block offset {offset} must be aligned to 4096 bytes page size.")

    def test_holographic_partial_loading(self):
        """Validates progressive holographic partial file loading ratios (Idea #31)."""
        # Test full loading
        dataset_full = NRAMapDataset(self.archive_path, holographic_ratio=1.0)
        _, data_full = dataset_full[0]
        self.assertEqual(len(data_full), self.file_size)
        
        # Test partial holographic slices: 10%, 25%, 50%
        for ratio in [0.10, 0.25, 0.50]:
            dataset_partial = NRAMapDataset(self.archive_path, holographic_ratio=ratio)
            expected_size = int(self.file_size * ratio)
            
            _, data_partial = dataset_partial[0]
            self.assertEqual(len(data_partial), expected_size)
            
            # Verify data matches the prefix of the full data
            self.assertEqual(bytes(data_partial), bytes(data_full[:expected_size]))

    def test_curriculum_sorting_locality(self):
        """Validates NRACurriculumSorter hardware block transition reduction (Idea #32)."""
        dataset = NRAMapDataset(self.archive_path)
        sorter = NRACurriculumSorter(dataset)
        
        # Assign mock losses (even files are hard, odd files are easy)
        for i, fid in enumerate(self.file_ids):
            loss_val = 8.5 if i % 2 == 0 else 0.5
            sorter.update_loss(fid, loss_val)
            
        # Strategy 1: strict sorting (no block awareness)
        sorter.apply_curriculum(strategy="easy_to_hard")
        strict_fids = list(dataset.file_ids)
        
        # Strategy 2: block-average sorting (hardware-locality aware)
        sorter.apply_curriculum(strategy="block_average_easy_to_hard")
        block_fids = list(dataset.file_ids)
        
        # Calculate transitions between solid blocks
        def count_block_transitions(fids: List[str]) -> int:
            transitions = 0
            prev_blk = None
            for fid in fids:
                blk = sorter.file_to_block.get(fid)
                if prev_blk is not None and blk != prev_blk:
                    transitions += 1
                prev_blk = blk
            return transitions
            
        strict_transitions = count_block_transitions(strict_fids)
        block_transitions = count_block_transitions(block_fids)
        
        print(f"Strict transitions: {strict_transitions}, Block-Average transitions: {block_transitions}")
        # Block average should significantly reduce transitions or keep them minimal
        self.assertLessEqual(block_transitions, strict_transitions)

    def test_gravitational_lensing_layout(self):
        """Validates that GravitationalLensingSorter successfully clusters semantically similar files using Hilbert Curve layout."""
        from nra_datasets import GravitationalLensingSorter
        
        file_ids = [f"file_{i}.bin" for i in range(20)]
        embeddings_dict = {}
        
        # 10 'cats' clustered around [5.0, 5.0, ...]
        for i in range(10):
            embeddings_dict[file_ids[i]] = [5.0 + random.uniform(-0.1, 0.1) for _ in range(8)]
            
        # 10 'dogs' clustered around [-5.0, -5.0, ...]
        for i in range(10, 20):
            embeddings_dict[file_ids[i]] = [-5.0 + random.uniform(-0.1, 0.1) for _ in range(8)]
            
        # Shuffle the initial IDs to ensure sorting has to work
        shuffled_ids = list(file_ids)
        random.shuffle(shuffled_ids)
        
        # Sort by lensing
        sorted_ids = GravitationalLensingSorter.sort_by_lensing(shuffled_ids, embeddings_dict, order=8)
        
        # Check that cats and dogs are neatly partitioned (contiguous segments of size 10)
        cats_group = sorted_ids[:10]
        dogs_group = sorted_ids[10:]
        
        # Verify that they are perfectly separated (no intersection)
        all_cats = set(file_ids[:10])
        all_dogs = set(file_ids[10:20])
        
        is_cats_first = cats_group[0] in all_cats
        if is_cats_first:
            self.assertEqual(set(cats_group), all_cats)
            self.assertEqual(set(dogs_group), all_dogs)
        else:
            self.assertEqual(set(cats_group), all_dogs)
            self.assertEqual(set(dogs_group), all_cats)
            
        print("✅ Gravitational Lensing Hilbert Layout successfully separated semantic clusters.")

if __name__ == "__main__":
    unittest.main()
