import os
import unittest
import tempfile
import json
import pytest
try:
    import numpy as np
    import torch  # noqa: F401
except ImportError:
    pytest.skip("numpy/torch extras not available", allow_module_level=True)
import nra
from nra_datasets.pytorch import NRAMapDataset, NRAIterableDataset, NRACloudDataset
from nra_datasets.lensing import GravitationalLensingSorter, sort_manifest_lensing_json

class TestLensing(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.archive_path = os.path.join(self.temp_dir, "test_lensing.nra")
        self.output_path = os.path.join(self.temp_dir, "test_lensing_out.nra")
        self.embeddings_path = os.path.join(self.temp_dir, "embeddings.json")
        
        # 10 files with 4D embeddings
        self.file_ids = [f"file_{i}.bin" for i in range(10)]
        self.embeddings = {
            f"file_{i}.bin": [float(i), float(10 - i), float(i % 2), float(i // 2)]
            for i in range(10)
        }
        
        # Write embeddings JSON
        with open(self.embeddings_path, "w") as f:
            json.dump(self.embeddings, f)
            
        # Create input archive
        writer = nra.BetaWriter()
        writer.set_name("test_lensing_archive")
        writer.set_codec("zstd")
        self.test_data = {}
        for fid in self.file_ids:
            data = bytes([ord(fid[0])] * 1024)
            self.test_data[fid] = data
            writer.add_file(fid, data)
        writer.save(self.archive_path)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_lensing_pure_python_sorter(self):
        # Sort using Python sorter
        sorted_ids = GravitationalLensingSorter.sort_by_lensing(self.file_ids, self.embeddings, order=4)
        self.assertEqual(len(sorted_ids), 10)
        self.assertEqual(set(sorted_ids), set(self.file_ids))
        
        # Check handling of missing files (should be appended at the end)
        partial_embeddings = {k: v for k, v in list(self.embeddings.items())[:5]}
        sorted_partial = GravitationalLensingSorter.sort_by_lensing(self.file_ids, partial_embeddings, order=4)
        self.assertEqual(len(sorted_partial), 10)
        self.assertEqual(set(sorted_partial), set(self.file_ids))
        # Missing files should be at the end
        missing = [fid for fid in self.file_ids if fid not in partial_embeddings]
        self.assertEqual(sorted_partial[-5:], missing)

    def test_lensing_rust_bindings(self):
        # Test compute_lensing_order binding
        sorted_ids_rust = nra.compute_lensing_order(self.file_ids, self.embeddings, 4)
        self.assertEqual(len(sorted_ids_rust), 10)
        self.assertEqual(set(sorted_ids_rust), set(self.file_ids))
        
        # Test repack_with_lensing
        nra.repack_with_lensing(self.archive_path, self.output_path, self.embeddings_path)
        self.assertTrue(os.path.exists(self.output_path))
        
        # Read the repacked archive and check physical layout order.
        # Note: repack_with_lensing uses grid_power=16 by default.
        sorted_ids_rust_16 = nra.compute_lensing_order(self.file_ids, self.embeddings, 16)
        repacked_archive = nra.BetaArchive(self.output_path)
        self.assertEqual(set(repacked_archive.file_ids()), set(self.file_ids))
        
        # Retrieve physical block offsets in the expected lensing order
        offsets = [repacked_archive.get_file_block_offset(fid) for fid in sorted_ids_rust_16]
        self.assertTrue(all(o is not None for o in offsets))
        
        # The physical offsets must be monotonically non-decreasing
        self.assertEqual(offsets, sorted(offsets))
        
        # Check that we can read file contents correctly
        for fid in self.file_ids:
            self.assertEqual(repacked_archive.read_file(fid), self.test_data[fid])

    def test_lensing_dataset_integration(self):
        # Python sorter-specific expected IDs (used for explicit custom order passing)
        sorted_ids_py = GravitationalLensingSorter.sort_by_lensing(self.file_ids, self.embeddings, order=4)
        
        # 1. Test passing lensing_order list of strings
        dataset_map = NRAMapDataset(self.archive_path, lensing_order=sorted_ids_py)
        self.assertEqual(dataset_map.file_ids, sorted_ids_py)
        
        # 2. Test passing lensing_order list of ints
        int_order = [self.file_ids.index(fid) for fid in sorted_ids_py]
        dataset_map_ints = NRAMapDataset(self.archive_path, lensing_order=int_order)
        self.assertEqual(dataset_map_ints.file_ids, sorted_ids_py)
        
        # Determine the expected order for enable_lensing based on active backend
        # (Rust compute_lensing_order vs Python GravitationalLensingSorter)
        if hasattr(nra, 'compute_lensing_order'):
            expected_ids = nra.compute_lensing_order(self.file_ids, self.embeddings, 4)
        else:
            expected_ids = sorted_ids_py
            
        # 3. Test enable_lensing with dict
        dataset_map_enable = NRAMapDataset(self.archive_path)
        dataset_map_enable.enable_lensing(self.embeddings, grid_power=4)
        self.assertEqual(dataset_map_enable.file_ids, expected_ids)
        
        # 4. Test enable_lensing with json path
        dataset_map_enable_json = NRAMapDataset(self.archive_path)
        dataset_map_enable_json.enable_lensing(self.embeddings_path, grid_power=4)
        self.assertEqual(dataset_map_enable_json.file_ids, expected_ids)

        # 5. Test NRAIterableDataset with lensing_order and enable_lensing
        dataset_iter = NRAIterableDataset(self.archive_path, lensing_order=sorted_ids_py)
        self.assertEqual(dataset_iter.file_ids, sorted_ids_py)
        
        dataset_iter_enable = NRAIterableDataset(self.archive_path)
        dataset_iter_enable.enable_lensing(self.embeddings, grid_power=4)
        self.assertEqual(dataset_iter_enable.file_ids, expected_ids)

if __name__ == "__main__":
    unittest.main()
