import os
import unittest
import tempfile
import pytest
try:
    import torch  # noqa: F401
except ImportError:
    pytest.skip("torch extra not available", allow_module_level=True)
import nra
from nra_datasets.pytorch import NRAMapDataset, NRAIterableDataset

class TestMarkovPrefetch(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.archive_path = os.path.join(self.temp_dir, "test_markov.nra")
        
        # Create a test archive with 10 files
        writer = nra.BetaWriter()
        writer.set_name("test_markov_archive")
        writer.set_codec("zstd")
        
        self.file_ids = [f"file_{i}.bin" for i in range(10)]
        self.test_data = {}
        for fid in self.file_ids:
            data = bytes([ord(fid[-5])] * 2048)  # 2 KB files
            self.test_data[fid] = data
            writer.add_file(fid, data)
        writer.save(self.archive_path)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.temp_dir)

    def test_markov_predictor_basic(self):
        predictor = nra.MarkovChainPredictor()
        
        # Sequence of observations:
        # file_0 -> file_1
        # file_1 -> file_2
        # file_0 -> file_1
        # file_1 -> file_3
        # file_0 -> file_2
        sequence = ["file_0", "file_1", "file_2", "file_0", "file_1", "file_3", "file_0", "file_2"]
        for fid in sequence:
            predictor.observe(fid)
            
        # Predictions from file_0: should favor file_1 (freq 2) and file_2 (freq 1)
        preds_0 = predictor.predict("file_0", 2)
        self.assertEqual(len(preds_0), 2)
        self.assertEqual(preds_0[0], "file_1")
        self.assertEqual(preds_0[1], "file_2")
        
        # Predictions from file_1: should favor file_2 (freq 1) and file_3 (freq 1)
        preds_1 = predictor.predict("file_1", 2)
        self.assertEqual(len(preds_1), 2)
        self.assertTrue("file_2" in preds_1 and "file_3" in preds_1)
        
        # Reset predictor state (should reset last_file_id but keep transition probabilities)
        predictor.reset()
        # Observe file_4 (first observation after reset, no transition recorded from file_2 to file_4)
        predictor.observe("file_4")
        predictor.observe("file_5")
        # Check transition file_4 -> file_5 was recorded
        preds_4 = predictor.predict("file_4", 1)
        self.assertEqual(preds_4, ["file_5"])

    def test_markov_prefetch_dataset_hit_rate(self):
        # Test NRAMapDataset with Markov prefetch lookahead
        dataset = NRAMapDataset(
            self.archive_path,
            prefetch_lookahead=2,
            return_tensors=False
        )
        
        # Deterministic sequence of access indices
        access_pattern = [0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 4, 3, 4]
        
        # Epoch 1: Train the predictor on the access pattern
        for idx in access_pattern:
            fid, data = dataset[idx]
            self.assertEqual(data, self.test_data[fid])
            
        # Epoch 2: Repeat access pattern. Predictor should make speculative predictions.
        # Check that we can iterate without error
        for idx in access_pattern:
            fid, data = dataset[idx]
            self.assertEqual(data, self.test_data[fid])
            
        # Verify access counts match
        for idx in set(access_pattern):
            fid = self.file_ids[idx]
            self.assertEqual(dataset._access_counts[fid], access_pattern.count(idx) * 2)

        # Test NRAIterableDataset as well
        dataset_iter = NRAIterableDataset(
            self.archive_path,
            prefetch_lookahead=2,
            return_tensors=False,
            shuffle_mode=None
        )
        
        # Check that iteration runs correctly with prefetch enabled
        iter_data = list(dataset_iter)
        self.assertEqual(len(iter_data), 10)
        for fid, data in iter_data:
            self.assertEqual(data, self.test_data[fid])

if __name__ == "__main__":
    unittest.main()
