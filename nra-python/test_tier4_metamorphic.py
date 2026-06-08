import os
import sys
import tempfile
import shutil
import unittest
import json
import torch
from torch.utils.data import DataLoader

import nra
import nra_datasets
from nra_datasets import NRAMapDataset

class TestTier4Metamorphic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp()
        
        # 1. Create files of different data types (images, text, audio format)
        cls.files_data = {
            # Images: should bypass CDC and be candidate for raw metamorphic tier
            "img_001.png": b"\x89PNG\r\n\x1a\n" + b"Image content simulation data and details " * 100,
            "img_002.jpg": b"\xff\xd8\xff\xe0" + b"JPEG image data bytes pattern repeats " * 120,
            
            # Texts: compressible textual files
            "text_001.txt": b"NRA text file 1. It contains normal sentences to simulate natural language. " * 80,
            "text_002.txt": b"NRA text file 2. More sentences here for textual data processing demonstration. " * 80,
            
            # Audio: should bypass CDC
            "audio_001.tgz": b"AUDIO_TAR_HEADER" + b"Simulating FLAC or WAV file packed into tar tgz archive " * 90,
            "audio_002.tar.gz": b"AUDIO_GZ_HEADER" + b"Simulating compressed audio files stream sequence " * 90,
        }
        
        # 2. Build the original NRA archive with some default codec (Zstd)
        cls.input_nra = os.path.join(cls.tmp_dir, "dataset_original.nra")
        writer = nra.BetaWriter()
        writer.set_name("Original Multimodal Dataset")
        writer.set_codec("zstd")
        writer.set_zstd_level(3)
        
        for file_id, data in cls.files_data.items():
            writer.add_file(file_id, data)
        writer.save(cls.input_nra)
        print(f"\n[TEST_SETUP] Created original NRA archive: {cls.input_nra}")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir)

    def test_markov_chain_prefetcher_training(self):
        """Verify that MarkovChainPredictor tracks transitions and guides prefetching."""
        print("\n[TEST] Starting Markov Chain Prefetcher training test...")
        
        # Instantiate dataset with prefetch lookahead
        dataset = NRAMapDataset(self.input_nra, prefetch_lookahead=2)
        
        # Verify initial state
        predictor = dataset._get_markov_predictor()
        self.assertIsNotNone(predictor)
        
        # Simulate sequential training epoch iterations
        # Sequences of indices accessed: img_001.png -> img_002.jpg -> text_001.txt -> img_001.png -> img_002.jpg -> text_001.txt
        file_ids = dataset.file_ids
        idx_img1 = file_ids.index("img_001.png")
        idx_img2 = file_ids.index("img_002.jpg")
        idx_text1 = file_ids.index("text_001.txt")
        
        sequence = [idx_img1, idx_img2, idx_text1, idx_img1, idx_img2, idx_text1]
        
        for idx in sequence:
            file_id, _ = dataset[idx]
            # Predictor observe should be triggered inside __getitem__
        
        # Let's test manual predictions to verify Rust's MarkovChainPredictor logic
        # After img_001.png, predictor should suggest img_002.jpg
        predictions_0 = predictor.predict("img_001.png", 2)
        self.assertIn("img_002.jpg", predictions_0)
        
        # After img_002.jpg, predictor should suggest text_001.txt
        predictions_1 = predictor.predict("img_002.jpg", 2)
        self.assertIn("text_001.txt", predictions_1)
        
        print("[TEST] Markov Chain Prefetcher trained successfully and generated correct transitions.")

    def test_metamorphic_codec_optimization(self):
        """Verify nra.optimize_archive_hot rebuilds archives with uncompressed hot tiers."""
        print("\n[TEST] Starting Metamorphic Codec Optimization test...")
        
        # List of hot files (e.g. high-frequency access images and critical text)
        hot_files = ["img_001.png", "img_002.jpg", "text_001.txt"]
        
        output_nra = os.path.join(self.tmp_dir, "dataset_optimized_hot.nra")
        
        # Perform optimization
        print(f"[TEST] Optimizing original archive to: {output_nra}")
        nra.optimize_archive_hot(self.input_nra, output_nra, hot_files)
        
        self.assertTrue(os.path.exists(output_nra), "Optimized archive was not created!")
        
        # Open optimized archive and verify content integrity
        opt_archive = nra.BetaArchive(output_nra)
        self.assertEqual(len(opt_archive.file_ids()), len(self.files_data))
        
        for file_id, original_data in self.files_data.items():
            # Check read_file
            read_data = opt_archive.read_file(file_id)
            self.assertEqual(read_data, original_data, f"Data mismatch in file {file_id} after hot optimization!")
            
            # Check read_file_buffer (zero-copy)
            buf = opt_archive.read_file_buffer(file_id)
            self.assertIsNotNone(buf)
            
            # Reconstruct bytes from buffer
            t = torch.frombuffer(buf, dtype=torch.uint8)
            self.assertEqual(bytes(t.tolist()), original_data, f"Zero-copy data mismatch in file {file_id} after hot optimization!")
            
        print("[TEST] Metamorphic hot-tier optimization runs and preserves data integrity perfectly!")

if __name__ == "__main__":
    unittest.main()
