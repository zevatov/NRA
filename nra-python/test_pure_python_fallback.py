import os
import sys
import unittest
import warnings
import tempfile
import shutil

class TestPurePythonFallback(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.archive_path = os.path.join(self.temp_dir, "test_fallback.nra")
        
        # Save original nra module if exists
        self.original_nra = sys.modules.get("nra")
        # Save all loaded nra_datasets modules to restore them later
        self.original_modules = {}
        for key in list(sys.modules.keys()):
            if key.startswith("nra_datasets"):
                self.original_modules[key] = sys.modules[key]
        
        # Force ImportError on 'import nra'
        sys.modules["nra"] = None

    def tearDown(self):
        shutil.rmtree(self.temp_dir)
        # Restore original nra module
        if self.original_nra is not None:
            sys.modules["nra"] = self.original_nra
        else:
            sys.modules.pop("nra", None)
            
        # Restore original nra_datasets modules
        for key in list(sys.modules.keys()):
            if key.startswith("nra_datasets"):
                del sys.modules[key]
        for key, mod in self.original_modules.items():
            sys.modules[key] = mod

    def test_mock_warning_and_readers(self):
        # Clean up loaded modules to force fallback evaluation during this test
        for key in list(sys.modules.keys()):
            if key.startswith("nra_datasets"):
                del sys.modules[key]

        # 1. Trigger fallback and verify warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            
            # Re-import nra_datasets, which will fail to import 'nra' and trigger fallback warning
            import nra_datasets
            
            # Check warning
            self.assertTrue(len(w) >= 1)
            self.assertTrue(any("NRA Warning" in str(warn.message) for warn in w))

        # 2. Test Writer in fallback mode
        from nra_datasets.pure_python_reader import PurePythonBetaWriter, PurePythonBetaReader
        
        writer = PurePythonBetaWriter(self.archive_path, raw_mode=False)
        writer.write_file("sample_0.txt", b"Hello NRA Pure-Python!")
        writer.write_file("sample_1.txt", b"Second sample data string.")
        writer.close()
        
        # Check file exists and is non-empty
        self.assertTrue(os.path.exists(self.archive_path))
        self.assertTrue(os.path.getsize(self.archive_path) > 32)
        
        # 3. Test Reader in fallback mode
        reader = PurePythonBetaReader(self.archive_path)
        file_ids = reader.file_ids()
        
        self.assertEqual(len(file_ids), 2)
        self.assertIn("sample_0.txt", file_ids)
        self.assertIn("sample_1.txt", file_ids)
        
        # Read contents
        data0 = reader.read_file("sample_0.txt")
        self.assertEqual(data0, b"Hello NRA Pure-Python!")
        
        data1 = reader.read_file("sample_1.txt")
        self.assertEqual(data1, b"Second sample data string.")
        
        # Test holographic read
        data_holo = reader.read_file_holographic("sample_0.txt", 0.5)
        self.assertEqual(data_holo, b"Hello NRA P")
        
        # Test buffer read (Python Buffer Protocol)
        buf0 = reader.read_file_by_index_buffer(0)
        self.assertEqual(buf0.to_bytes(), b"Hello NRA Pure-Python!")

    def test_pytorch_dataset_fallback(self):
        from nra_datasets.pure_python_reader import mock_nra_module
        mock_nra_module()
        
        from nra_datasets.pure_python_reader import PurePythonBetaWriter
        writer = PurePythonBetaWriter(self.archive_path, raw_mode=False)
        for i in range(10):
            writer.write_file(f"img_{i}.bin", f"image-data-{i}".encode("utf-8"))
        writer.close()
        
        from nra_datasets.pytorch import NRAMapDataset
        dataset = NRAMapDataset(self.archive_path)
        self.assertEqual(len(dataset), 10)
        
        file_id, data = dataset[3]
        self.assertEqual(file_id, "img_3.bin")
        self.assertEqual(data, b"image-data-3")

if __name__ == "__main__":
    unittest.main()
