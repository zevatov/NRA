import os
import tempfile
import unittest
import zlib

# Dynamic import of nra
try:
    import nra
except ImportError:
    from nra_datasets.pure_python_reader import mock_nra_module
    mock_nra_module()
    import nra

from nra_datasets.pure_python_reader import PurePythonBetaWriter, PurePythonBetaReader, delta_pack as py_delta_pack

class TestDeltaPackAndBetaWriter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.archive_path = os.path.join(self.temp_dir.name, "test_archive.nra")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_rust_bindings_if_available(self):
        """Test Rust BetaWriter and delta_pack if compiled module is available."""
        # Check if we have the real compiled Rust BetaWriter
        if not hasattr(nra, "BetaWriter") or not hasattr(nra.BetaWriter, "save"):
            self.skipTest("Real compiled Rust BetaWriter is not available (running in Pure-Python mock mode)")

        # 1. Create base archive
        writer = nra.BetaWriter()
        writer.set_codec("zstd")
        writer.set_zstd_level(3)
        writer.add_file("file1.txt", b"Hello from file 1")
        writer.add_file("file2.txt", b"Hello from file 2 (shared data)")
        writer.save(self.archive_path)

        self.assertTrue(os.path.exists(self.archive_path))

        # 2. Append new files using delta_pack (with one new file and one duplicate data file)
        new_files = [
            ("file3.txt", b"Hello from file 3 (brand new)"),
            ("file4.txt", b"Hello from file 2 (shared data)"),  # duplicate data, should dedup!
        ]
        
        added_count = nra.delta_pack(self.archive_path, new_files)
        # file3.txt is new, file4.txt is deduped to file2.txt's chunk. So only 1 new unique chunk is added.
        self.assertEqual(added_count, 1)

        # 3. Read back and verify
        archive = nra.BetaArchive(self.archive_path)
        self.assertEqual(len(archive), 4)
        self.assertIn("file1.txt", archive.file_ids())
        self.assertIn("file2.txt", archive.file_ids())
        self.assertIn("file3.txt", archive.file_ids())
        self.assertIn("file4.txt", archive.file_ids())

        self.assertEqual(bytes(archive["file1.txt"]), b"Hello from file 1")
        self.assertEqual(bytes(archive["file2.txt"]), b"Hello from file 2 (shared data)")
        self.assertEqual(bytes(archive["file3.txt"]), b"Hello from file 3 (brand new)")
        self.assertEqual(bytes(archive["file4.txt"]), b"Hello from file 2 (shared data)")

    def test_pure_python_implementation(self):
        """Test Pure-Python fallback implementation of BetaWriter and delta_pack."""
        # 1. Create base archive
        writer = PurePythonBetaWriter(self.archive_path, raw_mode=False)
        writer.write_file("file1.txt", b"Hello from file 1")
        writer.write_file("file2.txt", b"Hello from file 2 (shared data)")
        writer.close()

        self.assertTrue(os.path.exists(self.archive_path))

        # 2. Append new files using pure-python delta_pack
        new_files = [
            ("file3.txt", b"Hello from file 3 (brand new)"),
            ("file4.txt", b"Hello from file 2 (shared data)"),  # duplicate data, should dedup!
        ]
        
        added_count = py_delta_pack(self.archive_path, new_files)
        self.assertEqual(added_count, 1)

        # 3. Read back and verify using PurePythonBetaReader
        reader = PurePythonBetaReader(self.archive_path)
        self.assertEqual(len(reader.file_ids()), 4)
        self.assertIn("file1.txt", reader.file_ids())
        self.assertIn("file2.txt", reader.file_ids())
        self.assertIn("file3.txt", reader.file_ids())
        self.assertIn("file4.txt", reader.file_ids())

        # Simple file read helper for PurePythonReader
        def read_file_from_reader(r, fid):
            idx = r.file_ids().index(fid)
            rec = r._get_record(idx)
            block = r._decompress_block(rec.block_offset, rec.compressed_size, rec.crc32)
            return block[rec.inner_offset:rec.inner_offset + rec.original_size]

        self.assertEqual(read_file_from_reader(reader, "file1.txt"), b"Hello from file 1")
        self.assertEqual(read_file_from_reader(reader, "file2.txt"), b"Hello from file 2 (shared data)")
        self.assertEqual(read_file_from_reader(reader, "file3.txt"), b"Hello from file 3 (brand new)")
        self.assertEqual(read_file_from_reader(reader, "file4.txt"), b"Hello from file 2 (shared data)")
        
        if hasattr(reader, "_file") and reader._file:
            reader._file.close()

if __name__ == "__main__":
    unittest.main()
