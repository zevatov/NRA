import os
import sys
import shutil
import tempfile
import unittest
import subprocess
import threading
import http.server
import socketserver
import time
import re
from typing import Dict, Any

import torch
from torch.utils.data import DataLoader

import nra
import nra_datasets
from nra_datasets import NRAMapDataset, NRACloudDataset, NRAIterableDataset

# Bounded wrapper to serve only the requested byte range
class BoundedFile:
    def __init__(self, file_obj, limit):
        self.file_obj = file_obj
        self.limit = limit
        self.read_so_far = 0
        
    def read(self, size=-1):
        if self.read_so_far >= self.limit:
            return b''
        left = self.limit - self.read_so_far
        to_read = left if size < 0 else min(size, left)
        data = self.file_obj.read(to_read)
        self.read_so_far += len(data)
        return data
        
    def close(self):
        self.file_obj.close()

# HTTP Request Handler that supports Range Requests (HTTP 206)
class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        # Explicitly print to stdout so it gets captured in tasks logs
        print(f"[SERVER] Request: {format % args}")

    def do_GET(self):
        print(f"[SERVER] Handling GET for {self.path} (Range: {self.headers.get('Range')})")
        super().do_GET()

    def do_HEAD(self):
        print(f"[SERVER] Handling HEAD for {self.path}")
        super().do_HEAD()

    def send_head(self):
        path = self.translate_path(self.path)
        if not os.path.exists(path) or os.path.isdir(path):
            return super().send_head()
            
        ctype = self.guess_type(path)
        try:
            f = open(path, 'rb')
        except OSError:
            self.send_error(http.HTTPStatus.NOT_FOUND, "File not found")
            return None
            
        fs = os.fstat(f.fileno())
        file_size = fs[6]
        
        range_header = self.headers.get('Range')
        if range_header:
            match = re.match(r'bytes=(\d+)-(\d*)', range_header)
            if match:
                start = int(match.group(1))
                end_str = match.group(2)
                end = int(end_str) if end_str else file_size - 1
                
                if start >= file_size or end >= file_size or start > end:
                    self.send_error(http.HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    f.close()
                    return None
                    
                self.send_response(http.HTTPStatus.PARTIAL_CONTENT)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Range', f'bytes {start}-{end}/{file_size}')
                self.send_header('Content-Length', str(end - start + 1))
                self.send_header('Accept-Ranges', 'bytes')
                self.end_headers()
                
                f.seek(start)
                return BoundedFile(f, end - start + 1)
                
        self.send_response(http.HTTPStatus.OK)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(file_size))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        return f

# Threaded HTTP Server to handle multiple range requests concurrently without deadlocks
class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    pass

# Helper function to run server in a separate process
def run_test_server(port, directory):
    import os
    server = ThreadingHTTPServer(("127.0.0.1", port), RangeHTTPRequestHandler)
    os.chdir(directory)
    server.serve_forever()

# Port-finding utility to avoid collisions
def find_free_port():
    with socketserver.TCPServer(("127.0.0.1", 0), None) as s:
        return s.server_address[1]

class TestPyTorchDatasets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import multiprocessing
        # Force spawn method on macOS to avoid fork issues with tokenizers/torch
        try:
            multiprocessing.set_start_method('spawn', force=True)
        except RuntimeError:
            pass # already set
            
        cls.tmp_dir = tempfile.mkdtemp()
        cls.src_dir = os.path.join(cls.tmp_dir, "src_data")
        os.makedirs(cls.src_dir)
        
        # 1. Create a set of synthetic text files. Include duplicates to test CDC.
        cls.num_files = 25
        cls.file_content = {}
        for i in range(cls.num_files):
            name = f"sample_{i:03d}.txt"
            content = f"Line {i} metadata: This is a neural ready archive test file. Repeat: hello world! " * 50
            if i % 5 == 0:
                content = "Duplicate block of data shared across multiple files in the archive. " * 60
                
            cls.file_content[name] = content.encode("utf-8")
            with open(os.path.join(cls.src_dir, name), "wb") as f:
                f.write(cls.file_content[name])
                
        # 2. Pack the files using nra-cli
        cls.nra_path = os.path.join(cls.tmp_dir, "test_archive.nra")
        cli_bin = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "target", "debug", "nra-cli"))
        
        # Run pack-beta command
        cmd = [cli_bin, "pack-beta", "--input", cls.src_dir, "--output", cls.nra_path]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"nra-cli pack-beta failed with code {result.returncode}: {result.stderr}")
            
        # 3. Start a local threaded HTTP server in a separate Process to host the archive
        cls.port = find_free_port()
        cls.server_url = f"http://127.0.0.1:{cls.port}/test_archive.nra"
        
        cls.server_process = multiprocessing.Process(
            target=run_test_server,
            args=(cls.port, cls.tmp_dir),
            daemon=True
        )
        cls.server_process.start()
        time.sleep(1.0) # Give the server a moment to start

    @classmethod
    def tearDownClass(cls):
        cls.server_process.terminate()
        cls.server_process.join(timeout=2.0)
        shutil.rmtree(cls.tmp_dir)

    def test_nra_cloud_dataset(self):
        """Test NRACloudDataset stream, metrics, and prefetch mechanisms."""
        print("\n[TEST] Starting test_nra_cloud_dataset...")
        print("[TEST] Creating NRACloudDataset instance...")
        dataset = NRACloudDataset(self.server_url, prefetch_lookahead=5)
        print(f"[TEST] Checking dataset len: expected {self.num_files}, got {len(dataset)}")
        self.assertEqual(len(dataset), self.num_files)
        
        # Fetch a file and verify content
        print("[TEST] Accessing dataset[0]...")
        file_id, data = dataset[0]
        print(f"[TEST] Got file_id: {file_id}, data len: {len(data)}")
        self.assertEqual(data, self.file_content[file_id])
        
        # Run a small loader simulation
        print("[TEST] Running DataLoader simulation...")
        loader = DataLoader(dataset, batch_size=2, num_workers=0)
        for batch_idx, batch in enumerate(loader):
            file_ids, _ = batch
            print(f"[TEST]   Batch {batch_idx} loaded: {file_ids}")
            
        # Verify metrics snapshot works
        print("[TEST] Fetching metrics...")
        metrics = dataset.metrics()
        print(f"[TEST] Metrics snapshot: {metrics}")
        self.assertIn("chunks_read", metrics)
        self.assertIn("cache_hits", metrics)
        self.assertIn("cache_misses", metrics)
        self.assertIn("rtt_ms", metrics)
        self.assertGreater(metrics["chunks_read"], 0)
        print(f"[TEST] Measured RTT: {metrics['rtt_ms']} ms")
        print("[TEST] test_nra_cloud_dataset passed!")

    def test_nra_iterable_dataset_local_and_cloud(self):
        """Test NRAIterableDataset with different shuffling configurations."""
        print("\n[TEST] Starting test_nra_iterable_dataset_local_and_cloud...")
        # 1. Local sequential
        print("[TEST] Running local sequential iterable dataset...")
        dataset_seq = NRAIterableDataset(self.nra_path, shuffle_mode=None)
        seq_results = list(dataset_seq)
        for file_id, data in seq_results:
            self.assertEqual(data, self.file_content[file_id])
        print("[TEST] Local sequential passed.")
            
        # 2. Local global shuffle
        print("[TEST] Running local global shuffle iterable dataset...")
        dataset_shuf = NRAIterableDataset(self.nra_path, shuffle_mode="global", seed=100)
        shuf_results1 = list(dataset_shuf)
        shuf_results2 = list(dataset_shuf)
        self.assertEqual(len(shuf_results1), self.num_files)
        self.assertEqual(shuf_results1, shuf_results2, "Iteration must be deterministic for same seed")
        print("[TEST] Local global shuffle passed.")
        
        # 3. Block-window shuffle
        print("[TEST] Running block-window shuffle iterable dataset...")
        dataset_bw = NRAIterableDataset(
            self.nra_path, 
            shuffle_mode="block_window", 
            window_size=2, 
            files_per_block=5,
            seed=42
        )
        bw_results = list(dataset_bw)
        self.assertEqual(len(bw_results), self.num_files)
        print("[TEST] Block-window shuffle passed.")
        
        # Verify block-window sharded iteration works under multi-process DataLoader
        print("[TEST] Testing multi-process DataLoader with block-window shuffle...")
        loader = DataLoader(dataset_bw, batch_size=3, num_workers=2)
        loader_results = []
        for batch in loader:
            file_ids, _ = batch
            loader_results.extend(file_ids)
            
        self.assertEqual(len(loader_results), self.num_files)
        self.assertEqual(set(loader_results), set(self.file_content.keys()), "DataLoader must return all files exactly once")
        
        # 4. Cloud Iterable sequential
        print("[TEST] Running cloud sequential iterable dataset...")
        dataset_cloud_seq = NRAIterableDataset(self.server_url, shuffle_mode=None, prefetch_lookahead=5)
        cloud_seq_results = list(dataset_cloud_seq)
        self.assertEqual(len(cloud_seq_results), self.num_files)
        for file_id, data in cloud_seq_results:
            self.assertEqual(data, self.file_content[file_id])
            
        # Verify cloud metrics and RTT measurements are active
        cloud_metrics = dataset_cloud_seq.metrics()
        print(f"[TEST] Cloud Iterable metrics: {cloud_metrics}")
        self.assertIn("rtt_ms", cloud_metrics)
        print("[TEST] Cloud sequential passed.")
        
        print("[TEST] test_nra_iterable_dataset_local_and_cloud passed!")

    def test_nra_map_dataset_basic(self):
        """Test NRAMapDataset reading local files, transforms, and length."""
        print("\n[TEST] Starting test_nra_map_dataset_basic...")
        dataset = NRAMapDataset(self.nra_path)
        self.assertEqual(len(dataset), self.num_files)
        
        for i in range(self.num_files):
            file_id, data = dataset[i]
            self.assertTrue(file_id in self.file_content)
            self.assertEqual(data, self.file_content[file_id])
            
        def string_transform(raw_bytes: bytes) -> str:
            return raw_bytes.decode("utf-8")
            
        dataset_transformed = NRAMapDataset(self.nra_path, transform=string_transform)
        file_id, data_str = dataset_transformed[0]
        self.assertIsInstance(data_str, str)
        self.assertEqual(data_str, self.file_content[file_id].decode("utf-8"))
        print("[TEST] test_nra_map_dataset_basic passed!")

    def test_nra_map_dataset_dataloader_workers(self):
        """Test NRAMapDataset inside a DataLoader with multiprocessing workers."""
        print("\n[TEST] Starting test_nra_map_dataset_dataloader_workers...")
        dataset = NRAMapDataset(self.nra_path)
        loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=2)
        
        total_read = 0
        for batch in loader:
            file_ids, data_tensors = batch
            total_read += len(file_ids)
            for file_id, raw_bytes in zip(file_ids, data_tensors):
                self.assertEqual(raw_bytes, self.file_content[file_id])
                
        self.assertEqual(total_read, self.num_files)
        print("[TEST] test_nra_map_dataset_dataloader_workers passed!")

    def test_zero_copy_buffer(self):
        """Test the new NraBuffer and zero-copy read_file_by_index_buffer paths."""
        print("\n[TEST] Starting test_zero_copy_buffer...")
        dataset = NRAMapDataset(self.nra_path, return_tensors=True)
        
        # Verify the returned data is a torch.Tensor
        file_id, tensor = dataset[0]
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tensor.dtype, torch.uint8)
        
        # Check content match
        expected_bytes = self.file_content[file_id]
        self.assertEqual(bytes(tensor.tolist()), expected_bytes)
        
        # Directly test BetaArchive.read_file_by_index_buffer
        archive = nra.BetaArchive(self.nra_path)
        buffer = archive.read_file_by_index_buffer(0)
        self.assertIsNotNone(buffer)
        
        # Wrapping via torch.frombuffer
        t = torch.frombuffer(buffer, dtype=torch.uint8)
        self.assertEqual(len(t), len(self.file_content[dataset.file_ids[0]]))
        print("[TEST] test_zero_copy_buffer passed!")

    def test_nra_curriculum_sorting(self):
        """Test curriculum-aware sorting and physical block mapping."""
        print("\n[TEST] Starting test_nra_curriculum_sorting...")
        
        # 1. Initialize MapDataset
        dataset = NRAMapDataset(self.nra_path)
        original_order = list(dataset.file_ids)
        
        # 2. Initialize Sorter
        sorter = nra_datasets.NRACurriculumSorter(dataset)
        
        # Verify block query works and is populated
        for fid in original_order:
            self.assertIn(fid, sorter.file_to_block)
            block_offset = sorter.file_to_block[fid]
            print(f"[TEST] File: {fid} -> Block Offset: {block_offset}")
            
        # 3. Simulate training losses
        # Let's say odd file IDs are easy, even file IDs are hard
        for i, fid in enumerate(original_order):
            loss = 0.1 if i % 2 != 0 else 5.5
            sorter.update_loss(fid, loss)
            
        # 4. Sort and apply curriculum: easy_to_hard
        sorter.apply_curriculum(strategy="easy_to_hard")
        
        # Verify order
        sorted_order = list(dataset.file_ids)
        self.assertEqual(len(sorted_order), len(original_order))
        
        # The first half should be odd indexes from original_order (loss = 0.1)
        for i in range(len(sorted_order) // 2):
            fid = sorted_order[i]
            orig_idx = original_order.index(fid)
            self.assertTrue(orig_idx % 2 != 0, f"Expected odd index, got {orig_idx} for {fid}")
            
        # 5. Apply block average sorting
        sorter.apply_curriculum(strategy="block_average_easy_to_hard")
        block_sorted_order = list(dataset.file_ids)
        self.assertEqual(len(block_sorted_order), len(original_order))
        
        # Ensure we can still access the dataset normally
        for i in range(len(dataset)):
            fid, data = dataset[i]
            self.assertEqual(data, self.file_content[fid])
            
        print("[TEST] test_nra_curriculum_sorting passed!")

if __name__ == "__main__":
    unittest.main()
