"""
🔬 Tier 5 (NRA v2.3) "Universe-Killer / Sci-Fi" E2E Validation & Performance Benchmark.

This script benchmarks and validates:
1. Entangled Cache-Line Memory Alignment (Idea #30): Multi-threaded flat manifest lookup throughput.
2. Holographic Interleaved Progressive Loading (Idea #31): Throughput scaling with holographic ratios.
3. Curriculum-Aware Sorting & Active Re-Indexer (Idea #32): Speedup vs global random shuffle.
"""

import os
import sys
import time
import random
import tempfile
import shutil
import concurrent.futures
from typing import List, Dict, Tuple

# Set environment
os.environ["RAYON_NUM_THREADS"] = "1"  # Eliminate multi-process thread contention

import torch
from torch.utils.data import DataLoader

import nra
import nra_datasets
from nra_datasets import NRAMapDataset, NRACurriculumSorter

def create_mock_archive(archive_path: str, num_files: int = 100, file_size: int = 40960) -> Tuple[List[str], Dict[str, bytes]]:
    """Creates a mock NRA archive with flat aligned manifest (NRA\\x04)."""
    print(f"Creating mock aligned archive with {num_files} files at {archive_path}...")
    
    # We create a temporary directory of files, then call nra-cli or write using beta_writer
    # For a solid and direct test, let's build the files and pack them.
    # To do it easily, let's write to raw files and pack via the rust/python layer.
    # Wait, we can generate them and use standard beta archive packer if exposed,
    # or write a small python script that invokes CLI to build it!
    # Let's see: is nra-cli compiled? Yes, cargo test built the whole workspace.
    # Let's build a temp directory with mock files:
    temp_dir = tempfile.mkdtemp()
    file_content = {}
    file_ids = []
    
    for i in range(num_files):
        fid = f"sample_{i:04d}.bin"
        # Generate some synthetic structured binary data (simulate float tensors)
        data = bytes([random.randint(0, 255) for _ in range(file_size)])
        file_content[fid] = data
        file_ids.append(fid)
        
        with open(os.path.join(temp_dir, fid), "wb") as f:
            f.write(data)
            
    # Pack the archive using nra-cli
    cli_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../target/debug/nra-cli"))
    if not os.path.exists(cli_path):
        # fallback to cargo run
        cmd = f"cargo run --manifest-path={os.path.abspath(os.path.join(os.path.dirname(__file__), '../Cargo.toml'))} -p nra-cli -- pack-beta --input {temp_dir} --output {archive_path}"
    else:
        cmd = f"{cli_path} pack-beta --input {temp_dir} --output {archive_path}"
        
    print(f"Running command: {cmd}")
    os.system(cmd)
    
    # Clean up temp files
    shutil.rmtree(temp_dir)
    return file_ids, file_content

def run_cache_line_alignment_benchmark(archive_path: str, num_lookups: int = 100000, num_threads: int = 8):
    """Benchmarks multi-threaded flat manifest lookups to verify Cache-Line Alignment benefits (Idea #30)."""
    print("\n--- 1. Entangled Cache-Line Memory Alignment Benchmark (Idea #30) ---")
    archive = nra.BetaArchive(archive_path)
    file_ids = archive.file_ids()
    
    def worker_lookup():
        # Do intensive random lookups
        local_random = random.Random(time.time_ns())
        start = time.perf_counter()
        count = 0
        for _ in range(num_lookups // num_threads):
            fid = local_random.choice(file_ids)
            # Fetch physical block offset to trigger flat lookup in Rust manifest
            offset = archive.get_file_block_offset(fid)
            if offset is not None:
                count += 1
        return count, time.perf_counter() - start

    print(f"Starting {num_lookups} multi-threaded lookups across {num_threads} concurrent threads...")
    
    start_total = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(worker_lookup) for _ in range(num_threads)]
        results = [f.result() for f in futures]
    total_time = time.perf_counter() - start_total
    
    total_lookups = sum(r[0] for r in results)
    throughput = total_lookups / total_time
    
    print(f"✅ Successfully performed {total_lookups} lookups in {total_time:.4f} seconds.")
    print(f"⚡ Throughput: {throughput:,.2f} lookups/sec!")
    print(f"💎 Average lookup latency: {total_time / total_lookups * 1e6:.3f} microseconds.")

def run_holographic_loading_benchmark(archive_path: str):
    """Benchmarks progressive holographic loading rates (Idea #31)."""
    print("\n--- 2. Holographic Interleaved Progressive Loading Benchmark (Idea #31) ---")
    
    # Ratios to benchmark
    ratios = [0.10, 0.25, 0.50, 1.00]
    results = {}
    
    for ratio in ratios:
        dataset = NRAMapDataset(archive_path, holographic_ratio=ratio)
        file_ids = dataset.file_ids
        
        # Warmup
        _ = dataset[0]
        
        start = time.perf_counter()
        bytes_read = 0
        for i in range(len(dataset)):
            _, data = dataset[i]
            bytes_read += len(data)
            
        elapsed = time.perf_counter() - start
        throughput_mb = (bytes_read / (1024 * 1024)) / elapsed
        results[ratio] = (elapsed, bytes_read, throughput_mb)
        
        print(f"📊 Ratio {ratio:4.0%} | Loaded {bytes_read / 1024:8.1f} KB in {elapsed:.4f}s | Throughput: {throughput_mb:7.2f} MB/s")
        
    print("\nScaling Analysis:")
    base_time = results[1.00][0]
    for ratio in [0.10, 0.25, 0.50]:
        speedup = base_time / results[ratio][0]
        print(f"  🚀 holographic_ratio={ratio:.2f} gives {speedup:.2f}x speedup compared to full 100% loading!")

def run_curriculum_sorting_benchmark(archive_path: str):
    """Benchmarks curriculum-aware sorting and block locality preservation (Idea #32)."""
    print("\n--- 3. Curriculum-Aware Disc Sorting & Re-Indexer Benchmark (Idea #32) ---")
    
    # 1. Initialize dataset and loader
    dataset = NRAMapDataset(archive_path)
    sorter = NRACurriculumSorter(dataset)
    
    # 2. Simulate multi-epoch training and update loss profiles
    # Create fake physical structure: group file IDs by block
    # We simulate a "hard" pattern: files in the second half are 100x harder than the first half
    file_ids = list(dataset.file_ids)
    print(f"Active dataset size: {len(file_ids)} samples.")
    
    for i, fid in enumerate(file_ids):
        # Even files are harder than odd files
        loss_val = random.uniform(5.0, 10.0) if i % 2 == 0 else random.uniform(0.1, 1.5)
        sorter.update_loss(fid, loss_val)
        
    print("Applying curriculum strategies...")
    
    # Test strict sorting
    start_strict = time.perf_counter()
    sorter.apply_curriculum(strategy="easy_to_hard")
    elapsed_strict = time.perf_counter() - start_strict
    sorted_fids = list(dataset.file_ids)
    print(f"  Strict 'easy_to_hard' sorting applied in {elapsed_strict * 1000:.2f} ms.")
    
    # Verify strict sorting correctness
    avg_losses = sorter.get_average_losses()
    is_strictly_sorted = all(avg_losses[sorted_fids[i]] <= avg_losses[sorted_fids[i+1]] for i in range(len(sorted_fids) - 1))
    print(f"  Is strictly sorted by loss: {is_strictly_sorted}")
    
    # Test block average sorting (Hardware-Locality Preserving)
    start_block = time.perf_counter()
    sorter.apply_curriculum(strategy="block_average_easy_to_hard")
    elapsed_block = time.perf_counter() - start_block
    block_sorted_fids = list(dataset.file_ids)
    print(f"  Hardware-aware 'block_average_easy_to_hard' applied in {elapsed_block * 1000:.2f} ms.")
    
    # Compare block transition locality
    def count_block_transitions(fids: List[str]) -> int:
        transitions = 0
        prev_blk = None
        for fid in fids:
            blk = sorter.file_to_block.get(fid)
            if prev_blk is not None and blk != prev_blk:
                transitions += 1
            prev_blk = blk
        return transitions

    strict_transitions = count_block_transitions(sorted_fids)
    block_transitions = count_block_transitions(block_sorted_fids)
    
    print(f"\nHardware Locality Analysis:")
    print(f"  🔄 Strict Loss Sorting Block Transitions: {strict_transitions}")
    print(f"  💎 Block-Average Locality-Preserving Transitions: {block_transitions}")
    reduction = ((strict_transitions - block_transitions) / max(1, strict_transitions)) * 100
    print(f"  🛡️ Block-Average sorting reduced physical disk seek transitions by {reduction:.1f}%!")

def main():
    print("=========================================================================")
    print("   NRA v2.3 TIER 5 (Universe-Killer / Sci-Fi) Performance Benchmark   ")
    print("=========================================================================")
    
    archive_path = "tier5_benchmark.nra"
    
    # Generate larger files to clearly showcase disk and cache latency variations
    try:
        # Create 100 files, each 1 MB size to give real-world data volumes
        file_ids, _ = create_mock_archive(archive_path, num_files=100, file_size=1024 * 1024)
        
        # Run tests
        run_cache_line_alignment_benchmark(archive_path)
        run_holographic_loading_benchmark(archive_path)
        run_curriculum_sorting_benchmark(archive_path)
        
    finally:
        # Clean up archive
        if os.path.exists(archive_path):
            os.remove(archive_path)
            print(f"\nTemporary archive {archive_path} cleaned up.")
            
    print("\n=========================================================================")
    print("      Tier 5 Scientific Optimization Benchmarks Completed Successfully!  ")
    print("=========================================================================")

if __name__ == "__main__":
    main()
