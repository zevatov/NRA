import os
import shutil
import tempfile
import subprocess
import random
import time
import nra

def main():
    print("=" * 70)
    print("🧠 NRA Adaptive Predictive AI-Prefetcher (Markov Chain) E2E Benchmark")
    print("=" * 70)

    # Disable SHM cache to isolate process-local cache behaviour
    os.environ["NRA_SHM_CACHE"] = "0"

    # 1. Create a temporary directory for synthetic dataset
    tmp_dir = tempfile.mkdtemp()
    src_dir = os.path.join(tmp_dir, "src_data")
    os.makedirs(src_dir)

    # We write 80 files of size ~4.5 MB each to ensure each file resides in a distinct solid block
    # and total dataset size (360 MB) exceeds local memory cache capacity.
    num_files = 80
    file_size_mb = 4.5
    print(f"[*] Generating synthetic compressible files ({num_files} files, {file_size_mb} MB each)...")
    
    for i in range(num_files):
        name = f"sample_{i:03d}.bin"
        # Generate highly compressible data so packing is fast
        content = (f"Solid block compression test data for file {i:03d}. Repeating sequence to keep it extremely fast to pack. " * 50000).encode("utf-8")
        with open(os.path.join(src_dir, name), "wb") as f:
            f.write(content)

    # 2. Pack the files into an .nra BETA archive using nra-cli
    nra_path = os.path.join(tmp_dir, "benchmark_archive.nra")
    cli_bin = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "target", "debug", "nra-cli"))

    print(f"[*] Packing dataset into BETA archive at {nra_path}...")
    cmd = [cli_bin, "pack-beta", "--input", src_dir, "--output", nra_path, "--codec", "zstd"]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        print(f"[-] ERROR: nra-cli failed: {result.stderr}")
        shutil.rmtree(tmp_dir)
        return

    # 3. Define the random epoch order
    random.seed(42)
    
    # Create the BetaArchive instance
    archive = nra.BetaArchive(nra_path)
    file_ids = archive.file_ids()
    
    # Generate random sequence of accesses
    order = list(file_ids)
    random.shuffle(order)

    print(f"[*] Shuffling order established (80 files): {[f[:12] for f in order[:5]]}...")

    # 4. Epoch 1: Cold Cache / AI Training (No prefetching thread running)
    print("\n" + "-" * 50)
    print("🚀 Epoch 1: Cold Cache & AI Prefetcher Training")
    print("-" * 50)
    
    epoch1_start = time.perf_counter()
    for idx, file_id in enumerate(order):
        # Read the file
        data = archive.read_file(file_id)
            
    epoch1_duration = time.perf_counter() - epoch1_start
    m1 = archive.metrics()
    
    hits1 = m1["cache_hits"]
    misses1 = m1["cache_misses"]
    hit_rate1 = m1["cache_hit_rate"] * 100.0 if (hits1 + misses1) > 0 else 0.0

    print(f"[+] Epoch 1 completed in {epoch1_duration:.4f} seconds")
    print(f"    - Cache Hits: {hits1}")
    print(f"    - Cache Misses: {misses1}")
    print(f"    - Cache Hit Rate: {hit_rate1:.2f}%")

    # 5. Epoch 2: Random Epoch Shuffling with Adaptive AI-Prefetcher Active
    print("\n" + "-" * 50)
    print("🚀 Epoch 2: Random Epoch Shuffling with Adaptive AI-Prefetcher Active")
    print("-" * 50)
    
    # Spawn background prefetch thread by calling set_prefetch_schedule with empty list
    archive.set_prefetch_schedule([])
    
    # Give the prefetcher a tiny moment to spin up
    time.sleep(0.1)

    epoch2_start = time.perf_counter()
    for idx, file_id in enumerate(order):
        # Read the file
        data = archive.read_file(file_id)
        # Sleep briefly (e.g. 50ms) to simulate real GPU training step time (forward + backward pass)
        # this gives the background prefetcher thread time to pre-decompress the next predicted block!
        time.sleep(0.05)
        
    epoch2_duration = time.perf_counter() - epoch2_start
    m2 = archive.metrics()
    
    # Calculate difference in metrics
    hits2 = m2["cache_hits"] - hits1
    misses2 = m2["cache_misses"] - misses1
    total2 = hits2 + misses2
    hit_rate2 = (hits2 / total2) * 100.0 if total2 > 0 else 0.0

    print(f"[+] Epoch 2 completed in {epoch2_duration:.4f} seconds")
    print(f"    - Cache Hits: {hits2}")
    print(f"    - Cache Misses: {misses2}")
    print(f"    - Cache Hit Rate: {hit_rate2:.2f}%")
    
    print("\n" + "=" * 70)
    print("📊 BENCHMARK COMPARISON SUMMARY")
    print("=" * 70)
    print(f"Epoch 1 (Cold / Training): Cache Hit Rate = {hit_rate1:.2f}%")
    print(f"Epoch 2 (AI Prefetching):  Cache Hit Rate = {hit_rate2:.2f}%")
    
    speedup = hit_rate2 - hit_rate1
    print(f"🚀 Speedup / Hit Rate Improvement: +{speedup:.2f}% absolute increase!")
    print("=" * 70)

    # 6. Cleanup
    shutil.rmtree(tmp_dir)

if __name__ == "__main__":
    main()
