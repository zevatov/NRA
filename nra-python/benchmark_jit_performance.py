import os
import time
import shutil
import tempfile
from torch.utils.data import DataLoader
from nra_datasets.jit_converter import AutoDataset

def create_mock_images_folder(folder_path, count=5000, size_kb=100):
    """Create a folder with mock binary files simulating images."""
    os.makedirs(folder_path, exist_ok=True)
    dummy_data = b"\x00" * (size_kb * 1024)
    for i in range(count):
        file_path = os.path.join(folder_path, f"img_{i:06d}.jpg")
        with open(file_path, "wb") as f:
            f.write(dummy_data)

def benchmark_dataloader(loader, desc):
    """Iterate through the dataloader and measure FPS."""
    start_time = time.perf_counter()
    total_samples = 0
    for batch in loader:
        keys, data = batch
        total_samples += len(keys)
        
    duration = time.perf_counter() - start_time
    fps = total_samples / duration
    print(f"📊 {desc:35s}: Read {total_samples} files in {duration:.3f}s | Speed: {fps:10.1f} FPS")
    return fps

def main():
    print("🚀 Starting Real-World JIT Performance Benchmark on Mac...")
    
    # Create temp directory
    temp_dir = tempfile.mkdtemp()
    src_folder = os.path.join(temp_dir, "raw_dataset")
    cache_dir = os.path.join(temp_dir, "nra_cache")
    
    file_count = 3000
    file_size_kb = 50 # 50 KB per file
    
    try:
        print(f"📦 Step 1: Generating {file_count} raw mock images (each {file_size_kb} KB) in local folder...")
        t0 = time.perf_counter()
        create_mock_images_folder(src_folder, count=file_count, size_kb=file_size_kb)
        print(f"✅ Generated in {time.perf_counter() - t0:.2f}s.")
        
        # 1. Benchmark raw folder reading via normal PyTorch DataLoader (num_workers=4)
        from nra_datasets.jit_converter import FolderDataset
        raw_dataset = FolderDataset(src_folder)
        raw_loader = DataLoader(raw_dataset, batch_size=64, shuffle=True, num_workers=4, persistent_workers=True)
        
        print("\n🔥 Benchmark 1: Measuring Raw Local Folder Read Speed...")
        # Warmup
        for _ in next(iter(raw_loader)): pass
        raw_fps = benchmark_dataloader(raw_loader, "Raw Local OS Folder (num_workers=4)")
        
        # 2. Benchmark NRA AutoDataset Epoch 0 (Compilation in background)
        print("\n🔥 Benchmark 2: Measuring NRA AutoDataset Epoch 0 (JIT compiling in BG)...")
        jit_dataset = AutoDataset(src_folder, cache_dir=cache_dir)
        jit_loader = DataLoader(jit_dataset, batch_size=64, shuffle=True, num_workers=4, persistent_workers=True)
        
        # Iterating Epoch 0 while compiler builds the archive in background
        epoch0_fps = benchmark_dataloader(jit_loader, "NRA JIT Epoch 0 (num_workers=4)")
        
        # Wait for compiler to finish compilation
        print("⏳ Waiting for JIT background compilation to complete...")
        start_wait = time.perf_counter()
        while not jit_dataset.is_compiled:
            time.sleep(0.1)
        print(f"✅ JIT compilation finished in {time.perf_counter() - start_wait:.2f}s.")
        
        # 3. Benchmark NRA AutoDataset Epoch 1 (Reading from local compiled NRA mmap)
        print("\n🔥 Benchmark 3: Measuring NRA AutoDataset Epoch 1 (Pure Local NRA)...")
        epoch1_fps = benchmark_dataloader(jit_loader, "NRA JIT Epoch 1 (num_workers=4)")
        
        # Speed progression analysis
        print("\n📈 Speed progression summary:")
        print(f"  - Raw Folder Reading : {raw_fps:.1f} FPS")
        print(f"  - NRA JIT Epoch 0    : {epoch0_fps:.1f} FPS")
        print(f"  - NRA JIT Epoch 1    : {epoch1_fps:.1f} FPS")
        print(f"  - Speedup Factor     : {epoch1_fps / raw_fps:.2f}x faster than raw local OS folder!")
        
    finally:
        shutil.rmtree(temp_dir)

if __name__ == "__main__":
    main()
