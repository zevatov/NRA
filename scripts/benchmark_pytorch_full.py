import os
import sys
import time
import json
import tarfile
import tempfile
import subprocess
from typing import Dict, Any

import torch
from torch.utils.data import DataLoader
import datasets
import webdataset as wds

# Add nra-python to path so we can import nra_datasets
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nra-python")))
import nra
from nra_datasets import NRAMapDataset, NRAIterableDataset

def generate_synthetic_data(data_dir: str, num_files: int = 1000, file_size_kb: int = 128):
    os.makedirs(data_dir, exist_ok=True)
    content = b"A" * (file_size_kb * 1024)
    file_info = {}
    for i in range(num_files):
        name = f"sample_{i:04d}.bin"
        path = os.path.join(data_dir, name)
        with open(path, "wb") as f:
            f.write(content)
        file_info[name] = content
    return file_info

def create_tar_archive(data_dir: str, tar_path: str):
    with tarfile.open(tar_path, "w") as tar:
        for name in sorted(os.listdir(data_dir)):
            path = os.path.join(data_dir, name)
            tar.add(path, arcname=name)

def create_nra_archive(data_dir: str, nra_path: str, cli_path: str):
    cmd = [cli_path, "pack-beta", "--input", data_dir, "--output", nra_path]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"nra-cli failed: {result.stderr}")

def create_arrow_dataset(file_info: Dict[str, bytes], arrow_path: str):
    data = {"file_id": [], "bin": []}
    for name, content in file_info.items():
        data["file_id"].append(name)
        data["bin"].append(content)
    ds = datasets.Dataset.from_dict(data)
    ds.save_to_disk(arrow_path)

# Custom HuggingFace PyTorch dataset wrapper
class ArrowDataset(torch.utils.data.Dataset):
    def __init__(self, arrow_path: str, return_tensors: bool = False):
        self.ds = datasets.load_from_disk(arrow_path)
        self.return_tensors = return_tensors
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, idx):
        item = self.ds[idx]
        val = item["bin"]
        if self.return_tensors:
            val = torch.frombuffer(val, dtype=torch.uint8)
        return item["file_id"], val

# Custom WebDataset wrapper that handles PyTorch sharding and sizes
class WdsDatasetWrapper(torch.utils.data.IterableDataset):
    def __init__(self, tar_path: str, num_files: int, return_tensors: bool = False):
        self.dataset = wds.WebDataset(tar_path, empty_check=False).to_tuple("bin")
        self.num_files = num_files
        self.return_tensors = return_tensors
    def __len__(self):
        return self.num_files
    def __iter__(self):
        for item in self.dataset:
            val = item[0]
            if self.return_tensors:
                val = torch.frombuffer(val, dtype=torch.uint8)
            yield (val,)

def run_benchmark_epoch(dataloader: DataLoader, desc: str, num_workers: int):
    cold_start_sec = 0.0
    
    if num_workers > 0:
        # Run a warmup epoch to initialize workers, and measure cold start here
        start_warmup = time.time()
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx == 0:
                cold_start_sec = time.time() - start_warmup
            pass
            
    # Now run the measured epoch
    start_time = time.time()
    first_batch_time = None
    total_files = 0
    
    for batch_idx, batch in enumerate(dataloader):
        if first_batch_time is None:
            first_batch_time = time.time() - start_time
        
        # Unpack based on dataset type
        if isinstance(batch, list) or isinstance(batch, tuple):
            val = batch[0]
            if isinstance(val, list) or isinstance(val, tuple) or hasattr(val, '__len__'):
                total_files += len(val)
            else:
                total_files += 64  # Fallback
        else:
            total_files += len(batch)
            
    epoch_time = time.time() - start_time
    throughput = total_files / epoch_time if epoch_time > 0 else 0
    return {
        "cold_start_sec": cold_start_sec if num_workers > 0 else first_batch_time,
        "epoch_time_sec": epoch_time,
        "throughput_fps": throughput
    }

def main():
    print("🧬 Starting NRA vs WebDataset vs Arrow PyTorch DataLoader Benchmark")
    
    tmp_dir = tempfile.mkdtemp()
    src_data_dir = os.path.join(tmp_dir, "src_data")
    nra_path = os.path.join(tmp_dir, "dataset.nra")
    tar_path = os.path.join(tmp_dir, "dataset.tar")
    arrow_path = os.path.join(tmp_dir, "dataset_arrow")
    
    cli_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "target", "release", "nra-cli"))
    if not os.path.exists(cli_path):
        cli_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "target", "debug", "nra-cli"))
    if not os.path.exists(cli_path):
        # Fallback to release binary or try cargo build
        cli_path = "nra-cli"
        
    num_files = 1500
    file_size_kb = 128
    
    print(f"1. Generating {num_files} synthetic files ({file_size_kb} KB each)...")
    file_info = generate_synthetic_data(src_data_dir, num_files, file_size_kb)
    
    print("2. Packaging archives...")
    create_tar_archive(src_data_dir, tar_path)
    print("   - Tar/WebDataset packed.")
    
    create_nra_archive(src_data_dir, nra_path, cli_path)
    print("   - NRA packed.")
    
    create_arrow_dataset(file_info, arrow_path)
    print("   - HuggingFace Arrow packed.")
    
    # Clean up source files to measure true archive performance
    import shutil
    shutil.rmtree(src_data_dir)
    
    workers_options = [0, 2, 4]
    modes = [False, True] # False = Bytes (pickle IPC), True = Tensors (shared memory IPC)
    
    results = {
        "nra_map_bytes": {},
        "nra_map_tensors": {},
        "nra_iterable_bytes": {},
        "nra_iterable_tensors": {},
        "webdataset_bytes": {},
        "webdataset_tensors": {},
        "arrow_bytes": {},
        "arrow_tensors": {}
    }
    
    print("\n🔥 Running benchmarks...")
    
    for return_tensors in modes:
        mode_desc = "Tensors (Shared Memory IPC)" if return_tensors else "Bytes (Pickle IPC)"
        print(f"\n==========================================")
        print(f" Mode: {mode_desc}")
        print(f"==========================================")
        
        nra_map_key = "nra_map_tensors" if return_tensors else "nra_map_bytes"
        nra_iterable_key = "nra_iterable_tensors" if return_tensors else "nra_iterable_bytes"
        wds_key = "webdataset_tensors" if return_tensors else "webdataset_bytes"
        arrow_key = "arrow_tensors" if return_tensors else "arrow_bytes"
        
        for num_workers in workers_options:
            print(f"\n--- num_workers = {num_workers} ---")
            
            # 1. NRA Map Dataset
            nra_map_ds = NRAMapDataset(nra_path, return_tensors=return_tensors)
            nra_map_loader = DataLoader(nra_map_ds, batch_size=64, shuffle=True, num_workers=num_workers, persistent_workers=(num_workers > 0))
            nra_map_res = run_benchmark_epoch(nra_map_loader, f"NRA Map (workers={num_workers})", num_workers)
            results[nra_map_key][num_workers] = nra_map_res
            print(f"NRA Map: Cold Start={nra_map_res['cold_start_sec']:.3f}s | Throughput={nra_map_res['throughput_fps']:.1f} fps")
            
            # 2. NRA Iterable Dataset
            nra_iter_ds = NRAIterableDataset(nra_path, shuffle_mode="block_window", return_tensors=return_tensors)
            nra_iter_loader = DataLoader(nra_iter_ds, batch_size=64, num_workers=num_workers, persistent_workers=(num_workers > 0))
            nra_iter_res = run_benchmark_epoch(nra_iter_loader, f"NRA Iterable (workers={num_workers})", num_workers)
            results[nra_iterable_key][num_workers] = nra_iter_res
            print(f"NRA Iterable: Cold Start={nra_iter_res['cold_start_sec']:.3f}s | Throughput={nra_iter_res['throughput_fps']:.1f} fps")
            
            # 3. WebDataset
            wds_ds = WdsDatasetWrapper(tar_path, num_files, return_tensors=return_tensors)
            wds_loader = DataLoader(wds_ds, batch_size=64, num_workers=num_workers, persistent_workers=(num_workers > 0))
            wds_res = run_benchmark_epoch(wds_loader, f"WebDataset (workers={num_workers})", num_workers)
            results[wds_key][num_workers] = wds_res
            print(f"WebDataset: Cold Start={wds_res['cold_start_sec']:.3f}s | Throughput={wds_res['throughput_fps']:.1f} fps")
            
            # 4. Arrow Dataset
            arrow_ds = ArrowDataset(arrow_path, return_tensors=return_tensors)
            arrow_loader = DataLoader(arrow_ds, batch_size=64, shuffle=True, num_workers=num_workers, persistent_workers=(num_workers > 0))
            arrow_res = run_benchmark_epoch(arrow_loader, f"Arrow (workers={num_workers})", num_workers)
            results[arrow_key][num_workers] = arrow_res
            print(f"Arrow: Cold Start={arrow_res['cold_start_sec']:.3f}s | Throughput={arrow_res['throughput_fps']:.1f} fps")

    # Save results to output file
    output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "docs", "assets", "benchmark_pytorch_results.json"))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"\n🎉 Benchmark complete! Results saved to {output_path}")
    
    # Cleanup temporary archives
    os.remove(nra_path)
    os.remove(tar_path)
    shutil.rmtree(arrow_path)
    shutil.rmtree(tmp_dir)

if __name__ == "__main__":
    main()
