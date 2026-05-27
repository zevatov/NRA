import os
import sys
import time
import json
import tarfile
import tempfile
import subprocess
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import datasets
import webdataset as wds

# Add nra-python to path so we can import nra_datasets
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nra-python")))
import nra
from nra_datasets import NRAMapDataset

# Simple CNN model for benchmarking
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

def generate_synthetic_images(data_dir: str, num_files: int = 1000):
    os.makedirs(data_dir, exist_ok=True)
    # Generate 32x32 raw image bytes (like CIFAR-10)
    image_shape = (3, 32, 32)
    num_elements = 3 * 32 * 32
    # Standard float tensors flattened as bytes
    dummy_tensor = torch.randn(image_shape)
    # Convert tensor to raw bytes
    import io
    file_info = {}
    for i in range(num_files):
        name = f"image_{i:04d}.pt"
        path = os.path.join(data_dir, name)
        # Save raw tensor bytes
        buffer = io.BytesIO()
        torch.save(dummy_tensor, buffer)
        data = buffer.getvalue()
        with open(path, "wb") as f:
            f.write(data)
        file_info[name] = data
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

# Custom wrappers to load raw bytes into tensors
class NraImageDataset(torch.utils.data.Dataset):
    def __init__(self, nra_path: str):
        self.ds = NRAMapDataset(nra_path)
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, idx):
        file_id, raw_bytes = self.ds[idx]
        import io
        tensor = torch.load(io.BytesIO(raw_bytes))
        return tensor, torch.tensor(0, dtype=torch.long)

class ArrowImageDataset(torch.utils.data.Dataset):
    def __init__(self, arrow_path: str):
        self.ds = datasets.load_from_disk(arrow_path)
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, idx):
        item = self.ds[idx]
        import io
        tensor = torch.load(io.BytesIO(item["bin"]))
        return tensor, torch.tensor(0, dtype=torch.long)

class WdsImageDatasetWrapper(torch.utils.data.IterableDataset):
    def __init__(self, tar_path: str, num_files: int, shuffle_size: int = 0):
        if shuffle_size > 0:
            self.dataset = wds.WebDataset(tar_path, empty_check=False).shuffle(shuffle_size).to_tuple("pt")
        else:
            self.dataset = wds.WebDataset(tar_path, empty_check=False).to_tuple("pt")
        self.num_files = num_files
    def __len__(self):
        return self.num_files
    def __iter__(self):
        import io
        for item in self.dataset:
            # item[0] is the raw bytes of image_xxxx.pt
            tensor = torch.load(io.BytesIO(item[0]))
            yield tensor, torch.tensor(0, dtype=torch.long)

def run_training_benchmark(dataloader: DataLoader, model: nn.Module, device: torch.device, epochs: int = 2):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    
    model.to(device)
    model.train()
    
    # 1. Warmup Epoch to initialize workers (persistent_workers=True) and warm up GPU shader compilation
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
    durations = []
    io_wait_times = []
    
    for epoch in range(epochs):
        epoch_start = time.time()
        
        # Measure I/O latency (time waiting for the next batch)
        batch_start = time.time()
        
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            io_wait = time.time() - batch_start
            io_wait_times.append(io_wait)
            
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            batch_start = time.time()
            
        epoch_duration = time.time() - epoch_start
        durations.append(epoch_duration)
        
    avg_epoch_time = sum(durations) / len(durations)
    avg_io_wait = sum(io_wait_times) / len(io_wait_times)
    
    # Calculate GPU utilization ratio (approximate, based on computation time vs total time)
    compute_ratio = max(0.01, 1.0 - (avg_io_wait / (avg_epoch_time / len(dataloader))))
    
    return {
        "avg_epoch_time_sec": avg_epoch_time,
        "avg_io_wait_ms": avg_io_wait * 1000,
        "gpu_utilization_ratio": compute_ratio,
        "throughput_fps": len(dataloader.dataset) / avg_epoch_time if avg_epoch_time > 0 else 0
    }

def main():
    print("🧬 Starting GPU Training Data Pipeline Benchmark")
    
    # Check device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("   Using GPU: CUDA")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("   Using GPU: Apple Silicon MPS")
    else:
        device = torch.device("cpu")
        print("   No GPU found. Using CPU.")
        
    tmp_dir = tempfile.mkdtemp()
    src_data_dir = os.path.join(tmp_dir, "src_images")
    nra_path = os.path.join(tmp_dir, "images.nra")
    tar_path = os.path.join(tmp_dir, "images.tar")
    arrow_path = os.path.join(tmp_dir, "images_arrow")
    
    cli_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "target", "debug", "nra-cli"))
    if not os.path.exists(cli_path):
        cli_path = "nra-cli"
        
    num_files = 1000
    
    print(f"1. Generating {num_files} synthetic image tensors...")
    file_info = generate_synthetic_images(src_data_dir, num_files)
    
    print("2. Packaging archives...")
    create_tar_archive(src_data_dir, tar_path)
    create_nra_archive(src_data_dir, nra_path, cli_path)
    create_arrow_dataset(file_info, arrow_path)
    
    # Clean up source files
    import shutil
    shutil.rmtree(src_data_dir)
    
    results = {
        "sequential": {},
        "random": {}
    }
    
    # Common training parameters
    batch_size = 64
    num_workers = 2
    
    # --- TEST 1: SEQUENTIAL ACCESS (NO SHUFFLE) ---
    print(f"\n🔥 Running SEQUENTIAL training loop simulations (batch_size={batch_size}, workers={num_workers})...")
    
    # NRA Pipeline
    print("Benchmarking NRA Pipeline (Sequential)...")
    model = SimpleCNN()
    nra_ds = NraImageDataset(nra_path)
    nra_loader = DataLoader(nra_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, persistent_workers=(num_workers > 0))
    results["sequential"]["nra"] = run_training_benchmark(nra_loader, model, device)
    print(f"   NRA: Epoch Time={results['sequential']['nra']['avg_epoch_time_sec']:.2f}s | Throughput={results['sequential']['nra']['throughput_fps']:.1f} img/s | IO Wait={results['sequential']['nra']['avg_io_wait_ms']:.1f}ms | GPU Util={results['sequential']['nra']['gpu_utilization_ratio']*100:.1f}%")
    
    # 2. WebDataset Pipeline
    print("Benchmarking WebDataset Pipeline (Sequential)...")
    model = SimpleCNN()
    wds_ds = WdsImageDatasetWrapper(tar_path, num_files, shuffle_size=0)
    wds_loader = DataLoader(wds_ds, batch_size=batch_size, num_workers=num_workers, persistent_workers=(num_workers > 0))
    results["sequential"]["webdataset"] = run_training_benchmark(wds_loader, model, device)
    print(f"   WebDataset: Epoch Time={results['sequential']['webdataset']['avg_epoch_time_sec']:.2f}s | Throughput={results['sequential']['webdataset']['throughput_fps']:.1f} img/s | IO Wait={results['sequential']['webdataset']['avg_io_wait_ms']:.1f}ms | GPU Util={results['sequential']['webdataset']['gpu_utilization_ratio']*100:.1f}%")
    
    # 3. Arrow Pipeline
    print("Benchmarking Arrow Pipeline (Sequential)...")
    model = SimpleCNN()
    arrow_ds = ArrowImageDataset(arrow_path)
    arrow_loader = DataLoader(arrow_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, persistent_workers=(num_workers > 0))
    results["sequential"]["arrow"] = run_training_benchmark(arrow_loader, model, device)
    print(f"   Arrow: Epoch Time={results['sequential']['arrow']['avg_epoch_time_sec']:.2f}s | Throughput={results['sequential']['arrow']['throughput_fps']:.1f} img/s | IO Wait={results['sequential']['arrow']['avg_io_wait_ms']:.1f}ms | GPU Util={results['sequential']['arrow']['gpu_utilization_ratio']*100:.1f}%")

    # --- TEST 2: RANDOM ACCESS (SHUFFLE) ---
    print(f"\n🔥 Running RANDOM ACCESS training loop simulations (batch_size={batch_size}, workers={num_workers})...")
    
    # 1. NRA Pipeline
    print("Benchmarking NRA Pipeline (Random)...")
    model = SimpleCNN()
    nra_ds = NraImageDataset(nra_path)
    nra_loader = DataLoader(nra_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, persistent_workers=(num_workers > 0))
    results["random"]["nra"] = run_training_benchmark(nra_loader, model, device)
    print(f"   NRA: Epoch Time={results['random']['nra']['avg_epoch_time_sec']:.2f}s | Throughput={results['random']['nra']['throughput_fps']:.1f} img/s | IO Wait={results['random']['nra']['avg_io_wait_ms']:.1f}ms | GPU Util={results['random']['nra']['gpu_utilization_ratio']*100:.1f}%")
    
    # 2. WebDataset Pipeline
    print("Benchmarking WebDataset Pipeline (Random)...")
    model = SimpleCNN()
    wds_ds = WdsImageDatasetWrapper(tar_path, num_files, shuffle_size=1000)
    wds_loader = DataLoader(wds_ds, batch_size=batch_size, num_workers=num_workers, persistent_workers=(num_workers > 0))
    results["random"]["webdataset"] = run_training_benchmark(wds_loader, model, device)
    print(f"   WebDataset: Epoch Time={results['random']['webdataset']['avg_epoch_time_sec']:.2f}s | Throughput={results['random']['webdataset']['throughput_fps']:.1f} img/s | IO Wait={results['random']['webdataset']['avg_io_wait_ms']:.1f}ms | GPU Util={results['random']['webdataset']['gpu_utilization_ratio']*100:.1f}%")
    
    # 3. Arrow Pipeline
    print("Benchmarking Arrow Pipeline (Random)...")
    model = SimpleCNN()
    arrow_ds = ArrowImageDataset(arrow_path)
    arrow_loader = DataLoader(arrow_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, persistent_workers=(num_workers > 0))
    results["random"]["arrow"] = run_training_benchmark(arrow_loader, model, device)
    print(f"   Arrow: Epoch Time={results['random']['arrow']['avg_epoch_time_sec']:.2f}s | Throughput={results['random']['arrow']['throughput_fps']:.1f} img/s | IO Wait={results['random']['arrow']['avg_io_wait_ms']:.1f}ms | GPU Util={results['random']['arrow']['gpu_utilization_ratio']*100:.1f}%")

    # Save results
    output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "docs", "assets", "benchmark_gpu_results.json"))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"\n🎉 GPU Training benchmark complete! Results saved to {output_path}")
    
    # Cleanup
    os.remove(nra_path)
    os.remove(tar_path)
    shutil.rmtree(arrow_path)
    shutil.rmtree(tmp_dir)

if __name__ == "__main__":
    main()
