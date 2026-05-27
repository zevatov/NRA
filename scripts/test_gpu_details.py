import os
import sys
import time
import tarfile
import tempfile
import subprocess
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import datasets
import webdataset as wds

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nra-python")))
import nra
from nra_datasets import NRAMapDataset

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
    image_shape = (3, 32, 32)
    dummy_tensor = torch.randn(image_shape)
    import io
    file_info = {}
    for i in range(num_files):
        name = f"image_{i:04d}.pt"
        path = os.path.join(data_dir, name)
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

def create_arrow_dataset(file_info: dict, arrow_path: str):
    data = {"file_id": [], "bin": []}
    for name, content in file_info.items():
        data["file_id"].append(name)
        data["bin"].append(content)
    ds = datasets.Dataset.from_dict(data)
    ds.save_to_disk(arrow_path)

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
    def __init__(self, tar_path: str, num_files: int):
        self.dataset = wds.WebDataset(tar_path, empty_check=False).to_tuple("pt")
        self.num_files = num_files
    def __len__(self):
        return self.num_files
    def __iter__(self):
        import io
        for item in self.dataset:
            tensor = torch.load(io.BytesIO(item[0]))
            yield tensor, torch.tensor(0, dtype=torch.long)

def run_training_epochs(dataloader: DataLoader, model: nn.Module, device: torch.device, name: str, epochs: int = 5):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    model.to(device)
    model.train()
    
    print(f"\n--- {name} training on {device} ---")
    for epoch in range(epochs):
        start_time = time.time()
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        epoch_time = time.time() - start_time
        print(f"  Epoch {epoch+1}/{epochs}: {epoch_time:.3f}s")

def main():
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")
    
    tmp_dir = tempfile.mkdtemp()
    src_data_dir = os.path.join(tmp_dir, "src_images")
    nra_path = os.path.join(tmp_dir, "images.nra")
    tar_path = os.path.join(tmp_dir, "images.tar")
    arrow_path = os.path.join(tmp_dir, "images_arrow")
    
    cli_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "target", "debug", "nra-cli"))
    if not os.path.exists(cli_path):
        cli_path = "nra-cli"
        
    num_files = 1000
    file_info = generate_synthetic_images(src_data_dir, num_files)
    create_tar_archive(src_data_dir, tar_path)
    create_nra_archive(src_data_dir, nra_path, cli_path)
    create_arrow_dataset(file_info, arrow_path)
    
    import shutil
    shutil.rmtree(src_data_dir)
    
    batch_size = 64
    
    # 1. Warm up the MPS device (to eliminate shader compilation overhead from the comparison)
    print("\nWarmup model...")
    warmup_model = SimpleCNN().to(device)
    warmup_input = torch.randn(batch_size, 3, 32, 32).to(device)
    warmup_target = torch.zeros(batch_size, dtype=torch.long).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(warmup_model.parameters(), lr=0.01)
    for _ in range(5):
        optimizer.zero_grad()
        loss = criterion(warmup_model(warmup_input), warmup_target)
        loss.backward()
        optimizer.step()
    print("Warmup complete.")
    
    # 2. Test NRA with num_workers = 0 vs 2
    nra_ds = NraImageDataset(nra_path)
    run_training_epochs(
        DataLoader(nra_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        SimpleCNN(), device, "NRA (workers=0, shuffle=True)"
    )
    run_training_epochs(
        DataLoader(nra_ds, batch_size=batch_size, shuffle=True, num_workers=2),
        SimpleCNN(), device, "NRA (workers=2, shuffle=True)"
    )
    
    # 3. Test WebDataset with num_workers = 0 vs 2
    wds_ds = WdsImageDatasetWrapper(tar_path, num_files)
    run_training_epochs(
        DataLoader(wds_ds, batch_size=batch_size, num_workers=0),
        SimpleCNN(), device, "WebDataset (workers=0)"
    )
    run_training_epochs(
        DataLoader(wds_ds, batch_size=batch_size, num_workers=2),
        SimpleCNN(), device, "WebDataset (workers=2)"
    )
    
    # 4. Test Arrow with num_workers = 0 vs 2
    arrow_ds = ArrowImageDataset(arrow_path)
    run_training_epochs(
        DataLoader(arrow_ds, batch_size=batch_size, shuffle=True, num_workers=0),
        SimpleCNN(), device, "Arrow (workers=0, shuffle=True)"
    )
    run_training_epochs(
        DataLoader(arrow_ds, batch_size=batch_size, shuffle=True, num_workers=2),
        SimpleCNN(), device, "Arrow (workers=2, shuffle=True)"
    )
    
    # Cleanup
    os.remove(nra_path)
    os.remove(tar_path)
    shutil.rmtree(arrow_path)
    shutil.rmtree(tmp_dir)

if __name__ == "__main__":
    main()
