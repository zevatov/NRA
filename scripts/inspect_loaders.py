import os
import sys
import time
import tarfile
import tempfile
import subprocess
import torch
from torch.utils.data import DataLoader
import datasets
import webdataset as wds

# Add nra-python to path so we can import nra_datasets
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nra-python")))
import nra
from nra_datasets import NRAMapDataset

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

def main():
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
    num_workers = 2
    
    print("\n--- Inspecting Loader Yields ---")
    
    # 1. NRA
    nra_ds = NraImageDataset(nra_path)
    nra_loader = DataLoader(nra_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    nra_batches = 0
    nra_samples = 0
    for inputs, targets in nra_loader:
        nra_batches += 1
        nra_samples += len(inputs)
    print(f"NRA Loader: batches={nra_batches}, total_samples={nra_samples}")
    
    # 2. WebDataset
    wds_ds = WdsImageDatasetWrapper(tar_path, num_files)
    wds_loader = DataLoader(wds_ds, batch_size=batch_size, num_workers=num_workers)
    wds_batches = 0
    wds_samples = 0
    for inputs, targets in wds_loader:
        wds_batches += 1
        wds_samples += len(inputs)
    print(f"WebDataset Loader: batches={wds_batches}, total_samples={wds_samples}")
    
    # 3. Arrow
    arrow_ds = ArrowImageDataset(arrow_path)
    arrow_loader = DataLoader(arrow_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    arrow_batches = 0
    arrow_samples = 0
    for inputs, targets in arrow_loader:
        arrow_batches += 1
        arrow_samples += len(inputs)
    print(f"Arrow Loader: batches={arrow_batches}, total_samples={arrow_samples}")
    
    # Cleanup
    os.remove(nra_path)
    os.remove(tar_path)
    shutil.rmtree(arrow_path)
    shutil.rmtree(tmp_dir)

if __name__ == "__main__":
    main()
