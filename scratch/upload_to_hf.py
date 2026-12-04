import os
import sys
import io
import pickle
import time
from datasets import load_dataset
import webdataset as wds
from huggingface_hub import HfApi, create_repo

# Add nra-python packages to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nra-python")))
import nra

def _hf_token():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN or HUGGING_FACE_HUB_TOKEN must be set")
    return token

def pil_to_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def main():
    workspace_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(workspace_dir, "scratch", "benchmark_data")
    os.makedirs(data_dir, exist_ok=True)
    
    nra_path = os.path.join(data_dir, "mnist_train.nra")
    tar_path = os.path.join(data_dir, "mnist_train.tar")
    
    print("📥 Loading MNIST dataset from Hugging Face...")
    mnist = load_dataset("mnist", split="train")
    print(f"Loaded {len(mnist)} samples.")
    
    # 1. Write NRA Archive
    print("📦 Packing MNIST to NRA Archive...")
    t0 = time.perf_counter()
    writer = nra.BetaWriter()
    for i, sample in enumerate(mnist):
        data = {
            "image": pil_to_bytes(sample["image"]),
            "label": sample["label"]
        }
        writer.add_file(f"sample_{i:06d}.pkl", pickle.dumps(data))
    writer.save(nra_path)
    nra_time = time.perf_counter() - t0
    nra_size = os.path.getsize(nra_path) / (1024 * 1024)
    print(f"NRA Archive saved: {nra_size:.3f} MB in {nra_time:.2f} seconds.")
    
    # 2. Write WebDataset Tar
    print("📦 Packing MNIST to WebDataset (TAR)...")
    t0 = time.perf_counter()
    with wds.TarWriter(tar_path) as sink:
        for i, sample in enumerate(mnist):
            data = {
                "image": pil_to_bytes(sample["image"]),
                "label": sample["label"]
            }
            sink.write({
                "__key__": f"sample_{i:06d}",
                "pkl": pickle.dumps(data)
            })
    tar_time = time.perf_counter() - t0
    tar_size = os.path.getsize(tar_path) / (1024 * 1024)
    print(f"WebDataset TAR saved: {tar_size:.3f} MB in {tar_time:.2f} seconds.")
    
    # 3. Upload to Hugging Face
    print("🔑 Authenticating with Hugging Face...")
    hf_token = _hf_token()
    api = HfApi(token=hf_token)
    user_info = api.whoami()
    username = user_info["name"]
    repo_id = f"{username}/nra-mnist-benchmark"
    
    print(f"Creating/getting Hugging Face dataset repository: {repo_id}")
    create_repo(repo_id=repo_id, repo_type="dataset", token=hf_token, exist_ok=True)
    
    print(f"📤 Uploading {nra_path} to Hugging Face...")
    api.upload_file(
        path_or_fileobj=nra_path,
        path_in_repo="mnist_train.nra",
        repo_id=repo_id,
        repo_type="dataset",
        token=hf_token
    )
    
    print(f"📤 Uploading {tar_path} to Hugging Face...")
    api.upload_file(
        path_or_fileobj=tar_path,
        path_in_repo="mnist_train.tar",
        repo_id=repo_id,
        repo_type="dataset",
        token=hf_token
    )
    
    print(f"✅ Finished uploading to: https://huggingface.co/datasets/{repo_id}")

if __name__ == "__main__":
    main()
