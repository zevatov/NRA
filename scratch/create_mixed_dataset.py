import os
import sys
import io
import pickle
import time
import numpy as np
from PIL import Image
import webdataset as wds
from datasets import load_dataset
from huggingface_hub import HfApi, create_repo

# Add nra-python packages to path
sys.path.insert(0, "/Users/stanislav/Desktop/проекты/NRA/nra/nra-python")
import nra
from nra_datasets.pytorch import NRAIterableDataset

def _hf_token():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN or HUGGING_FACE_HUB_TOKEN must be set")
    return token

def pil_to_bytes(img):
    buf = io.BytesIO()
    if img.mode != 'RGB' and img.mode != 'L':
        img = img.convert('RGB')
    img.save(buf, format="JPEG")
    return buf.getvalue()

def main():
    workspace_dir = "/Users/stanislav/Desktop/проекты/NRA/nra"
    data_dir = os.path.join(workspace_dir, "scratch", "benchmark_data")
    os.makedirs(data_dir, exist_ok=True)

    nra_path = os.path.join(data_dir, "mixed_train.nra")
    tar_path = os.path.join(data_dir, "mixed_train.tar")

    num_samples = 500
    print(f"📥 Loading real datasets to construct 500 heterogeneous samples...")
    
    # 1. Load real datasets
    print("Loading Imagenette...")
    ds_img = load_dataset("ShaomuTan/imagenette", "160px", split="train", trust_remote_code=True)
    
    print("Loading Minds14 (Speech)...")
    ds_audio = load_dataset("PolyAI/minds14", "en-US", split="train", trust_remote_code=True)
    
    print("Loading Wikitext-103...")
    ds_text = load_dataset("wikitext", "wikitext-103-v1", split="train", trust_remote_code=True)
    
    print(f"Dataset sizes: ImageNette={len(ds_img)}, Minds14={len(ds_audio)}, Wikitext={len(ds_text)}")

    # 2. Combine modalities
    samples = []
    for i in range(num_samples):
        # Retrieve real items modulo dataset lengths to avoid overflow
        img_item = ds_img[i % len(ds_img)]
        audio_item = ds_audio[i % len(ds_audio)]
        
        # Wikitext has empty lines, find a non-empty text line
        text_idx = i
        text_line = ""
        while not text_line.strip() and text_idx < len(ds_text):
            text_line = ds_text[text_idx]["text"]
            text_idx += 1
        if not text_line.strip():
            text_line = "Fallback real text sample placeholder for benchmarking."

        img_bytes = pil_to_bytes(img_item["image"])
        
        audio_arr = audio_item["audio"]["array"]
        # Convert audio to bytes like in speech_commands preparation
        audio_bytes = audio_arr.tobytes()
        sr = audio_item["audio"]["sampling_rate"]
        label = img_item["label"]

        sample = {
            "key": f"sample_{i:06d}",
            "image": img_bytes,
            "text": text_line.strip(),
            "audio": audio_bytes,
            "sampling_rate": sr,
            "label": label
        }
        samples.append(sample)

    print(f"Successfully combined {len(samples)} real samples.")

    # 3. Pack to NRA
    print("Packing to NRA Archive...")
    t0 = time.perf_counter()
    writer = nra.BetaWriter()
    for s in samples:
        data = pickle.dumps({
            "image": s["image"],
            "text": s["text"],
            "audio": s["audio"],
            "sampling_rate": s["sampling_rate"],
            "label": s["label"]
        })
        writer.add_file(f"{s['key']}.pkl", data)
    writer.save(nra_path)
    nra_time = time.perf_counter() - t0
    nra_size = os.path.getsize(nra_path)
    print(f"NRA Archive saved: {nra_size / (1024 * 1024):.3f} MB in {nra_time:.2f} seconds.")

    # 4. Pack to WebDataset (TAR)
    print("Packing to WebDataset (TAR)...")
    t0 = time.perf_counter()
    with wds.TarWriter(tar_path) as sink:
        for s in samples:
            data = pickle.dumps({
                "image": s["image"],
                "text": s["text"],
                "audio": s["audio"],
                "sampling_rate": s["sampling_rate"],
                "label": s["label"]
            })
            sink.write({
                "__key__": s["key"],
                "pkl": data
            })
    tar_time = time.perf_counter() - t0
    tar_size = os.path.getsize(tar_path)
    print(f"WebDataset TAR saved: {tar_size / (1024 * 1024):.3f} MB in {tar_time:.2f} seconds.")

    # 5. Verification
    print("Verifying NRA archive reading...")
    ds = NRAIterableDataset(
        nra_path,
        prefetch_lookahead=0,
        auto_metamorphic=False,
        transform=pickle.loads,
        return_tensors=False,
        adaptive_relativistic_balance=False
    )
    
    count = 0
    for file_id, sample in ds:
        assert "image" in sample, "Missing image modality!"
        assert "text" in sample, "Missing text modality!"
        assert "audio" in sample, "Missing audio modality!"
        assert sample["sampling_rate"] > 0, "Invalid sampling rate!"
        count += 1
    
    assert count == num_samples, f"Sample count mismatch: {count} vs {num_samples}"
    print(f"Verification PASSED! Read all {count} samples successfully.")

    # 6. Upload to Hugging Face
    hf_token = _hf_token()
    api = HfApi(token=hf_token)
    user_info = api.whoami()
    username = user_info["name"]
    repo_id = f"{username}/nra-benchmark-v2"
    
    print(f"Uploading mixed_train.nra to {repo_id}...")
    api.upload_file(
        path_or_fileobj=nra_path,
        path_in_repo="mixed_train.nra",
        repo_id=repo_id,
        repo_type="dataset",
        token=hf_token
    )

    print(f"Uploading mixed_train.tar to {repo_id}...")
    api.upload_file(
        path_or_fileobj=tar_path,
        path_in_repo="mixed_train.tar",
        repo_id=repo_id,
        repo_type="dataset",
        token=hf_token
    )
    print("Upload complete!")

if __name__ == "__main__":
    main()
