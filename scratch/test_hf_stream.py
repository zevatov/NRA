import os
import sys
import numpy as np
import torch
import time
from datasets import load_dataset
from torch.utils.data import DataLoader

def _hf_token():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN or HUGGING_FACE_HUB_TOKEN must be set")
    return token

os.environ.setdefault("HF_TOKEN", _hf_token())

def test_minds_collate():
    print("Testing Minds14 collate...")
    try:
        ds = load_dataset("PolyAI/minds14", "en-US", split="train", streaming=True)
        
        def transform_sample(sample):
            for k, v in list(sample.items()):
                if hasattr(v, "get_all_samples"): # AudioDecoder
                    audio_samples = v.get_all_samples()
                    arr = audio_samples.data.squeeze(0).numpy()
                    target_len = 80000
                    if len(arr) < target_len:
                        arr = np.pad(arr, (0, target_len - len(arr)))
                    else:
                        arr = arr[:target_len]
                    sample[k] = {
                        "array": arr,
                        "sampling_rate": audio_samples.sample_rate
                    }
            return sample
            
        ds = ds.map(transform_sample)
        loader = DataLoader(ds, batch_size=32)
        iterator = iter(loader)
        batch = next(iterator)
        print("Success! Minds14 batch keys:", batch.keys())
        print("audio array shape in batch:", batch["audio"]["array"].shape)
    except Exception as e:
        print("Failed Minds14 collate:", e)

def test_imagenette_collate():
    print("\nTesting Imagenette collate...")
    try:
        ds = load_dataset("ShaomuTan/imagenette", "160px", split="train", streaming=True)
        
        def transform_sample(sample):
            for k, v in list(sample.items()):
                if hasattr(v, "convert"): # PIL Image
                    v = v.resize((160, 160))
                    sample[k] = np.array(v)
            return sample
            
        ds = ds.map(transform_sample)
        loader = DataLoader(ds, batch_size=32)
        iterator = iter(loader)
        batch = next(iterator)
        print("Success! Imagenette batch keys:", batch.keys())
        print("image shape in batch:", batch["image"].shape)
    except Exception as e:
        print("Failed Imagenette collate:", e)

test_minds_collate()
test_imagenette_collate()
