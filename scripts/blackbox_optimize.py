import os
import sys
import time
import json
import shutil
import tempfile
import subprocess
from typing import Dict, Any, List, Tuple
import torch
from torch.utils.data import DataLoader
import datasets

# Add nra-python to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nra-python")))
import nra
from nra_datasets import NRAMapDataset

def download_and_extract_datasets(cache_dir: str) -> Tuple[str, str, str]:
    print("📥 Loading datasets from Hugging Face...")
    os.makedirs(cache_dir, exist_ok=True)
    
    # 1. Wikitext (text)
    wiki_in = os.path.join(cache_dir, "wikitext_in")
    if not os.path.exists(wiki_in) or len(os.listdir(wiki_in)) < 100:
        shutil.rmtree(wiki_in, ignore_errors=True)
        os.makedirs(wiki_in)
        ds = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        print(f"   - Writing Wikitext samples to {wiki_in}...")
        count = 0
        for idx, row in enumerate(ds):
            text = row["text"].strip()
            if len(text) > 50:
                with open(os.path.join(wiki_in, f"text_{count:05d}.txt"), "w", encoding="utf-8") as f:
                    f.write(text)
                count += 1
                if count >= 300:
                    break
    
    # 2. Pokemon (mixed: image + json)
    pokemon_in = os.path.join(cache_dir, "pokemon_in")
    if not os.path.exists(pokemon_in) or len(os.listdir(pokemon_in)) < 100:
        shutil.rmtree(pokemon_in, ignore_errors=True)
        os.makedirs(pokemon_in)
        ds = datasets.load_dataset("svjack/pokemon-blip-captions-en-zh", split="train[:150]")
        print(f"   - Writing Pokemon samples to {pokemon_in}...")
        for idx, row in enumerate(ds):
            img = row["image"]
            img.save(os.path.join(pokemon_in, f"poke_{idx:04d}.png"))
            meta = {"en": row.get("en_text", ""), "zh": row.get("zh_text", "")}
            with open(os.path.join(pokemon_in, f"poke_{idx:04d}.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f)
                
    # 3. Cat and Dog (images only)
    food_in = os.path.join(cache_dir, "catsdogs_in")
    if not os.path.exists(food_in) or len(os.listdir(food_in)) < 100:
        shutil.rmtree(food_in, ignore_errors=True)
        os.makedirs(food_in)
        ds = datasets.load_dataset("Bingsu/cat_and_dog", split="test[:150]")
        print(f"   - Writing Cat and Dog samples to {food_in}...")
        for idx, row in enumerate(ds):
            img = row["image"]
            img.save(os.path.join(food_in, f"catdog_{idx:04d}.jpg"))
            
    print("✅ All datasets successfully loaded and cached.")
    return wiki_in, pokemon_in, food_in

def run_pytorch_benchmark(nra_path: str, num_workers: int = 2, prefetch_depth: int = 16) -> Dict[str, float]:
    """Measures DataLoader throughput (FPS) and Cold Start latency."""
    # Set prefetch lookahead environment variable for python-loader
    os.environ["NRA_PREFETCH_DEPTH"] = str(prefetch_depth)
    
    try:
        dataset = NRAMapDataset(nra_path)
        loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=num_workers)
        
        start_time = time.time()
        first_batch_time = None
        total_files = 0
        
        # Draw samples
        for idx, batch in enumerate(loader):
            if first_batch_time is None:
                first_batch_time = time.time() - start_time
            total_files += len(batch[0])
            
        epoch_time = time.time() - start_time
        throughput = total_files / epoch_time if epoch_time > 0 else 0.0
        
        return {
            "pytorch_cold_start_sec": first_batch_time if first_batch_time else 0.0,
            "pytorch_epoch_sec": epoch_time,
            "pytorch_throughput_fps": throughput
        }
    except Exception as e:
        print(f"⚠️ PyTorch benchmark warning: {e}")
        return {
            "pytorch_cold_start_sec": 0.0,
            "pytorch_epoch_sec": 0.0,
            "pytorch_throughput_fps": 0.0
        }

def run_pack_benchmark(
    cli_path: str, 
    input_dir: str, 
    output_path: str, 
    zstd_level: int, 
    use_dict: bool,
    cdc_bypass: bool,
    cdc_min: str = "2048",
    cdc_avg: str = "8192",
    cdc_max: str = "32768",
    threads: int = 4
) -> Dict[str, Any]:
    # Configure env vars for Rust core
    os.environ["NRA_CDC_BYPASS"] = "true" if cdc_bypass else "false"
    os.environ["NRA_CDC_MIN"] = cdc_min
    os.environ["NRA_CDC_AVG"] = cdc_avg
    os.environ["NRA_CDC_MAX"] = cdc_max
    os.environ["RAYON_NUM_THREADS"] = str(threads)
    
    cmd = [
        cli_path, "pack-beta", 
        "--input", input_dir, 
        "--output", output_path,
        "--zstd-level", str(zstd_level)
    ]
    if use_dict:
        cmd.append("--dictionary")
        
    start_time = time.time()
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    pack_time = time.time() - start_time
    
    if result.returncode != 0:
        raise RuntimeError(f"nra-cli pack failed: {result.stderr}")
        
    archive_size = os.path.getsize(output_path)
    
    return {
        "pack_time_sec": pack_time,
        "archive_size_bytes": archive_size,
    }

def main():
    print("🧬 Starting NRA Black-Box Parameter Sweep Optimizer")
    
    # 1. Paths configuration
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    
    cli_path = os.path.join(project_root, "target", "release", "nra-cli")
    if not os.path.exists(cli_path):
        print("🛠️ release build of nra-cli not found. Compiling now...")
        subprocess.run(["cargo", "build", "--release"], cwd=project_root)
        if not os.path.exists(cli_path):
            raise FileNotFoundError(f"Failed to compile nra-cli at {cli_path}")
            
    cache_dir = os.path.join(project_root, ".benchmark_data", "hf_cache")
    wiki_in, pokemon_in, food_in = download_and_extract_datasets(cache_dir)
    
    # 2. Define configurations to sweep
    # We do a coordinate sweep to test each parameter dimension efficiently
    base_config = {
        "zstd_level": 3,
        "use_dict": True,
        "cdc_bypass": True,
        "cdc_min": "2048",
        "cdc_avg": "8192",
        "cdc_max": "32768",
        "threads": 4,
        "prefetch_depth": 16
    }
    
    sweeps = [
        # Baseline
        ("baseline", base_config),
        
        # Zstd Level Sweeps
        ("zstd_lv1", {**base_config, "zstd_level": 1}),
        ("zstd_lv7", {**base_config, "zstd_level": 7}),
        ("zstd_lv12", {**base_config, "zstd_level": 12}),
        ("zstd_lv19", {**base_config, "zstd_level": 19}),
        
        # Dictionary Sweep
        ("no_dict", {**base_config, "use_dict": False}),
        
        # CDC Layout Bypass Sweeps
        ("no_bypass_cdc", {**base_config, "cdc_bypass": False}),
        ("cdc_fine", {**base_config, "cdc_bypass": False, "cdc_min": "1024", "cdc_avg": "4096", "cdc_max": "16384"}),
        ("cdc_coarse", {**base_config, "cdc_bypass": False, "cdc_min": "8192", "cdc_avg": "32768", "cdc_max": "131072"}),
        
        # Rayon Thread Sweeps
        ("threads_1", {**base_config, "threads": 1}),
        ("threads_8", {**base_config, "threads": 8}),
        
        # Prefetch Depth Sweeps
        ("prefetch_0", {**base_config, "prefetch_depth": 0}),
        ("prefetch_4", {**base_config, "prefetch_depth": 4}),
        ("prefetch_32", {**base_config, "prefetch_depth": 32})
    ]
    
    history = {}
    
    datasets_to_test = [
        ("wikitext", wiki_in),
        ("pokemon", pokemon_in),
        ("catsdogs", food_in)
    ]
    
    tmp_out_dir = tempfile.mkdtemp()
    
    try:
        for ds_name, ds_path in datasets_to_test:
            print(f"\n🚀 Sweeping dataset: {ds_name.upper()} ({ds_path})")
            history[ds_name] = []
            
            for config_name, cfg in sweeps:
                print(f"   [Config: {config_name}] Zstd={cfg['zstd_level']} Dict={cfg['use_dict']} Bypass={cfg['cdc_bypass']} CDC_Avg={cfg['cdc_avg']} Threads={cfg['threads']} Prefetch={cfg['prefetch_depth']}")
                
                nra_output = os.path.join(tmp_out_dir, f"test_{ds_name}_{config_name}.nra")
                
                try:
                    # 1. Run pack benchmark
                    pack_res = run_pack_benchmark(
                        cli_path=cli_path,
                        input_dir=ds_path,
                        output_path=nra_output,
                        zstd_level=cfg["zstd_level"],
                        use_dict=cfg["use_dict"],
                        cdc_bypass=cfg["cdc_bypass"],
                        cdc_min=cfg["cdc_min"],
                        cdc_avg=cfg["cdc_avg"],
                        cdc_max=cfg["cdc_max"],
                        threads=cfg["threads"]
                    )
                    
                    # 2. Run PyTorch dataloader benchmark
                    pytorch_res = run_pytorch_benchmark(
                        nra_path=nra_output,
                        num_workers=2,
                        prefetch_depth=cfg["prefetch_depth"]
                    )
                    
                    # Merge results
                    res = {
                        "config_name": config_name,
                        "parameters": cfg,
                        **pack_res,
                        **pytorch_res
                    }
                    history[ds_name].append(res)
                    
                    # Cleanup output file
                    if os.path.exists(nra_output):
                        os.remove(nra_output)
                        
                except Exception as e:
                    print(f"      ❌ Config {config_name} failed: {e}")
                    
    finally:
        shutil.rmtree(tmp_out_dir, ignore_errors=True)
        
    # 3. Save logs to docs/assets
    output_log_path = os.path.join(project_root, "docs", "assets", "blackbox_results.json")
    os.makedirs(os.path.dirname(output_log_path), exist_ok=True)
    with open(output_log_path, "w") as f:
        json.dump(history, f, indent=4)
        
    print(f"\n🎉 Black-box parameter sweep completed! JSON results saved to {output_log_path}")

if __name__ == "__main__":
    main()
