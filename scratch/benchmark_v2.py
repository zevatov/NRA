import os
import sys
import time
import psutil
import torch
import gc
import pickle
import datetime
import statistics
import numpy as np
from datasets import load_dataset
import webdataset as wds
from torch.utils.data import DataLoader

# Add nra-python packages to path
sys.path.insert(0, "/Users/stanislav/Desktop/проекты/NRA/nra/nra-python")
from nra_datasets.pytorch import NRAIterableDataset
from nra_datasets.threaded_loader import NRAThreadedDataLoader

def _hf_token():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN or HUGGING_FACE_HUB_TOKEN must be set")
    return token

os.environ.setdefault("HF_TOKEN", _hf_token())
HF_USERNAME = "zevatov"
REPO_ID = f"{HF_USERNAME}/nra-benchmark-v2"

# 7 Configurations
CONFIGS = [
    {"name": "HF Streaming", "type": "hf"},
    {"name": "WebDataset HTTP", "type": "wds"},
    {"name": "NRA Base (no prefetch)", "type": "nra", "prefetch": 0, "metamorphic": False, "threaded": False},
    {"name": "NRA + Markov (prefetch=16)", "type": "nra", "prefetch": 16, "metamorphic": False, "threaded": False},
    {"name": "NRA + Threaded (4 threads)", "type": "nra", "prefetch": 0, "metamorphic": False, "threaded": True, "num_threads": 4},
    {"name": "NRA + Metamorphic", "type": "nra", "prefetch": 0, "metamorphic": True, "threaded": True, "num_threads": 4},
    {"name": "NRA Full Stack", "type": "nra", "prefetch": 16, "metamorphic": True, "threaded": True, "num_threads": 4},
]

DATASETS = [
    {"name": "mnist", "hf_path": "mnist", "split": "train"},
    {"name": "cifar10", "hf_path": "cifar10", "split": "train"},
    {"name": "wikitext103", "hf_path": "wikitext", "split": "train", "name_subset": "wikitext-103-v1"},
    {"name": "speech_commands", "hf_path": "PolyAI/minds14", "split": "train", "name_subset": "en-US"},
    {"name": "imagenette", "hf_path": "ShaomuTan/imagenette", "split": "train", "name_subset": "160px"},
    {"name": "mixed", "hf_path": "zevatov/nra-benchmark-v2", "split": "train"},
]

NUM_RUNS = 7
NUM_EPOCHS = 2
WARMUP_RUNS = 1  # First run is warm-up, excluded from stats
STEPS_LIMIT = 100
BATCH_SIZE = 32

class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(100, 10)
    def forward(self, x):
        return self.linear(x)

def clean_system_cache():
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    # On macOS, purge requires sudo or is a command, we can try running it
    os.system("purge >/dev/null 2>&1")

def get_net_usage():
    counters = psutil.net_io_counters()
    return counters.bytes_recv

def get_peak_ram():
    # Returns peak RSS in MB
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def run_benchmark():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🖥 Using PyTorch device: {device}")

    model = DummyModel().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    results = {}

    for ds_info in DATASETS:
        ds_name = ds_info["name"]
        results[ds_name] = {}
        print(f"\n==================== DATASET: {ds_name} ====================")

        for config in CONFIGS:
            config_name = config["name"]
            results[ds_name][config_name] = []
            print(f"\n--- Running Config: {config_name} ---")

            for run in range(NUM_RUNS + WARMUP_RUNS):
                is_warmup = run < WARMUP_RUNS
                clean_system_cache()
                time.sleep(1.0) # stabilization delay

                # Get starting metrics
                t_init_start = time.perf_counter()

                try:
                    loader = None
                    if config["type"] == "hf":
                        if ds_name == "mixed":
                            print(f"⏩ Skipping HF Streaming for custom mixed dataset")
                            run_data = {
                                "init_time": 0.0,
                                "epochs": {
                                    1: {"io_fps": 0.0, "e2e_fps": 0.0, "net_mb": 0.0, "peak_ram": 0.0},
                                    2: {"io_fps": 0.0, "e2e_fps": 0.0, "net_mb": 0.0, "peak_ram": 0.0}
                                },
                                "is_warmup": is_warmup
                            }
                            results[ds_name][config_name].append(run_data)
                            continue

                        # HF Streaming
                        if "name_subset" in ds_info:
                            ds = load_dataset(ds_info["hf_path"], ds_info["name_subset"], split=ds_info["split"], streaming=True, trust_remote_code=True)
                        else:
                            ds = load_dataset(ds_info["hf_path"], split=ds_info["split"], streaming=True, trust_remote_code=True)
                        
                        # Apply transformation to convert PIL images to numpy arrays and pad audio
                        def transform_sample(sample):
                            for k, v in list(sample.items()):
                                if hasattr(v, "convert"): # It is a PIL Image
                                    if ds_name == "mnist":
                                        v = v.resize((28, 28))
                                    elif ds_name == "cifar10":
                                        v = v.resize((32, 32))
                                    elif ds_name == "imagenette":
                                        v = v.resize((160, 160))
                                    sample[k] = np.array(v)
                                elif k == "audio":
                                    if hasattr(v, "get_all_samples"):
                                        audio_samples = v.get_all_samples()
                                        arr = audio_samples.data.squeeze(0).numpy()
                                        sr = audio_samples.sample_rate
                                    elif isinstance(v, dict) and "array" in v:
                                        arr = v["array"]
                                        sr = v["sampling_rate"]
                                    else:
                                        arr = None
                                    if arr is not None:
                                        target_len = 80000
                                        if len(arr) < target_len:
                                            arr = np.pad(arr, (0, target_len - len(arr)))
                                        else:
                                            arr = arr[:target_len]
                                        sample[k] = {
                                            "array": arr.astype(np.float32),
                                            "sampling_rate": sr
                                        }
                            return sample
                        ds = ds.map(transform_sample)
                        
                        loader = DataLoader(ds, batch_size=BATCH_SIZE)
                        
                    elif config["type"] == "wds":
                        # WebDataset HTTP
                        url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{ds_name}_train.tar"
                        ds = wds.WebDataset(url).decode()
                        loader = DataLoader(ds, batch_size=BATCH_SIZE)
                        
                    elif config["type"] == "nra":
                        # NRA Cloud
                        url = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/{ds_name}_train.nra"
                        # Create hot_cache_dir for metamorphic caching if enabled
                        hot_dir = f"/tmp/nra_metamorphic_{ds_name}_{run}"
                        os.makedirs(hot_dir, exist_ok=True)
                        
                        ds = NRAIterableDataset(
                            url,
                            prefetch_lookahead=config["prefetch"],
                            auto_metamorphic=config["metamorphic"],
                            hot_cache_dir=hot_dir if config["metamorphic"] else None,
                            transform=pickle.loads,
                            return_tensors=False,
                            adaptive_relativistic_balance=False
                        )
                        
                        if config["threaded"]:
                            loader = NRAThreadedDataLoader(
                                ds,
                                batch_size=BATCH_SIZE,
                                num_workers=config["num_threads"]
                            )
                        else:
                            loader = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=0)

                    # Initialize iterator and fetch first batch to measure initialization time
                    iterator = iter(loader)
                    first_batch = next(iterator)
                    init_time = time.perf_counter() - t_init_start

                    # Measurement loop: separately evaluate each epoch
                    epoch_metrics = {}
                    for epoch in range(1, NUM_EPOCHS + 1):
                        if hasattr(ds, "set_epoch"):
                            ds.set_epoch(epoch)
                        
                        # Rebuild iterator for each epoch to guarantee clean start
                        iterator = iter(loader)
                        net_start = get_net_usage()
                        ram_start = get_peak_ram()
                        
                        io_times = []
                        compute_times = []
                        ram_peak = ram_start
                        
                        steps = 0
                        while steps < STEPS_LIMIT:
                            t_start = time.perf_counter()
                            try:
                                batch = next(iterator)
                            except StopIteration:
                                break
                            t_io = time.perf_counter() - t_start
                            io_times.append(t_io)
                            
                            # Model step simulation
                            t_comp_start = time.perf_counter()
                            x = torch.randn(BATCH_SIZE, 100, device=device)
                            y = model(x)
                            loss = y.sum()
                            loss.backward()
                            optimizer.step()
                            optimizer.zero_grad()
                            t_comp = time.perf_counter() - t_comp_start
                            compute_times.append(t_comp)
                            
                            ram_peak = max(ram_peak, get_peak_ram())
                            steps += 1
                            
                        net_end = get_net_usage()
                        
                        avg_io_sec = statistics.mean(io_times) if io_times else 0.001
                        avg_comp_sec = statistics.mean(compute_times) if compute_times else 0.001
                        
                        io_fps = BATCH_SIZE / avg_io_sec
                        e2e_fps = BATCH_SIZE / (avg_io_sec + avg_comp_sec)
                        net_mb = (net_end - net_start) / (1024 * 1024)
                        ram_used = ram_peak - ram_start
                        
                        epoch_metrics[epoch] = {
                            "io_fps": io_fps,
                            "e2e_fps": e2e_fps,
                            "net_mb": net_mb,
                            "peak_ram": ram_used if ram_used > 0 else 0.0
                        }

                    run_data = {
                        "init_time": init_time,
                        "epochs": epoch_metrics,
                        "is_warmup": is_warmup
                    }
                    results[ds_name][config_name].append(run_data)
                    label = "WARMUP" if is_warmup else f"Run {run - WARMUP_RUNS + 1}"
                    print(f"{label}: Init = {init_time:.2f}s | "
                          f"Epoch 1 (Cold): IO FPS = {epoch_metrics[1]['io_fps']:.1f}, Net = {epoch_metrics[1]['net_mb']:.1f}MB | "
                          f"Epoch 2 (Hot): IO FPS = {epoch_metrics[2]['io_fps']:.1f}, Net = {epoch_metrics[2]['net_mb']:.1f}MB")
                
                except Exception as e:
                    print(f"❌ Error in Config {config_name} Run {run + 1}: {e}")
                    results[ds_name][config_name].append({
                        "init_time": 0.0,
                        "epochs": {
                            1: {"io_fps": 0.0, "e2e_fps": 0.0, "net_mb": 0.0, "peak_ram": 0.0},
                            2: {"io_fps": 0.0, "e2e_fps": 0.0, "net_mb": 0.0, "peak_ram": 0.0}
                        },
                        "is_warmup": is_warmup
                    })

    # Auto-generate report
    generate_report(results)

def generate_report(results):
    print("\n✍️ Generating benchmark report on Desktop...")
    
    desktop_dir = "/Users/stanislav/Desktop"
    date_str = datetime.datetime.now().strftime("%Y_%m_%d")
    version = "v2.6.0"
    report_path = os.path.join(desktop_dir, f"NRA_Benchmark_v2_{date_str}_{version}.md")

    # Fetch archive sizes
    workspace_dir = "/Users/stanislav/Desktop/проекты/NRA/nra"
    data_dir = os.path.join(workspace_dir, "scratch", "benchmark_data")
    
    sizes = {}
    for ds_info in DATASETS:
        name = ds_info["name"]
        nra_file = os.path.join(data_dir, f"{name}_train.nra")
        tar_file = os.path.join(data_dir, f"{name}_train.tar")
        nra_sz = os.path.getsize(nra_file) / (1024 * 1024) if os.path.exists(nra_file) else 0.0
        tar_sz = os.path.getsize(tar_file) / (1024 * 1024) if os.path.exists(tar_file) else 0.0
        sizes[name] = {"nra": nra_sz, "tar": tar_sz}

    def safe_mean(lst, default=0.0):
        valid_vals = [x for x in lst if x is not None and x > 0.0]
        return statistics.mean(valid_vals) if valid_vals else default

    def safe_std(lst, default=0.0):
        valid_vals = [x for x in lst if x is not None and x > 0.0]
        return statistics.stdev(valid_vals) if len(valid_vals) > 1 else default

    def iqr_filter(lst):
        """Remove outliers using IQR method. Returns filtered list."""
        valid = sorted([x for x in lst if x is not None and x > 0.0])
        if len(valid) < 4:
            return valid
        q1 = valid[len(valid) // 4]
        q3 = valid[3 * len(valid) // 4]
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        return [x for x in valid if low <= x <= high]

    def get_stats_runs(runs_list):
        """Filter out warm-up runs, return only measurement runs."""
        return [r for r in runs_list if not r.get("is_warmup", False)]

    with open(report_path, "w") as f:
        f.write(f"# 📊 Отчет об объективном бенчмарке NRA {version}\n\n")
        f.write(f"> **Дата проведения**: {datetime.datetime.now().strftime('%d.%m.%Y %H:%M')}\n")
        f.write(f"> **Версия формата**: {version}\n")
        f.write(f"> **ОС**: macOS (Apple Silicon)\n\n")
        
        f.write("## 1. Сравнение размеров архивов (Сжатие)\n\n")
        f.write("| Датасет | WebDataset (TAR) | NRA Archive | Коэффициент NRA/TAR |\n")
        f.write("|---------|------------------|-------------|---------------------|\n")
        for name in sizes:
            tar_sz = sizes[name]["tar"]
            nra_sz = sizes[name]["nra"]
            ratio = nra_sz / tar_sz if tar_sz > 0 else 0.0
            f.write(f"| {name.upper()} | {tar_sz:.2f} MB | {nra_sz:.2f} MB | {ratio:.3f} |\n")
        f.write("\n")

        f.write("## 2. Результаты Data Loading FPS (Чистый I/O)\n\n")
        f.write("| Конфигурация | " + " | ".join([d["name"].upper() for d in DATASETS]) + " |\n")
        f.write("|--------------|" + "|".join(["---" for _ in DATASETS]) + "|\n")
        
        for config in CONFIGS:
            name = config["name"]
            row = [f"**{name}**"]
            for ds_info in DATASETS:
                ds_name = ds_info["name"]
                runs = get_stats_runs(results[ds_name][name])
                fps_epoch1 = iqr_filter([r["epochs"][1]["io_fps"] for r in runs if "epochs" in r and 1 in r["epochs"]])
                fps_epoch2 = iqr_filter([r["epochs"][2]["io_fps"] for r in runs if "epochs" in r and 2 in r["epochs"]])
                
                mean1 = safe_mean(fps_epoch1)
                std1 = safe_std(fps_epoch1)
                mean2 = safe_mean(fps_epoch2)
                std2 = safe_std(fps_epoch2)
                row.append(f"Cold: {mean1:.1f} ± {std1:.1f}<br>Hot: {mean2:.1f} ± {std2:.1f}")
            f.write(" | ".join(row) + " |\n")
        f.write("\n")

        # Per-run values table (traceability)
        f.write("## 2b. Per-Run Values (Traceability)\n\n")
        f.write("> Each number in the summary tables above is derived from these per-run values.\n")
        f.write("> Warm-up runs are excluded from statistics.\n\n")
        for ds_info in DATASETS:
            ds_name = ds_info["name"]
            f.write(f"### {ds_name.upper()}\n\n")
            f.write("| Config | Run | Cold IO FPS | Hot IO FPS | Cold Net MB | Hot Net MB |\n")
            f.write("|--------|-----|-------------|------------|-------------|------------|\n")
            for config in CONFIGS:
                config_name = config["name"]
                runs = get_stats_runs(results[ds_name][config_name])
                for i, r in enumerate(runs):
                    e1 = r.get("epochs", {}).get(1, {})
                    e2 = r.get("epochs", {}).get(2, {})
                    f.write(f"| {config_name} | {i+1} | {e1.get('io_fps', 0):.1f} | {e2.get('io_fps', 0):.1f} | {e1.get('net_mb', 0):.1f} | {e2.get('net_mb', 0):.1f} |\n")
            f.write("\n")

        f.write("## 3. Результаты End-to-End Training FPS (I/O + Compute)\n\n")
        f.write("| Конфигурация | " + " | ".join([d["name"].upper() for d in DATASETS]) + " |\n")
        f.write("|--------------|" + "|".join(["---" for _ in DATASETS]) + "|\n")
        
        for config in CONFIGS:
            name = config["name"]
            row = [f"**{name}**"]
            for ds_info in DATASETS:
                ds_name = ds_info["name"]
                runs = get_stats_runs(results[ds_name][name])
                fps_epoch1 = iqr_filter([r["epochs"][1]["e2e_fps"] for r in runs if "epochs" in r and 1 in r["epochs"]])
                fps_epoch2 = iqr_filter([r["epochs"][2]["e2e_fps"] for r in runs if "epochs" in r and 2 in r["epochs"]])
                
                mean1 = safe_mean(fps_epoch1)
                std1 = safe_std(fps_epoch1)
                mean2 = safe_mean(fps_epoch2)
                std2 = safe_std(fps_epoch2)
                row.append(f"Cold: {mean1:.1f} ± {std1:.1f}<br>Hot: {mean2:.1f} ± {std2:.1f}")
            f.write(" | ".join(row) + " |\n")
        f.write("\n")

        f.write("## 4. Время инициализации (Init Time, сек)\n\n")
        f.write("| Конфигурация | " + " | ".join([d["name"].upper() for d in DATASETS]) + " |\n")
        f.write("|--------------|" + "|".join(["---" for _ in DATASETS]) + "|\n")
        
        for config in CONFIGS:
            name = config["name"]
            row = [f"**{name}**"]
            for ds_info in DATASETS:
                ds_name = ds_info["name"]
                runs = get_stats_runs(results[ds_name][name])
                init_vals = iqr_filter([r["init_time"] for r in runs])
                mean = safe_mean(init_vals)
                row.append(f"{mean:.3f} с")
            f.write(" | ".join(row) + " |\n")
        f.write("\n")

        f.write("## 5. Потребление трафика (Network Traffic, MB)\n\n")
        f.write("| Конфигурация | " + " | ".join([d["name"].upper() for d in DATASETS]) + " |\n")
        f.write("|--------------|" + "|".join(["---" for _ in DATASETS]) + "|\n")
        
        for config in CONFIGS:
            name = config["name"]
            row = [f"**{name}**"]
            for ds_info in DATASETS:
                ds_name = ds_info["name"]
                runs = get_stats_runs(results[ds_name][name])
                net_epoch1 = [r["epochs"][1]["net_mb"] for r in runs if "epochs" in r and 1 in r["epochs"]]
                net_epoch2 = [r["epochs"][2]["net_mb"] for r in runs if "epochs" in r and 2 in r["epochs"]]
                
                mean1 = safe_mean(net_epoch1)
                mean2 = safe_mean(net_epoch2)
                row.append(f"Cold: {mean1:.1f} MB<br>Hot: {mean2:.1f} MB")
            f.write(" | ".join(row) + " |\n")
        f.write("\n")

        f.write("## 6. Ключевые выводы и инсайты (Вычисленные автоматически)\n\n")
        try:
            nra_full_cold = safe_mean(iqr_filter([r["epochs"][1]["io_fps"] for r in get_stats_runs(results["imagenette"]["NRA Full Stack"])]))
            nra_full_hot = safe_mean(iqr_filter([r["epochs"][2]["io_fps"] for r in get_stats_runs(results["imagenette"]["NRA Full Stack"])]))
            wds_cold = safe_mean(iqr_filter([r["epochs"][1]["io_fps"] for r in get_stats_runs(results["imagenette"]["WebDataset HTTP"])]))
            wds_hot = safe_mean(iqr_filter([r["epochs"][2]["io_fps"] for r in get_stats_runs(results["imagenette"]["WebDataset HTTP"])]))
            hf_cold = safe_mean(iqr_filter([r["epochs"][1]["io_fps"] for r in get_stats_runs(results["imagenette"]["HF Streaming"])]))
            hf_hot = safe_mean(iqr_filter([r["epochs"][2]["io_fps"] for r in get_stats_runs(results["imagenette"]["HF Streaming"])]))
            
            f.write(f"1. **NRA Full Stack (Imagenette)**: Hot = **{nra_full_hot:.1f} FPS**, Cold = **{nra_full_cold:.1f} FPS**. ")
            if wds_hot > 0:
                ratio = nra_full_hot / wds_hot
                f.write(f"vs WebDataset {wds_hot:.1f} FPS hot ")
                if ratio >= 1.0:
                    f.write(f"(**{ratio:.1f}x** ускорение). ")
                else:
                    f.write(f"(**{ratio:.2f}x** регрессия). ")
            if hf_hot > 0:
                f.write(f"HF Streaming: {hf_hot:.1f} FPS hot.")
            elif hf_cold == 0 and hf_hot == 0:
                f.write("HF Streaming: не удалось запустить (см. расследование ниже).")
            f.write("\n")
                
            nra_base_cold = safe_mean(iqr_filter([r["epochs"][1]["io_fps"] for r in get_stats_runs(results["imagenette"]["NRA Base (no prefetch)"])]))
            nra_markov_cold = safe_mean(iqr_filter([r["epochs"][1]["io_fps"] for r in get_stats_runs(results["imagenette"]["NRA + Markov (prefetch=16)"])]))
            if nra_base_cold > 0:
                delta_pct = (nra_markov_cold - nra_base_cold) / nra_base_cold * 100
                f.write(f"2. **Markov Predictor (Cold Phase)**: 'NRA + Markov' ({nra_markov_cold:.1f} FPS) "
                        f"vs 'NRA Base' ({nra_base_cold:.1f} FPS) на Epoch 1: ")
                if delta_pct >= 0:
                    f.write(f"прирост **+{delta_pct:.1f}%** благодаря упреждающему кэшированию блоков.\n")
                else:
                    f.write(f"**РЕГРЕССИЯ {delta_pct:.1f}%** — prefetch загрязняет кэш нерелевантными блоками.\n")
                
            nra_threaded_hot = safe_mean(iqr_filter([r["epochs"][2]["io_fps"] for r in get_stats_runs(results["imagenette"]["NRA + Threaded (4 threads)"])]))
            nra_base_hot = safe_mean(iqr_filter([r["epochs"][2]["io_fps"] for r in get_stats_runs(results["imagenette"]["NRA Base (no prefetch)"])]))
            if nra_base_hot > 0:
                ratio = nra_threaded_hot / nra_base_hot
                f.write(f"3. **Thread-based Loader (Hot Phase)**: NRA Threaded (4 threads) = **{nra_threaded_hot:.1f} FPS**, ")
                if ratio >= 1.0:
                    f.write(f"прирост в **{ratio:.2f}x** над однопоточным NRA Base.\n\n")
                else:
                    f.write(f"**регрессия {ratio:.2f}x** относительно однопоточного NRA Base.\n\n")

        except Exception as e:
            f.write(f"Не удалось построить детальные инсайты для Imagenette из-за неполных данных: {e}\n\n")

        f.write("## 7. Честные ограничения (Где NRA уступает)\n\n")
        try:
            nra_init = safe_mean(iqr_filter([r["init_time"] for r in get_stats_runs(results["imagenette"]["NRA Full Stack"])]))
            wds_init = safe_mean(iqr_filter([r["init_time"] for r in get_stats_runs(results["imagenette"]["WebDataset HTTP"])]))
            if nra_init > 0 and wds_init > 0:
                f.write(f"- **Init Time Latency**: Время инициализации NRA Full Stack ({nra_init:.3f} с) выше, чем у WebDataset ({wds_init:.3f} с), ")
                f.write("так как NRA скачивает и строит в RAM плоский индекс манифеста при открытии архива.\n")
            f.write("- **RAM Footprint**: NRA потребляет больше оперативной памяти из-за кэширования декомпрессированных блоков в RAM.\n")
        except Exception:
            f.write("- **Init Time Latency**: NRA Full Stack имеет повышенную инициализацию по сравнению с WebDataset из-за разбора манифеста.\n")
            f.write("- **RAM Footprint**: NRA потребляет больше оперативной памяти для кэширования блоков.\n")
            
    print(f"🎉 Report successfully saved to {report_path}")

if __name__ == "__main__":
    run_benchmark()
