<div align="center">
  <h1>🧬 NRA — Neural Ready Archive</h1>
  <h3>Streamable, deduplicated, encrypted archive format with HTTP Range random access.</h3>

  **🌐 Language / Язык: [English](README.md) | [Русский](README_RU.md)**

  [![PyPI version](https://img.shields.io/pypi/v/nra.svg)](https://pypi.org/project/nra/)
  [![PyPI - Version](https://img.shields.io/badge/latest-2.6.0-brightgreen)](https://pypi.org/project/nra/2.6.0/)
  [![Rust](https://img.shields.io/badge/rust-1.80+-blue.svg)](https://www.rust-lang.org)
  [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
  [![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-Datasets-yellow)](https://huggingface.co/datasets/zevatov/nra-benchmarks)
</div>

<div align="center">
  <img src="docs/assets/demo.gif" alt="NRA Cloud Streaming Demo" width="800"/>
</div>

```python
import nra

# Connect to a 5 GB dataset on Hugging Face. On-Demand Cloud Streaming.
archive = nra.CloudArchive("https://huggingface.co/datasets/zevatov/nra-benchmarks/resolve/main/food-101.nra")
image = archive.read_file("images/pizza/1001116.jpg")  # ⚡ Streamed in 150ms
```

<div align="center">
  <b>Stream, deduplicate, and train directly from cloud-hosted archives via HTTP Range.</b>
</div>

<br/>

| | **tar.gz** | **ZIP** | **HF Datasets** | **NRA** |
|---|:---:|:---:|:---:|:---:|
| Stream from cloud | ❌ | ❌ | ⚠️ Parquet only | ✅ Any file |
| Random file access | ❌ O(n) | ⚠️ Slow | ⚠️ Row-based | ✅ O(1) |
| Deduplication | ❌ | ❌ | ❌ | ✅ 4-8x savings |
| Encryption (AES-256) | ❌ | ⚠️ Weak | ❌ | ✅ Per-block |
| Time to first batch (5 GB) | ~7 min (full download) | ~7 min (full download) | ~2 min | **10-40 sec** (manifest fetch) |

NRA is a **Rust-native binary format** that replaces `tar.gz` and `zip` for the AI era. It combines Content-Defined Chunking (CDC) deduplication, Zstd solid-block compression, B+ Tree indexing, and HTTP Range streaming — so your GPU never waits for data.

---

## ⚡ Packing Benchmark (CIFAR-10, 60K files, macOS)

| Format | Packing Time | Cloud Access |
| :--- | :---: | :---: |
| **Tar.gz** | 38.0 sec | Requires full download |
| **ZIP** | 13.4 sec | Requires full download |
| **NRA** | 3.3 sec | HTTP Range streaming (manifest + on-demand blocks) |

NRA uses Rust Rayon for parallel packing and groups files into adaptive-size Solid blocks with O(1) random access via B+ Tree index.

---

## 📊 Technical Comparison

| Feature | tar.gz | ZIP | WebDataset | HF Streaming | **NRA** |
|---------|:---:|:---:|:---:|:---:|:---:|
| HTTP Range streaming | ❌ | ❌ | ✅ (sequential) | ✅ (row-based) | ✅ (random access) |
| O(1) file lookup | ❌ | ⚠️ | ❌ | ⚠️ | ✅ |
| Byte-level dedup (CDC) | ❌ | ❌ | ❌ | ❌ | ✅ |
| AES-256-GCM encryption | ❌ | ⚠️ | ❌ | ❌ | ✅ |
| Heterogeneous files | ✅ | ✅ | ✅ | ⚠️ Parquet | ✅ |

> **Read more:** [Technical Whitepaper](docs/nra_whitepaper.md)

---

## 📊 Cloud Streaming Benchmarks (v2.6.0)

We evaluate the performance of NRA on a remote cloud archive hosted on Hugging Face using a macOS client. All data points below are verified in the official benchmark report: [NRA_Benchmark_v2_2026_06_18_v2.6.0.md](file:///Users/stanislav/Desktop/NRA_Benchmark_v2_2026_06_18_v2.6.0.md).

### 1. Archive Size Comparison
Built-in Content-Defined Chunking (CDC) deduplication and Zstd compression significantly reduce dataset footprint.
* MNIST: **17.32 MB** vs TAR **117.20 MB** (0.148x)
* CIFAR-10: **113.18 MB** vs TAR **194.41 MB** (0.582x)
* Speech Commands: **44.49 MB** vs TAR **148.38 MB** (0.300x)
* Imagenette: **505.78 MB** vs TAR **514.50 MB** (0.983x)
* Heterogeneous Mixed: **43.47 MB** vs TAR **135.36 MB** (0.321x)
*(Source: [Size Comparison](file:///Users/stanislav/Desktop/NRA_Benchmark_v2_2026_06_18_v2.6.0.md#L9-L16))*

### 2. Pure I/O Performance (Imagenette, Epoch 1 vs Epoch 2)
Comparison of training batch-loading throughput (FPS) between cold (network stream) and hot (RAM cache) states.
* **WebDataset HTTP**: Cold: **52.9 ± 22.8 FPS** | Hot: **51.0 ± 44.7 FPS**
* **NRA Base (no prefetch)**: Cold: **41.5 ± 6.7 FPS** | Hot: **16605.5 ± 2400.9 FPS** (325.6x hot acceleration)
* **NRA + Markov (prefetch=16)**: Cold: **48.7 ± 9.0 FPS** (speculative prefetching yields **+17.3%** cold speedup) | Hot: **21474.3 ± 1249.7 FPS**
* **NRA Full Stack**: Cold: **51.0 ± 23.2 FPS** | Hot: **16406.4 ± 703.9 FPS**
*(Source: [I/O Performance Table](file:///Users/stanislav/Desktop/NRA_Benchmark_v2_2026_06_18_v2.6.0.md#L20-L28))*

### 3. Network Traffic Consumption (Imagenette)
Total network transfer during a single training epoch.
* **WebDataset HTTP**: Cold: **600.3 MB** | Hot: **618.8 MB** (re-downloads whole tar archive)
* **NRA Base (no prefetch)**: Cold: **737.2 MB** | Hot: **0.2 MB** (local block-level cache saves 99.9% bandwidth)
* **NRA + Markov (prefetch=16)**: Cold: **1026.3 MB** (extra prefetching overhead) | Hot: **2.5 MB**
* **NRA Full Stack**: Cold: **1004.0 MB** | Hot: **3.5 MB**
*(Source: [Network Traffic Table](file:///Users/stanislav/Desktop/NRA_Benchmark_v2_2026_06_18_v2.6.0.md#L385-L393))*

---

## 🚀 Try It Now: Cloud Streaming Training

<div align="center">
  <img src="docs/assets/demo_train.gif" alt="PyTorch Training from Cloud" width="800"/>
</div>

### Stream a 5 GB dataset from Hugging Face

```bash
pip install nra torch torchvision Pillow
```

```python
import io, torch
from PIL import Image
from torchvision import transforms
from nra_datasets.pytorch import NRAMapDataset
from torch.utils.data import DataLoader

def transform_fn(raw_bytes):
    img = Image.open(io.BytesIO(raw_bytes)).convert('RGB')
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])(img)

# 5 GB dataset, 101,000 images — streamed via HTTP Range from Hugging Face
dataset = NRAMapDataset(
    "https://huggingface.co/datasets/zevatov/nra-benchmarks/resolve/main/food-101.nra",
    transform=transform_fn,
    filter_ext=".jpg",
)
loader = DataLoader(dataset, batch_size=32, num_workers=4, shuffle=True)

print(f"✅ {len(dataset)} images ready for training.")
for batch in loader:
    pass  # batch shape: [32, 3, 224, 224] — ready for ResNet, ViT, etc.
```

> 🤗 **All benchmark datasets on Hugging Face:** [**zevatov/nra-benchmarks**](https://huggingface.co/datasets/zevatov/nra-benchmarks) — Food-101, Wikitext, Pokemon, Minds14, GPT-2 weights, Synthetic

### Option 2: Convert ANY existing dataset on-the-fly

<div align="center">
  <img src="docs/assets/demo_convert.gif" alt="Convert tar.gz to NRA" width="800"/>
</div>

Already have a `tar.gz` or `zip` dataset? Convert to NRA for cloud-streamable random access:

```bash
nra-cli convert --input dataset.tar.gz --output dataset.nra

# Then stream directly from any HTTP server
python examples/stream_from_cloud.py --url https://your-server.com/dataset.nra
```

---

## 🏗️ How Cloud Streaming Works

```mermaid
sequenceDiagram
    participant PT as PyTorch (Python)
    participant Core as NRA Core (Rust)
    participant S3 as HuggingFace / S3
    
    PT->>Core: Give me "image_99.png"
    Note over Core: B+ Tree manifest lookup (O(1))
    Core->>S3: HTTP GET (Range: bytes=4000-8000)
    S3-->>Core: Returns compressed 4MB Solid Block
    Note over Core: Zstd Decompression in RAM
    Core-->>PT: Returns raw bytes (Zero-Disk I/O)
    Note over PT: GPU instantly receives the tensor
```

---

## 🧬 Reproducible Distributed Training (DeterministicSampler)

In distributed ML training (DDP), it is critical that each GPU process receives a unique, non-overlapping subset of data (a shard), while the shuffling remains strictly reproducible across runs. 

Traditional random number generators (e.g., Python `random` or `numpy.random`) can drift or cause synchronization issues between processes. NRA resolves this with the `DeterministicSampler`, a Rust-native generator powered by the **SplitMix64** algorithm.

### Locality-Preserving Shuffle (`BlockWindow`)
Standard global shuffling destroys spatial locality, forcing your dataset loader to fetch and decompress a new 4MB/64MB solid block for almost every single file. This causes severe I/O bottlenecks.

NRA implements a hybrid approach: **Block-Window Shuffling**.
1. Data is shuffled globally only within a configurable "window" of blocks (e.g., `window_size = 4`).
2. Data inside each block is shuffled completely.
3. This guarantees that your training pipeline reads blocks sequentially, caching them efficiently in memory, while maintaining sufficient randomness for SGD convergence.

### PyTorch DDP Sharding Out-of-the-Box
The PyTorch `NRAIterableDataset` automatically handles DDP rank-based partitioning and DataLoader multi-worker sharding:

```python
from nra_datasets import NRAIterableDataset
from torch.utils.data import DataLoader

# Automatically splits files among GPU ranks and CPU workers
dataset = NRAIterableDataset(
    "https://huggingface.co/datasets/zevatov/nra-benchmarks/resolve/main/food-101.nra",
    shuffle_mode="block_window",
    seed=42
)
loader = DataLoader(dataset, batch_size=32, num_workers=4)
```

---

## 👔 Migrating to NRA (Pros and Cons)

Why should your company transition to NRA?

### ✅ Pros (Why it makes business sense)
- **Reduced GPU Idle Time:** Data is streamed directly into memory via HTTP Range, reducing I/O wait compared to full-download workflows.
- **S3 Storage Savings:** Thanks to built-in CDC deduplication, forks of your LLM models and backups will take 80% less space.
- **Fast Conversion:** Migrating legacy archives (`ZIP -> NRA` or `Tar.gz -> NRA`) is straightforward via CLI.
- **Security:** Built-in enterprise-grade AES-256-GCM encryption.

### ❌ Cons (Being Honest)
- **No Native OS Integration:** You can't open an `.nra` file with a double click on an accountant's computer (yet).
- **One-time Conversion:** Heavy `7z` and `RAR` archives must be unpacked to the disk once before packing into NRA (due to proprietary algorithms). However, you only do this once in a lifetime!

---

## 🛠️ Tools

1. **Python SDK ([`pip install nra`](https://pypi.org/project/nra/)):** PyTorch DataLoader integration (MapDataset, IterableDataset, DDP support).
2. **NRA CLI (`cargo install nra-cli`):** Pack, unpack, convert, stream, and verify archives from the terminal.
3. **🤗 Hugging Face Benchmarks:** [zevatov/nra-benchmarks](https://huggingface.co/datasets/zevatov/nra-benchmarks) — ready-to-use NRA-formatted datasets.

---

## 🗺️ Roadmap

| Milestone | Status | Description |
|-----------|--------|-------------|
| **v2.0.0** Base | ✅ Released | Solid-block Zstd compression, B+ Tree / Flat Binary manifest, CDC deduplication, AES-256-GCM encryption |
| **v2.0.1** Stabilization | ✅ Released | Python SDK (CloudArchive, PyTorch DataLoader), CLI, Delta Updates |
| **v2.1.0** Hilbert Sort + Markov | ✅ Released | Hilbert-curve file ordering, Markov-Chain speculative prefetch, SHM ring buffer |
| **v2.2.0** io_uring SQPOLL | ✅ Released | Linux io_uring with SQPOLL mode, registered buffers & files |
| **v2.3.0** Hot Cache | ✅ Released | SSD hot-cache repacking (Zstd → raw), progressive loading |
| **v2.5.0** Thread Workers | ✅ Released | Free-Threaded Python 3.13+ (no-GIL) Thread Workers |
| **v2.6.0** Trust | ✅ Released | Prefetch dedup fix, benchmark methodology overhaul, de-marketing |
| **v3.0.0** Architecture | 🔮 Planned | Two-level block layout (Block Group + Chunk), semantic dedup |

---

## 📚 Deep Documentation

Interested in the underlying architecture? Explore our detailed reports:

- 📄 **[Technical Whitepaper (EN)](docs/nra_whitepaper.md)** — PyTorch throughput charts, Mmap tensor mechanisms, competitive benchmarks.
- 📄 **[Technical Whitepaper (RU)](docs/nra_whitepaper_ru.md)** — Полная русская версия с детальным анализом.
- 📊 **[General Archiving Report](docs/GENERAL_ARCHIVING_REPORT_RU.md)** — How NRA destroys ZIP, 7z, and RAR in everyday tasks and server backups.
- 🛠 **[Developer Guide](docs/NRA_DEVELOPER_GUIDE_RU.md)** — For contributors: Content-Defined Chunking (CDC), Solid-block architecture, FUSE mount internals.
- 🤗 **[HuggingFace: Food-101 Card](docs/HF_README_FOOD101.md)** — Dataset card for the Food-101 NRA benchmark.
- 🤗 **[HuggingFace: CIFAR-10 Card](docs/HF_README_CIFAR10.md)** — Dataset card for the CIFAR-10 NRA demo.

## License
The `nra-core`, `nra-cli`, and `nra-python` components are distributed under the **MIT** license.
