<div align="center">
  <h1>🧬 NRA — Neural Ready Archive</h1>
  <h3>The streamable, deduplicated, and encrypted data format for the AI era.</h3>

  **🌐 Language / Язык: [English](README.md) | [Русский](README_RU.md)**

  [![PyPI version](https://img.shields.io/pypi/v/nra.svg)](https://pypi.org/project/nra/)
  [![PyPI - Version](https://img.shields.io/badge/latest-2.5.2-brightgreen)](https://pypi.org/project/nra/2.5.2/)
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
  <b>Forget ZIP and Tar. Stream, deduplicate, and train directly from the cloud.</b>
</div>

<br/>

| | **tar.gz** | **ZIP** | **HF Datasets** | **NRA** |
|---|:---:|:---:|:---:|:---:|
| Stream from cloud | ❌ | ❌ | ⚠️ Parquet only | ✅ Any file |
| Random file access | ❌ O(n) | ⚠️ Slow | ⚠️ Row-based | ✅ O(1) |
| Deduplication | ❌ | ❌ | ❌ | ✅ 4-8x savings |
| Encryption (AES-256) | ❌ | ⚠️ Weak | ❌ | ✅ Per-block |
| Time to first batch (5 GB) | ~7 min | ~7 min | ~2 min | **10-40 sec (Manifest build)** |

NRA is a **Rust-native binary format** that replaces `tar.gz` and `zip` for the AI era. It combines Content-Defined Chunking (CDC) deduplication, Zstd solid-block compression, B+ Tree indexing, and HTTP Range streaming — so your GPU never waits for data.

---

## ⚡ Why Legacy Formats Are Dead (Our Benchmarks)

We ran a stress test on 60,000 small files (CIFAR-10) on Mac OS:

| Format | Packing Time | "Cold Start" Speed (Streaming) |
| :--- | :---: | :---: |
| 🛑 **Tar.gz** | 38.0 seconds | ~30 minutes (Requires full download) |
| 🛑 **ZIP** | 13.4 seconds | Impossible (Requires full download) |
| 🏆 **NRA** | **3.3 seconds** (11.5x faster) | **10-40 seconds** (Manifest fetch & index build) |

NRA extracts 100% of your CPU's multi-core power (thanks to Rust Rayon) and glues files into 4MB Solid blocks, guaranteeing instant O(1) random access.

<div align="center">
  <img src="docs/assets/archiver_benchmark_en.png" alt="Archiver Benchmark" width="800"/>
</div>

---

## 🏆 Competitive Radar: NRA vs Everyone

NRA v2.5.0 is the **only** format that scores maximum across **all** technical parameters — Cloud Streaming, Random Access, PyTorch Integration, Encryption, Deduplication, and Fault Tolerance.

<div align="center">
  <img src="docs/assets/radar_en.png" alt="Competitive Radar" width="700"/>
</div>

> **Read more:** [Full Technical Whitepaper](docs/nra_whitepaper.md) with 8 benchmark charts.

---

## 🚀 Try It Now: Zero-Download Training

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

# 5 GB dataset, 101,000 images — streamed from Hugging Face, not downloaded
dataset = NRAMapDataset(
    "https://huggingface.co/datasets/zevatov/nra-benchmarks/resolve/main/food-101.nra",
    transform=transform_fn,
    filter_ext=".jpg",
)
loader = DataLoader(dataset, batch_size=32, num_workers=4, shuffle=True)

print(f"✅ {len(dataset)} images. Training starts NOW — 0 bytes on your SSD!")
for batch in loader:
    pass  # batch shape: [32, 3, 224, 224] — ready for ResNet, ViT, etc.
```

> 🤗 **All benchmark datasets on Hugging Face:** [**zevatov/nra-benchmarks**](https://huggingface.co/datasets/zevatov/nra-benchmarks) — Food-101, Wikitext, Pokemon, Minds14, GPT-2 weights, Synthetic

### Option 2: Convert ANY existing dataset on-the-fly

<div align="center">
  <img src="docs/assets/demo_convert.gif" alt="Convert tar.gz to NRA" width="800"/>
</div>

Already have a `tar.gz` or `zip` dataset on Hugging Face (or S3)? NRA can **convert it live** and stream the result — still faster than downloading the original:

```bash
# Convert any tar.gz to NRA in 1-3 seconds (Zero-Disk I/O, pure RAM)
nra-cli convert --input dataset.tar.gz --output dataset.nra

# Then stream directly from the cloud
python examples/stream_from_cloud.py --url https://your-server.com/dataset.nra
```

<div align="center">
  <img src="docs/assets/end_to_end_migration_en.png" alt="Cold Start: Unpacking to Disk vs NRA Zero-Disk" width="800"/>
</div>

> Converting `Tar.gz → NRA` takes **0.71 seconds** vs **8.35 seconds** to unpack to SSD. That's **11x faster**, and you never touch the filesystem.

---

## 🏗️ How Cloud Architecture Works (Zero-Disk I/O)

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
- **Zero GPU Idle Time:** Your $30,000 GPUs no longer wait for the hard drive. Data is fed directly into memory at CPU speeds.
- **S3 Storage Savings:** Thanks to built-in CDC deduplication, forks of your LLM models and backups will take 80% less space.
- **Instant Conversion:** Migrating legacy archives (`ZIP -> NRA` or `Tar.gz -> NRA`) happens "on the fly" in the CPU cache in just 1-3 seconds.
- **Security:** Built-in enterprise-grade AES-256-GCM encryption.

### ❌ Cons (Being Honest)
- **No Native OS Integration:** You can't open an `.nra` file with a double click on an accountant's computer (yet).
- **One-time Conversion:** Heavy `7z` and `RAR` archives must be unpacked to the disk once before packing into NRA (due to proprietary algorithms). However, you only do this once in a lifetime!

---

## 🛠️ The NRA Ecosystem

We built a complete suite of tools for seamless integration:

1. **Python SDK ([`pip install nra`](https://pypi.org/project/nra/)):** Integration into PyTorch and TensorFlow.
2. **NRA CLI (`cargo install nra-cli`):** Console utility for servers. Allows unpacking, packing, streaming, and **verifying** archives directly from the terminal.
3. **NRA GUI:** An elegant desktop application (Windows/Mac/Linux) for visual archive management. *(Currently in development: [zevatov/nra-manager-pro](https://github.com/zevatov/nra-manager-pro))*
4. **FUSE Mount:** Mount `.nra` archives like standard virtual USB drives directly into your filesystem (`nra-cli mount`).
5. **🤗 Hugging Face Benchmarks:** [zevatov/nra-benchmarks](https://huggingface.co/datasets/zevatov/nra-benchmarks) — ready-to-use NRA-formatted datasets (Food-101, Wikitext, Pokemon, Minds14, GPT-2) for instant cloud training.

---

## 🗺️ Roadmap

| Milestone | Status | Description |
|-----------|--------|-------------|
| **v2.0.0** Base | ✅ Released | NRA Format Spec: Solid-block Zstd/LZ4 compression, B+ Tree / Flat Binary manifest, CDC deduplication, AES-256-GCM encryption, Lock-Free MVCC Reader, Zero-Copy Photon Pipeline |
| **v2.0.1** Stabilization | ✅ Released | Python SDK (`CloudArchive` streaming, PyTorch DataLoader integration), CLI (`pack`, `unpack`, `convert`, `mount`, `push`), Delta Updates, NRA Registry |
| **v2.1.0** Lensing + Markov | ✅ Released | Gravitational Lensing Layout (Hilbert-curve file ordering), Markov-Chain Speculative Prefetch, Async SHM Ring Buffer, Cooperative Decompression Table |
| **v2.2.0** io_uring SQPOLL | ✅ Released | Kernel Bypass io_uring with SQPOLL mode (Linux), Registered Buffers & Files, zero-syscall I/O path |
| **v2.3.0** Metamorphic Codec | ✅ Released | Adaptive `.nra.hot` rewrite (Zstd → LZ4 → raw), Holographic Progressive Loading, Hardware-Aware Curriculum Sorting, Cache-Line Alignment (`NRA\x04`) |
| **v2.5.0** Thread Workers | ✅ Released | Free-Threaded Python 3.13+ (no-GIL) Thread Workers, `NRAThreadedDataLoader`, 118 450+ FPS throughput |
| **v3.0.0** nra:// + MCP + GUI + RAG | 🔮 Far Horizon | `nra://` protocol standard, MCP AI-agent integration, cross-platform GUI (NRA Manager Pro), Edge WASM streaming, AI-Prefetcher |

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
