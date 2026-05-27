<div align="center">
  <h1>🧬 NRA — Neural Ready Archive</h1>
  <h3>The ML-native data format: stream, deduplicate, and encrypt datasets without downloading them.</h3>

  **🌐 Language / Язык: [English](README_v2_draft.md) | [Русский](README_RU.md)**

  [![PyPI version](https://img.shields.io/pypi/v/nra.svg)](https://pypi.org/project/nra/)
  [![PyPI - Version](https://img.shields.io/badge/latest-1.0.3-brightgreen)](https://pypi.org/project/nra/1.0.3/)
  [![Rust](https://img.shields.io/badge/rust-1.80+-blue.svg)](https://www.rust-lang.org)
  [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
  [![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-Datasets-yellow)](https://huggingface.co/datasets/zevatov/nra-benchmarks)
</div>

<div align="center">
  <img src="docs/assets/demo.gif" alt="NRA Cloud Streaming Demo" width="800"/>
</div>

```python
import nra

# Connect to a 5 GB dataset on Hugging Face — downloads only the manifest (a few KB).
archive = nra.CloudArchive("https://huggingface.co/datasets/zevatov/nra-benchmarks/resolve/main/food-101.nra")
image = archive.read_file("images/pizza/1001116.jpg")  # ⚡ Streams only the needed block
```

<div align="center">
  <b>NRA is a streaming-first, content-addressed storage layer for machine learning and agent systems. Think of it as Parquet + WebDataset + S3 streaming + deduplication + encryption in a single format optimized for ML pipelines.</b>
</div>

<br/>

## What NRA Does Differently

NRA is not a general-purpose archiver. It is a **Rust-native binary format** purpose-built for machine learning data pipelines. It combines features that traditionally require separate tools:

| Capability | tar.gz | ZIP | HF Datasets | **NRA** |
|---|:---:|:---:|:---:|:---:|
| Stream individual files from cloud | ❌ | ❌ | ⚠️ Parquet rows only | ✅ Any file via HTTP Range |
| Indexed random file access | ❌ O(n) scan | ⚠️ Central directory | ⚠️ Row-based | ✅ Manifest lookup |
| Cross-file deduplication (CDC) | ❌ | ❌ | ❌ | ✅ 4-8x on augmented data |
| Per-block encryption (AES-256-GCM) | ❌ | ⚠️ Legacy ZipCrypto | ❌ | ✅ |
| Deterministic distributed sampling | ❌ | ❌ | ❌ | ✅ Built-in |
| FUSE filesystem mount | ❌ | ❌ | ❌ | ✅ |

---

## ⚡ Benchmarks: Packing Speed (Local, macOS)

Stress test on 60,000 small files (CIFAR-10) on Apple Silicon:

| Format | Packing Time | Cold Start (Cloud Streaming) |
| :--- | :---: | :---: |
| **Tar.gz** | 38.0 s | N/A — requires full download |
| **ZIP** | 13.4 s | N/A — requires full download |
| **NRA** | **3.3 s** (11.5× faster) | Manifest-only download, then stream on demand |

> **Note on cold start times:** The actual latency of the first file read depends on network conditions (RTT to server, bandwidth), manifest size, and block size. On a fast CDN with a small manifest, cold start is typically under 200 ms. On cross-region S3, expect higher values. We are working on a comprehensive latency benchmark suite with p50/p95/p99 measurements — see [Roadmap](#-roadmap).

<div align="center">
  <img src="docs/assets/archiver_benchmark_en.png" alt="Archiver Benchmark" width="800"/>
</div>

---

## 🔬 GPU Training Benchmarks

> 🔧 **In Progress.** We are preparing end-to-end training benchmarks on rented GPU infrastructure (NVIDIA A100/H100) to measure real-world PyTorch throughput: images/sec, GPU utilization, and time-to-first-batch under controlled conditions. Results will be published here with full methodology.
>
> **Planned comparisons:**
> - NRA CloudArchive vs HuggingFace Datasets (Arrow) vs WebDataset (tar shards)
> - Local NRA vs ImageFolder (SSD baseline)
> - Metrics: throughput (img/s), GPU idle %, TTFB, p50/p95 latency per file

---

## 🏆 Feature Comparison

<div align="center">
  <img src="docs/assets/radar_en.png" alt="Competitive Radar" width="700"/>
</div>

NRA's strength is in a **unique combination** of capabilities in a single file format. No other format offers CDC deduplication + cloud streaming + encryption + FUSE mount + deterministic sampling together.

| Feature | Where tar/zip/arrow excel | Where NRA excels |
|---------|--------------------------|-----------------|
| **Sequential throughput** | tar.gz shards (WebDataset) are excellent for sequential epoch iteration | NRA optimizes for **random access** + **batch streaming** via 4 MB Solid Blocks |
| **Tabular data** | Parquet/Arrow are purpose-built for columnar tables | NRA is purpose-built for **unstructured files** (images, audio, video, text, model weights) |
| **Ecosystem maturity** | HuggingFace Datasets has massive community and tooling | NRA is newer, with a growing ecosystem |

> **Read more:** [Full Technical Whitepaper](docs/nra_whitepaper.md) with detailed architecture and benchmark charts.

---

## 🚀 Quick Start: Zero-Download Training

<div align="center">
  <img src="docs/assets/demo_train.gif" alt="PyTorch Training from Cloud" width="800"/>
</div>

### Stream a 5 GB dataset from Hugging Face

```bash
pip install nra torch torchvision Pillow
```

```python
import nra
import io, torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

class Food101Stream(Dataset):
    def __init__(self, url):
        self.archive = nra.CloudArchive(url)
        self.file_ids = [f for f in self.archive.file_ids() if f.endswith('.jpg')]
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
    
    def __len__(self):
        return len(self.file_ids)
    
    def __getitem__(self, idx):
        raw = self.archive.read_file(self.file_ids[idx])
        img = Image.open(io.BytesIO(raw)).convert('RGB')
        return self.transform(img)

# 5 GB dataset, 101,000 images — streamed from Hugging Face
dataset = Food101Stream(
    "https://huggingface.co/datasets/zevatov/nra-benchmarks/resolve/main/food-101.nra"
)
loader = DataLoader(dataset, batch_size=32, num_workers=4, shuffle=True)

print(f"✅ {len(dataset)} images ready. No bytes stored on your SSD.")
for batch in loader:
    pass  # batch shape: [32, 3, 224, 224] — ready for ResNet, ViT, etc.
```

> 🤗 **Benchmark datasets on Hugging Face:** [**zevatov/nra-benchmarks**](https://huggingface.co/datasets/zevatov/nra-benchmarks) — Food-101, Wikitext, Pokemon, Minds14, GPT-2 weights, Synthetic

### Convert existing datasets on-the-fly

<div align="center">
  <img src="docs/assets/demo_convert.gif" alt="Convert tar.gz to NRA" width="800"/>
</div>

```bash
# Convert any tar.gz to NRA (in-memory, no intermediate files on disk)
nra-cli convert --input dataset.tar.gz --output dataset.nra

# Then stream directly from the cloud
python examples/stream_from_cloud.py --url https://your-server.com/dataset.nra
```

<div align="center">
  <img src="docs/assets/end_to_end_migration_en.png" alt="Cold Start: Unpacking to Disk vs NRA Zero-Disk" width="800"/>
</div>

---

## 🏗️ How Cloud Streaming Works

```mermaid
sequenceDiagram
    participant PT as PyTorch (Python)
    participant Core as NRA Core (Rust)
    participant S3 as HuggingFace / S3
    
    PT->>Core: read_file("image_99.png")
    Note over Core: Manifest lookup → find block offset
    Core->>S3: HTTP GET (Range: bytes=4000-8000)
    S3-->>Core: Returns compressed 4MB Solid Block
    Note over Core: Zstd decompression in RAM
    Note over Core: LRU block cache (64 blocks ≈ 256 MB)
    Core-->>PT: Returns raw bytes (zero disk I/O)
    Note over PT: Decode → Tensor → GPU
```

**Key implementation details:**
- Manifest is always at the start of the file → single HTTP Range request for metadata
- Files are grouped into 4 MB Solid Blocks (Zstd-compressed) → fewer network roundtrips
- LRU block cache prevents re-downloading blocks when accessing nearby files
- Each PyTorch worker opens its own file descriptor (lazy init) → safe with `num_workers > 0`

---

## 🧪 Unique Features

### Deterministic Distributed Sampling

Built-in `DeterministicSampler` guarantees **mathematically identical** sample ordering across any number of GPUs, nodes, and workers. Critical for:

- **Reproducibility:** Same `(seed, epoch)` → same permutation, always
- **Mid-epoch resumption:** Checkpoint stores `(epoch, batch_index, seed)` → resume from exact position
- **Elastic scaling:** Add/remove GPUs without losing determinism

```python
# Coming soon as part of nra.datasets API
from nra.sampler import DeterministicSampler

sampler = DeterministicSampler(seed=42, dataset_size=100000)
indices = sampler.shard(epoch=5, rank=0, world_size=4)  # This GPU's portion
```

> 🔧 **In Progress:** Python API wrappers for `DeterministicSampler` and `DataLoaderCheckpoint` are being finalized.

### Content-Defined Deduplication (CDC)

NRA uses FastCDC + BLAKE3 hashing to deduplicate data at the chunk level:

```
Original dataset:     100 GB (with augmented copies)
After NRA CDC dedup:   15 GB (6.7× savings)
```

This is especially powerful for:
- Augmented CV datasets (rotations, crops share most bytes with originals)
- Model weight forks (fine-tuned models share 95%+ parameters with base)
- Versioned datasets (v2 differs from v1 by a few files)

### AES-256-GCM Per-Block Encryption

```bash
export NRA_ENCRYPTION_KEY="your-64-hex-char-key"
nra-cli pack-beta --input ./sensitive-data --output encrypted.nra --encrypt
```

Each 4 MB block is encrypted independently with a unique nonce. Decryption happens transparently on read.

---

## 👔 Should You Use NRA? (Honest Assessment)

### ✅ NRA excels at
- **Cloud-streamed ML training** — your GPU starts processing immediately, no full download
- **Deduplicating large datasets** — augmented images, model weight forks, versioned corpora
- **Encrypting data at rest** — enterprise AES-256-GCM without external tools
- **Random access to specific files** — indexed manifest, no sequential scan
- **Mounting archives as filesystems** — FUSE integration for macOS/Linux

### ⚠️ NRA is not the best choice for
- **Tabular data** — use Parquet/Arrow instead
- **Sequential-only streaming** — WebDataset tar shards may be simpler for pure sequential iteration
- **Ecosystems requiring broad tool support** — tar.gz/zip are universally supported; NRA is newer
- **Compression of already-compressed media** — JPEG/MP4 don't compress further; NRA's advantage is in dedup and indexing, not raw compression ratio

### ❌ Current limitations
- **No native OS integration** — you can't double-click `.nra` to browse (use `nra-cli mount` or NRA Manager Pro instead)
- **Young ecosystem** — smaller community compared to established formats
- **GPU training benchmarks in progress** — real-world throughput numbers on A100/H100 are coming

---

## 🛠️ The NRA Ecosystem

1. **Python SDK ([`pip install nra`](https://pypi.org/project/nra/)):** `BetaArchive` (local), `CloudArchive` (streaming), PyTorch DataLoader integration
2. **NRA CLI (`cargo install nra-cli`):** `pack`, `unpack`, `convert`, `mount` (FUSE), `verify`, `append`, `push`
3. **NRA Manager Pro:** Desktop GUI (Windows/Mac/Linux) for visual archive management *(in development)*
4. **FUSE Mount:** `nra-cli mount archive.nra /mnt/data` — browse archives in Finder/Explorer
5. **NRA MCP Server:** 🔧 *Planned* — Model Context Protocol server so any LLM agent can search and read NRA archives
6. **🤗 HuggingFace:** [zevatov/nra-benchmarks](https://huggingface.co/datasets/zevatov/nra-benchmarks) — ready-to-use NRA datasets

---

## 🗺️ Roadmap

| Milestone | Status | Description |
|-----------|--------|-------------|
| **v1.0** Core Engine | ✅ Released | Solid-block Zstd/LZ4, B+ Tree manifest, CDC dedup, AES-256-GCM, FUSE mount, Delta updates |
| **v1.0** Python SDK | ✅ Released | `CloudArchive` streaming, `BetaArchive` local, `pip install nra` |
| **v1.0** CLI | ✅ Released | `pack`, `unpack`, `convert`, `mount`, `verify`, `append`, `push` |
| **v1.0** Registry Server | ✅ Released | Self-hosted `nra-registry-server` + `nra-cli push` |
| **v1.5** Benchmark Suite | 🔧 In Progress | Comprehensive p50/p95/p99 benchmarks, GPU training tests on rented A100/H100, comparison with WebDataset/Arrow/HF Datasets |
| **v1.5** PyTorch Dataset API | 🔧 In Progress | `NRADataset`, `NRAImageFolder`, `NRAIterableDataset` — production-ready classes with `num_workers` support |
| **v1.5** Async Prefetch | 🔧 In Progress | Background block pre-downloading during GPU compute — eliminates GPU idle time |
| **v1.6** Semantic Search | 📋 Planned | Embedded vector index in manifest — RAG search across archives without external DB |
| **v1.6** NRA MCP Server | 📋 Planned | Any MCP-compatible LLM agent reads NRA archives via standard tool protocol |
| **v2.0** `nra://` Protocol | 📋 Planned | URI scheme for semantic entity addressing across cloud archives |

---

## 📚 Documentation

- 📄 **[Technical Whitepaper (EN)](docs/nra_whitepaper.md)** — Architecture, Mmap tensors, competitive benchmarks
- 📄 **[Technical Whitepaper (RU)](docs/nra_whitepaper_ru.md)** — Полная русская версия
- 📊 **[General Archiving Report](docs/GENERAL_ARCHIVING_REPORT_RU.md)** — NRA vs ZIP, 7z, RAR for everyday tasks
- 🛠 **[Developer Guide](docs/NRA_DEVELOPER_GUIDE_RU.md)** — CDC internals, Solid-block architecture, FUSE mount
- 🔮 **[Future Vision & Roadmap](../docs/nra_future_vision.md)** — Detailed v2 plans, Agent Browser analysis, benchmark strategy
- 🤗 **[HF: Food-101](docs/HF_README_FOOD101.md)** | **[HF: CIFAR-10](docs/HF_README_CIFAR10.md)** — Dataset cards

## License

The `nra-core`, `nra-cli`, and `nra-python` components are distributed under the **MIT** license.
