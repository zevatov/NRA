<div align="center">
  <h1>🧬 NRA (Neural Ready Archive)</h1>
  <p><b>The 21st Century Data Format for the AI Era. Forget about <code>tar.gz</code> and <code>zip</code>.</b></p>

  [![PyPI version](https://img.shields.io/pypi/v/nra.svg)](https://pypi.org/project/nra/)
  [![Rust](https://img.shields.io/badge/rust-stable%20%2F%20edition%202024-blue.svg)](https://www.rust-lang.org)
  [![License](https://img.shields.io/badge/license-MIT-green.svg)](https://opensource.org/licenses/MIT)
  [![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/zevatov/nra-cifar10)
  [![GitHub](https://img.shields.io/badge/GitHub-zevatov%2FNRA-black?logo=github)](https://github.com/zevatov/NRA)
</div>

> **Archived Research Prototype — End of Active Support (2026-12-04):** Active product development and support of the `.nra` archive format have officially ended. Source version **`2.7.0`** in this repository is an unreleased final research snapshot; the published PyPI package (`pip install nra`, **`1.0.2`**, April 2026) is an unmaintained legacy prototype without `2.7.0` security fixes. Everything below from the v1/v4.5 era is preserved strictly as historical archive material — read the root [**Systems Postmortem & Architecture Overview (`../README.md`)**](../README.md) and [**Canonical Closeout Roadmap (`../docs/NRA_ROADMAP_2026-12-04.md`)**](../docs/NRA_ROADMAP_2026-12-04.md) for verified benchmarks and recommended 2026+ alternatives (**Lance v2**, **HF Xet**, **Lightning LitData**, **WebDataset/wids**).

<br/>

Traditional archiving formats (`ZIP`, `Tar.gz`) were designed in the 90s for floppy disks. Today, they are the main **bottleneck** of IT infrastructure. They force you to download entire 500GB datasets, cannot stream individual files from the cloud, and cause extremely expensive GPUs to sit idle waiting for data.

**NRA (Neural Ready Archive)** is a next-generation binary format. It combines enterprise-grade deduplication, ultra-fast Zstd compression, and B+ Tree indexing so you can train neural networks directly from the public cloud.

---

## ⚡ Packing Benchmarks (historical, v4.5 era)

> Historical v1/v4.5-era numbers below — kept for reference, not the current 2.7.0 contract.

We ran a stress test on 60,000 small files (CIFAR-10):

| Format | Packing Time | "Cold Start" Speed (Streaming) |
| :--- | :---: | :---: |
| 🛑 **Tar.gz** | 38.0 seconds | ~30 minutes (Requires full download) |
| 🛑 **ZIP** | 13.4 seconds | Impossible (Requires full download) |
| 🏆 **NRA** | **3.3 seconds** (11.5x faster) | **150 milliseconds** (Zero-Download) |

<div align="center">
  <img src="https://raw.githubusercontent.com/zevatov/NRA/main/docs/assets/archiver_benchmark.gif" alt="Archiver Benchmark" width="800"/>
</div>

---

## 🏆 Competitive Radar (historical, v4.5 era)

> Historical v4.5-era marketing chart — not the current release contract.

Historical v4.5-era claim: NRA was presented as the **only** format scoring maximum across **all** technical parameters:

<div align="center">
  <img src="https://raw.githubusercontent.com/zevatov/NRA/main/docs/assets/radar.gif" alt="NRA Competitive Radar" width="700"/>
</div>

---

## 🚀 Try It Now: Train Online Without Downloading

### Use our ready-made dataset on Hugging Face

```bash
pip install nra
pip install 'nra[torch]'   # optional PyTorch extras
```

Required dependencies are empty: the wheel is the PyO3 cdylib. Optional extras:

| Extra | Packages |
| --- | --- |
| `torch` | `torch` |
| `hf` | `datasets` |
| `numpy` | `numpy` |
| `jax` / `tf` | `jax` / `tensorflow` |
| `all` | union of the above |

Clean-wheel check (no torch installed):

```bash
python -c "import nra"
python -c "import nra_datasets"
python3 -m pytest -q nra-python/tests
```

`import nra_datasets` does not import torch. Tests that need extras use `pytest.importorskip`.

```python
import nra
import torch
from torch.utils.data import Dataset, DataLoader

class NraStreamDataset(Dataset):
    def __init__(self, url):
        self.url = url
        # The manifest downloads in 150ms. The archive itself stays in the cloud!
        self.file_ids = nra.CloudArchive(url).file_ids()
        self._archive = None
        
    def __len__(self):
        return len(self.file_ids)
        
    def __getitem__(self, idx):
        if self._archive is None:
            self._archive = nra.CloudArchive(self.url)
        raw_bytes = self._archive.read_file(self.file_ids[idx])
        return torch.tensor([len(raw_bytes)], dtype=torch.float32)

# 🤗 Our ready-made dataset on Hugging Face (NRA format)
dataset = NraStreamDataset(
    "https://huggingface.co/datasets/zevatov/nra-cifar10/resolve/main/cifar10.nra"
)
loader = DataLoader(dataset, batch_size=256, num_workers=4)

for batch in loader:
    # Training starts at second 0. Zero bytes on your SSD!
    pass
```

> 🤗 **[Open the dataset on Hugging Face →](https://huggingface.co/datasets/zevatov/nra-cifar10)**

---

## 🏗️ How Cloud Architecture Works (Zero-Disk I/O)

```
PyTorch DataLoader
       │
       ▼
NRA Core (Rust)  ──── B+ Tree manifest lookup O(1)
       │
       ▼
HTTP GET Range: bytes=X-Y  →  HuggingFace / S3
       │
       ▼
Zstd decompress in RAM  →  raw bytes  →  GPU tensor
```

> **Zero Disk I/O.** Your SSD is never touched. Data flows: Cloud → RAM → GPU.

---

## 🛠️ The NRA Ecosystem

1. **Python SDK (`pip install nra`):** Integration into PyTorch and TensorFlow.
2. **NRA CLI (`cargo install nra-cli`):** Console utility for servers.
3. **NRA GUI:** Desktop application for visual archive management. *(In development: [zevatov/nra-manager-pro](https://github.com/zevatov/nra-manager-pro))*
4. **FUSE Mount:** Mount `.nra` archives as virtual drives (`nra-cli mount`).
5. **🤗 HuggingFace:** [zevatov/nra-cifar10](https://huggingface.co/datasets/zevatov/nra-cifar10) — ready-to-use NRA dataset.

---

## 🗺️ Roadmap (historical, v4.5 era)

> Historical v1.x/v4.5-era roadmap — superseded by the [repository roadmap](../docs/NRA_ROADMAP_2026-09-21.md). Not the current contract.

| Milestone | Status |
|-----------|--------|
| **1.0** Core Engine (NRA Format Spec v4.5) | ✅ Released |
| **1.0** Python SDK + PyTorch DataLoader | ✅ Released |
| **1.0** CLI (pack, extract, convert, stream, mount) | ✅ Released |
| **1.1** NRA Manager Pro (GUI) | 🔧 In Progress |
| **1.2** Delta Updates (append without rebuild) | 📋 Planned |
| **1.3** NRA CDN (edge-caching proxy) | 📋 Planned |
| **1.4** NRA Registry (private dataset hub) | 📋 Planned |
| **1.5** Streaming Converter (remote tar.gz → NRA live) | 📋 Planned |
| **2.0** Multi-platform PyPI Wheels | 📋 Planned |

---

## 📚 Deep Documentation

For full architectural documentation, whitepapers, and archiving benchmarks, visit our **[Official GitHub Repository](https://github.com/zevatov/NRA)**.

## License
The `nra-core`, `nra-cli`, and `nra-python` components are distributed under the **MIT** license.
