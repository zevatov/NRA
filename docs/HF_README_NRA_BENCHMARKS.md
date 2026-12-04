---
license: mit
task_categories:
  - image-classification
  - text-generation
  - automatic-speech-recognition
language:
  - en
tags:
  - nra
  - neural-ready-archive
  - research-prototype
  - archived
  - postmortem
  - rust
  - pytorch
size_categories:
  - 10K<n<100K
---

# 🧬 NRA Benchmark Datasets (Archived R&D Artifact — EOL Dec 2026)

> [!IMPORTANT]
> **End of Active Support (December 2026):** Active development and maintenance of the `.nra` format have **officially ended**. This Hugging Face repository is preserved strictly as an **archived R&D artifact** accompanying the engineering postmortem and future academic research at **ITMO University**.
>
> - **Full Postmortem & Source (`2.7.0` snapshot):** [github.com/zevatov/NRA](https://github.com/zevatov/NRA)
> - **Recommended Production Alternatives (2026+):** [Lance v2 (Blob v2)](https://github.com/lancedb/lance), [Hugging Face Xet](https://huggingface.co/docs/hub/xet) + Parquet CDC, [Lightning LitData](https://github.com/Lightning-AI/litdata), [WebDataset + `wids`](https://github.com/webdataset/webdataset)
> - **Legacy PyPI Warning:** `pip install nra` (`1.0.2`, April 2026) is an unmaintained early prototype without the September–October 2026 security fixes. Do not use it in production.

## 📦 Hosted Files (Preserved for Reproducibility)

Files physically hosted in `zevatov/nra-benchmarks`:

| File | Domain | Notes |
|---|---|---|
| `wikitext.nra` | Text | Early `.nra` archive sample (WikiText) |
| `pokemon.nra` | Multimodal | Early image + caption `.nra` archive sample |
| `minds14.nra` | Audio | Early WAV `.nra` archive sample (MInDS-14) |
| `gpt2-weights.nra` | Model weights | Early `.nra` archive sample (GPT-2 weights) |
| `synthetic.nra` | Synthetic | Synthetic mixed benchmark fixture |

*(For the June 2026 `.nra` vs `.tar` paired evaluation files used in the systems postmortem — CIFAR-10, Imagenette, Speech Commands, MNIST, WikiText-103, and Mixed — see [`zevatov/nra-benchmark-v2`](https://huggingface.co/datasets/zevatov/nra-benchmark-v2).)*

## 🔍 Inspecting From Source

To inspect or benchmark these archived `.nra` artifacts safely, build the `2.7.0` research snapshot from source rather than installing legacy PyPI `1.0.2`:

```bash
git clone https://github.com/zevatov/NRA.git
cd NRA
cargo test --workspace --exclude nra-python --all-targets
cargo run --release -p nra-cli -- --help
```

## 📄 References & License

- **Postmortem & Empirical Findings:** [README.md](https://github.com/zevatov/NRA/blob/main/README.md)
- **Canonical Closeout Roadmap:** [NRA_ROADMAP_2026-12-04.md](https://github.com/zevatov/NRA/blob/main/docs/NRA_ROADMAP_2026-12-04.md)
- **License:** MIT
