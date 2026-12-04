---
license: mit
task_categories:
  - image-classification
language:
  - en
tags:
  - nra
  - neural-ready-archive
  - cifar10
  - research-prototype
  - archived
  - postmortem
  - rust
  - pytorch
size_categories:
  - 10K<n<100K
---

# 🧬 CIFAR-10 in NRA Format (Archived R&D Artifact — EOL Dec 2026)

> [!IMPORTANT]
> **End of Active Support (December 2026):** Active development and maintenance of the `.nra` format have **officially ended**. This dataset (`cifar10.nra`) is preserved strictly as an **archived R&D prototype artifact** for historical reproducibility and the engineering postmortem at **[github.com/zevatov/NRA](https://github.com/zevatov/NRA)**.
>
> - **Do not adopt `.nra` for new ML pipelines.** Use **[Lance v2 (Blob v2)](https://github.com/lancedb/lance)**, **[Hugging Face Xet](https://huggingface.co/docs/hub/xet)**, **[Lightning LitData](https://github.com/Lightning-AI/litdata)**, or **[WebDataset + `wids`](https://github.com/webdataset/webdataset)**.
> - **Legacy PyPI Warning:** `pip install nra` (`1.0.2`, April 2026) is unmaintained and lacks September–October 2026 security fixes.

## 📊 Empirical Context (From the Postmortem)

Packing CIFAR-10 (`60,000` 32×32 images) into Zstd solid blocks reduced archive footprint compared to uncompressed TAR (`113.18 MB` vs `194.41 MB` in the June 2026 benchmark corpus). However, HTTP Range streaming under global shuffle produced **`623.5 MB`** cold-epoch network transfer vs **`106.3 MB`** for sequential WebDataset (`~5.9×` egress amplification) due to solid-block read amplification and file-level worker sharding.

Full methodology, numbers, and root causes are documented in [github.com/zevatov/NRA](https://github.com/zevatov/NRA).

## 📦 Hosted File & Details

| Field | Value |
|---|---|
| **File** | `cifar10.nra` |
| **Source** | CIFAR-10 (Krizhevsky, 2009) — 60,000 images, 10 classes |
| **Format** | `.nra` (early prototype archive; format support ended Dec 2026) |
| **Paired `.nra` / `.tar` v2.6.0 Corpus** | [`zevatov/nra-benchmark-v2`](https://huggingface.co/datasets/zevatov/nra-benchmark-v2) |

## 📄 References & License

- **GitHub Postmortem & Source (`2.7.0`):** [github.com/zevatov/NRA](https://github.com/zevatov/NRA)
- **License:** MIT
