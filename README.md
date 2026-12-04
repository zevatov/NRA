<div align="center">
  <h1>🧬 NRA — Neural Ready Archive</h1>
  <p><b>Archived R&amp;D Prototype &amp; Systems Engineering Postmortem:<br/>Solid-Block ML Archive Format in Rust &amp; PyO3 (FastCDC, Zstd, AES-256-GCM, HTTP Range)</b></p>

  **🌐 Language / Язык: [English](README.md) | [Русский](README_RU.md)**

  [![Status](https://img.shields.io/badge/status-archived%20%2F%20EOL%20(Dec%202026)-critical)](docs/NRA_ROADMAP_2026-12-04.md)
  [![Source Snapshot](https://img.shields.io/badge/source%20snapshot-2.7.0%20(unreleased)-informational)](CHANGELOG.md)
  [![Legacy PyPI](https://img.shields.io/badge/PyPI%20legacy-1.0.2%20(unmaintained)-orange)](https://pypi.org/project/nra/)
  [![Rust](https://img.shields.io/badge/rust-stable%20%2F%20edition%202024-blue.svg)](https://www.rust-lang.org)
  [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
</div>

---

> [!IMPORTANT]
> ### Official Notice — End of Active Format Support (December 2026)
>
> **Active product development and maintenance of the `.nra` archive format have officially ended (`EOL / Archived Research Prototype`).**
>
> **Why support ended:**
> 1. **Rapid evolution of the AI data ecosystem:** Capabilities that NRA explored as an experimental single-file archive are now natively solved at scale by mature, well-funded industry standards — including **Lance v2 (Blob v2)** on Hugging Face Hub (`hf://`), **Hugging Face Xet + Parquet CDC**, **Lightning LitData** (`FernetEncryption`), **WebDataset + `wids`**, **MosaicML Streaming (`.mds`)**, **ArrayRecord + Grain**, and **Vortex / Icechunk**.
> 2. **Empirical solid-archive trade-offs:** Real-world Hugging Face HTTP Range streaming tests and local NVIDIA RTX 5090 (Blackwell) benchmarks demonstrated fundamental architectural penalties of solid-block (`256 KiB`–`8 MiB`) archives under cloud random access and global shuffle — specifically **HTTP Range byte amplification (over-fetch)**, **block-cache thrashing**, **monolithic front-manifest cold-start latency**, and **higher per-batch decode/copy overhead** than streaming TAR or columnar formats.
>
> **Repository purpose going forward:** This repository is preserved as a **transparent R&D Case Study & Systems Postmortem** documenting both the hardened Rust/PyO3 implementation (`2.7.0` source snapshot) and the negative empirical results, and serves as the reproducible baseline (`bench/harvest`) for a deferred academic systems study at **ITMO University**.
>
> **⚠️ Legacy PyPI Warning (`pip install nra`):** The package on PyPI (**`1.0.2`**, published April 2026) is an **archived, unmaintained early prototype** that predates all September–October 2026 security fixes. Do **not** use `nra==1.0.2` in production or on untrusted inputs; see [Recommended Production Alternatives (2026+)](#-recommended-production-alternatives-2026) below.

---

## 📖 Executive Summary

**Neural Ready Archive (NRA)** began as a Rust + PyO3 systems experiment asking a concrete question:

> *Can a single-file binary archive combine Content-Defined Chunking (FastCDC), Zstd/LZ4 solid-block compression (`256 KiB`–`8 MiB`), per-block AES-256-GCM authenticated encryption, and in-memory manifest indexing to support direct HTTP Range cloud training in PyTorch without unpacking datasets to local disk?*

Across 2026, the project progressed from an early prototype (`v1.0.2`) through an extensive Rust workspace (`2.7.0` source snapshot), a **177-finding security and correctness audit** ([`docs/NRA_AUDIT_PLAN_2026-09-30.md`](docs/NRA_AUDIT_PLAN_2026-09-30.md)), real cloud streaming evaluations over Hugging Face Hub, and local NVMe throughput benchmarks on an **NVIDIA RTX 5090**.

The engineering conclusion was decisive:
- **Where NRA succeeded:** Multi-core Rayon packing, FastCDC + Zstd storage reduction on redundant/text/audio corpora (`0.15×–0.58×` vs uncompressed TAR), strict cryptographic block authentication (`AES-256-GCM` with AAD), bounded fail-closed binary parsing, and warm-RAM caching on small datasets that fit entirely in memory.
- **Where the solid-archive thesis broke down:** Under cloud global shuffle or multi-worker DDP when a dataset exceeds the in-RAM block cache, solid blocks (`256 KiB`–`8 MiB`) create severe **read amplification (`1.5×–12×` network egress)**, while a monolithic front manifest introduces **`30–357 s` cold-start latency** over HTTP. On fast local NVMe + RTX 5090 hardware, decompression and FFI buffer materialization made NRA slower than sequential `WebDataset`, `TFRecord`, and `Apache Arrow`.

Rather than chasing sunk costs into a `v3` product rewrite that would duplicate **Lance v2** and **HF Xet**, active format support was closed in December 2026.

---

## 🏗️ What Was Built (`2.7.0` Final Research Snapshot)

### Workspace Architecture

| Component | Path | Responsibility |
| :--- | :--- | :--- |
| **`nra-core`** | [`nra-core/`](nra-core) | Binary format v3 (`HEADER_SIZE = 32`), FastCDC chunking (`dedup.rs`), Zstd/LZ4 codecs (`codec.rs`), AES-256-GCM crypto (`crypto.rs`), in-memory manifest index (`manifest.rs`), sync/async HTTP Range readers (`beta_reader.rs`, `async_reader.rs`), SplitMix64 sampler (`sampler.rs`), parser safety bounds (`limits.rs`) |
| **`nra-cli`** | [`nra-cli/`](nra-cli) | Command-line packer, extractor, TAR/ZIP converter, inspector, and canonical chunk-level integrity verifier (`verify-beta`) |
| **`nra-python`** | [`nra-python/`](nra-python) | PyO3 native extension (`nra.BetaArchive`, `nra.CloudArchive`) + `nra_datasets` PyTorch `Map`/`Iterable`/DDP adapters (zero required runtime dependencies; optional extras `torch`, `hf`, `numpy`, `jax`, `tf`) |
| **`nra-registry` / `server`** | [`nra-registry/`](nra-registry), [`nra-registry-server/`](nra-registry-server) | Experimental HTTP Range client helpers and bounded archive upload service |
| **`nra-tensor`** | [`nra-tensor/`](nra-tensor) | Experimental SafeTensors / byte-slice inspection helpers |
| **`bench/harvest`** | [`bench/harvest/`](bench/harvest) | Schema-validated (`schema_version = 1`) reproducible local fixture generator and measurement harness (`local-fixture-v1`) |

### Versioning Axes

Product SemVer, the binary file header, and the manifest format are tracked independently ([`docs/NRA_ADR_PHASE1_2026-09-21.md`](docs/NRA_ADR_PHASE1_2026-09-21.md)):

| Axis | Definition in `2.7.0` Source | Status |
| :--- | :--- | :--- |
| **Product SemVer** | `Cargo.toml` & `nra.__version__ = "2.7.0"` | Source-only final snapshot (no `v2.7.0` git tag; PyPI remains at legacy `1.0.2`) |
| **Binary Header** | `MAGIC_BYTES = b"NRA\0"`, `FORMAT_VERSION = 3`, `HEADER_SIZE = 32` bytes | Frozen |
| **Manifest Magic** | 4 bytes following header (`NRA\x01` … `NRA\x06`; `{` for legacy v1 JSON) | In-memory hash table + binary search *(note: early v1 docs mislabeled this a B+ Tree)* |

### Security & Correctness Hardening (Sept–Oct 2026 Audit)

Before freezing the codebase, a full 177-finding audit ([`docs/NRA_AUDIT_PLAN_2026-09-30.md`](docs/NRA_AUDIT_PLAN_2026-09-30.md)) was executed and Phase 0/1 fixes were verified locally on macOS arm64:

- **Authenticated Per-Block Crypto (`crypto_version = 1`, flag `0x200`):** AES-256-GCM uses 96-bit CSPRNG nonces and binds Additional Authenticated Data (`AAD = "NRA1" || archive_uuid || block_offset_le_u64`) to prevent block transplant or offset tampering across or within archives.
- **Zip-Slip Confinement & Fail-Closed I/O (`P0-01`, `P0-07`, `P0-09`, `QA-B2`):** Extraction validates all archive paths via `safe_relative_path` (rejecting `..`, absolute roots, and drive prefixes); ordinary reads fail closed on corruption; packing aborts cleanly on unreadable inputs, symlink loops, or `u32` size overflows.
- **Decompression Bomb & OOM Caps (`limits.rs`, `P0-05`, `P0-06`):** Enforces explicit allocation bounds (`64 MiB` manifest, `32 MiB` compressed block, `64 MiB` uncompressed block, `4 GiB` single file, `4096 B` path).
- **Canonical Verification (`QA-B1`, `QA-B4`) & DDP Safety (`P1-16`):** `nra-cli verify-beta` validates embedded manifests and per-chunk BLAKE3 digests; fixed DDP `ZeroDivisionError` edge cases, FFI boundary panics, and restricted POSIX SHM caching (`0o600`, opt-in via `NRA_SHM_CACHE=1`).

---

## 🔬 Systems Postmortem: Empirical Findings & Why Format Support Ended

All metrics below come directly from committed benchmark reports and audit logs ([`docs/NRA_TESTING_AND_BENCHMARKS.md`](docs/NRA_TESTING_AND_BENCHMARKS.md), [`docs/ПЛАН_v2x.md`](docs/ПЛАН_v2x.md), [`docs/NRA_BENCHMARK_REPORTS_COMBINED.md`](docs/NRA_BENCHMARK_REPORTS_COMBINED.md)).

### 1. Archive Footprint (FastCDC + Zstd Solid Compression vs Uncompressed TAR)

Grouping small files into Zstd-compressed solid blocks with FastCDC deduplication meaningfully shrinks redundant, text, PCM/WAV, and small-image corpora, while offering negligible savings on already compressed large JPEGs:

| Dataset | Uncompressed TAR | NRA Archive | Size Ratio (`NRA / TAR`) | Observation |
| :--- | :---: | :---: | :---: | :--- |
| **MNIST** | 117.20 MB | **17.32 MB** | `0.148×` | High redundancy across tiny grayscale images |
| **Speech Commands** | 148.38 MB | **44.49 MB** | `0.300×` | Strong solid-block compression on short audio clips |
| **Heterogeneous Mixed** | 135.36 MB | **43.47 MB** | `0.321×` | Text + WAV + JPEG benefits from cross-file solid blocks |
| **CIFAR-10** | 194.41 MB | **113.18 MB** | `0.582×` | Eliminates 512-byte TAR header padding across 60k tiny files |
| **Imagenette** | 514.50 MB | **505.78 MB** | `0.983×` | Pre-compressed JPEGs barely compress further (`< 2%` gain) |

### 2. Cloud HTTP Range Streaming: Byte Amplification, Cache Thrashing & Manifest Latency

When streaming `.nra` archives hosted on Hugging Face Hub over HTTP Range requests during PyTorch training epochs, solid-block granularity collided with random-access shuffling:

| Workload & Version | Archive Size | NRA Cold-Epoch Network Traffic | WebDataset Baseline Traffic | Key Empirical Failure Mode |
| :--- | :---: | :---: | :---: | :--- |
| **CIFAR-10 (global shuffle)** | 113.2 MB | **623.5 MB** | **106.3 MB** | **`~5.9×` egress amplification** vs WebDataset under uncoordinated random sample fetches |
| **Imagenette (`v2.5.1`, pre-triage)** | ~530 MB | **~6,500 MB** *(aborted at 40 min)* | ~600 MB | **`~12×` cache thrashing:** `64 × 4 MB ≈ 256 MB` block cache continuously evicted 4 MB blocks before sibling samples were read |
| **Imagenette (`v2.6.0` Base, post-fix)** | 505.8 MB | **737.2 MB** *(Hot Ep.2: 0.2 MB)* | **600.3 MB** *(Ep.2: 618.8 MB)* | Even after prefetch dedup, cold epoch transferred **`1.46×`** archive size (`52.9 FPS` WebDataset vs `41.5 FPS` NRA Base cold) |
| **Imagenette (`v2.6.0` Markov / Full Stack)** | 505.8 MB | **1,026.3 MB / 1,004.0 MB** | **600.3 MB** | Speculative Markov prefetch increased cold egress to **`~2.0×`**; Full Stack was **`2–2.7×` slower** than plain NRA Base in warm epochs on 5/6 datasets |
| **Speech Commands (`v2.6.0`, post-fix)** | 44.5 MB | **335.8 MB** | ~148 MB | **`7.5×` byte amplification** relative to archive size during cold cloud epoch |

- **Cold Manifest Startup Latency:** Downloading and parsing the monolithic front manifest over HTTP took **`30–150 s` (and up to `357 s` on Imagenette)** before the first training batch, compared to **`2–3 s`** TTFB for sequential `WebDataset` TAR streaming.

### 3. Local NVMe + NVIDIA RTX 5090 (Blackwell) Throughput Benchmarks

Tested on a Clore.ai GPU node (**NVIDIA RTX 5090**, `batch_size=32`, `num_workers=4` — [`docs/NRA_BENCHMARK_REPORTS_COMBINED.md`](docs/NRA_BENCHMARK_REPORTS_COMBINED.md#L40-L107)):

| Benchmark Corpus | WebDataset (TAR) | TFRecord | Apache Arrow (Feather) | Raw Files | NRA (Best Measured) | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Wikiart (`~1.3 GB`, 2,000 JPEGs)** | **285.62 FPS** *(TTFB 0.39s)* | 174.25 FPS *(0.69s)* | 168.57 FPS *(0.65s)* | 166.92 FPS *(0.81s)* | **135.40 FPS** *(TTFB 0.96s)* | NRA trailed WebDataset by **`2.1×`** and trailed all baselines |
| **Multimodal Mixed (`1k JPEG + 1k TXT + 1k FLAC`)** | 436.00 Cold / 474.26 Warm FPS *(0.28s)* | **481.17 FPS** *(TTFB 0.28s)* | 464.56 FPS *(0.27s)* | 431.73 FPS *(0.52s)* | **386.40 Cold / 376.15 Warm FPS** *(TTFB 0.63s)* | NRA trailed TFRecord, Arrow, WebDataset, and Raw Files on both throughput and TTFB |

*(Note: NRA outperformed baselines on isolated plain-text Wikipedia slices — `1123.82 FPS` vs TFRecord `1079.74 FPS` and Arrow `945.92 FPS` — where Zstd dictionary compression reduced byte movement, and tied on end-to-end compute-bound ResNet-18 SGD at `0.27 steps/s` where GPU compute masked I/O differences.)*

### 4. Architectural Root Causes Identified in `2.7.0`

Code-level inspection during the September–October 2026 audit isolated five structural reasons for the results above:

1. **Solid-Block Granularity vs True Random Access:** Packing dozens or hundreds of samples into `256 KiB`–`8 MiB` solid blocks optimizes compression ratio, but any uncached random sample lookup over HTTP Range must fetch and decompress the entire block (`bytes_fetched ≫ useful_sample_bytes`).
2. **File-Level Worker/DDP Sharding (`nra-core/src/sampler.rs:167,189`):** `DeterministicSampler` partitions indices via `skip(rank).step_by(world_size)` at the **file** level rather than at the **solid-block** level. In multi-worker or multi-GPU training, every worker pulls overlapping solid blocks, multiplying network egress by worker count.
3. **Unbounded Epoch Prefetch Over a Fixed FIFO Cache (`nra-python/src/lib.rs:611`, `nra-core/src/async_reader.rs:41,284-290`):** Scheduling an entire epoch's block offsets upfront (`next_block_offsets(&refs, refs.len())`) without consumer backpressure into a 64-slot FIFO cache (`order.remove(0)`) causes background tasks to evict prefetched blocks before `DataLoader` consumes them.
4. **Plaintext Unauthenticated Manifest:** While block payloads support AES-256-GCM with AAD, the archive header and manifest remain unencrypted and unauthenticated — leaking filenames, file sizes, and unkeyed BLAKE3 chunk hashes, which prevents zero-trust untrusted-bucket deployment without redesigning the format envelope.
5. **Runtime & Hardware-Stub Friction:** `NRACloudDataset` with `num_workers > 0` suffered CPython fork/GIL socket contention; bursty HTTP Range prefetch triggered CDN/Cloudflare `HTTP 429` rate limits; Cargo features `cuda` and `gds` in `nra-core` remained CPU Rayon fallback stubs, and experimental `ebpf` code did not compile.

---

## 🧭 Recommended Production Alternatives (2026+)

If you are building ML training pipelines or dataset storage today, **do not adopt `.nra`**. Use the mature open-source standards below depending on your workload:

| Workload / Requirement | Recommended 2026+ Standard | Why It Wins |
| :--- | :--- | :--- |
| **Multimodal datasets, cloud random access, global shuffle & media blobs** | **[Lance v2 (Blob v2)](https://github.com/lancedb/lance)** | Rust/Arrow core, native `hf://` support on Hugging Face Hub, O(1) random access & lazy seekable video/audio/image blobs without solid-block over-fetch, ACID versioning, PyTorch / Ray / DuckDB / LeRobot ecosystem |
| **Chunk-level deduplication for datasets & model weights** | **[Hugging Face Xet](https://huggingface.co/docs/hub/xet) + [Parquet CDC](https://arrow.apache.org/)** | Native GearHash Content-Defined Chunking + LZ4F Xorbs on HF Hub and `use_content_defined_chunking=True` in PyArrow — zero custom archive wrapper required |
| **Encrypted PyTorch DDP cloud streaming** | **[Lightning LitData](https://github.com/Lightning-AI/litdata)** (`FernetEncryption`) | Purpose-built S3/GCS/Azure/R2 PyTorch streaming with chunk/sample encryption, worker-aware shard assignment, and exact mid-epoch state resume |
| **Sequential cloud streaming & indexed TAR shards** | **[WebDataset + `wids`](https://github.com/webdataset/webdataset)**, **[MosaicML Streaming (`.mds`)](https://github.com/mosaicml/streaming)**, **[ArrayRecord + Grain](https://github.com/google/grain)** | Battle-tested sequential throughput (`2–3 s` cold start, zero over-fetch under shard-windowed shuffle) and deterministic multi-node resumption |
| **Next-gen columnar & multidimensional tensor storage** | **[Vortex](https://github.com/spiraldb/vortex)** (LF AI & Data), **[Icechunk](https://icechunk.io/) + Zarr v3**, **Seekable Zstd** | Hardware-efficient compressed columnar encodings, transactional cloud tensor arrays, and frame-indexed random-access Zstd streams |

---

## 🧪 Reproducing & Inspecting Locally from Source (`2.7.0` Snapshot)

> **Note:** Do not run `--all-features` with Cargo (`ebpf` is an unmaintained experimental stub). Do not use `pip install nra` (`1.0.2`) to evaluate the `2.7.0` codebase.

### 1. Rust Core, CLI & Security Regression Suite

```bash
# Check formatting and lint clean (excluding PyO3 cdylib crate; on Linux without CUDA/nvcc also add --exclude nra-tensor)
cargo fmt --all -- --check
cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings

# Run unit, integration, and Phase 0 security tests (zip-slip, AAD crypto, parser limits, verify-beta)
cargo test --workspace --exclude nra-python --all-targets

# Run the CLI directly from source
cargo run --release -p nra-cli -- --help
```

### 2. Local Python Extension (`nra` + `nra_datasets`)

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip maturin pytest

# Build and install local 2.7.0 wheel
maturin build --release -m nra-python/Cargo.toml
python3 -m pip install nra-python/target/wheels/*.whl --force-reinstall

# Run Python smoke & unit test suite (optional extras: pip install torch numpy)
python3 -m pytest -q nra-python/tests
```

### 3. Reproducible Benchmark Harness (`bench/harvest`)

```bash
python3 -m pytest -q bench/harvest/tests
```

---

## 🎓 Future Academic Scope (ITMO University — Deferred Stage 2)

While `.nra` is **permanently closed as a commercial or general-purpose software product**, this codebase and the [`bench/harvest/`](bench/harvest) measurement harness are retained for a deferred empirical systems study at **ITMO University**:

> *“Empirical Trade-offs of Solid-Block Archives for Cloud Random-Access ML Training: Over-Fetch, Cache Thrashing, and Comparative Evaluation Against Lance v2, WebDataset, and HF Xet”*

Planned academic ablations (documented in [`docs/NRA_ROADMAP_2026-12-04.md`](docs/NRA_ROADMAP_2026-12-04.md#3-stage-2--future-academic-research-track-itmo-нир--курсовая--вкр)) isolate:
1. Solid-block size (`256 KiB`–`8 MiB`) vs HTTP Range byte amplification (`bytes_fetched / useful_bytes`) across sequential, block-window, and global-shuffle regimes.
2. File-level vs block-level multi-worker sharding (`sampler.rs`) and bounded LRU vs unbounded FIFO prefetch dynamics (`async_reader.rs`).
3. Cold-start TTFB and cloud egress cost modeling against **Lance v2**, **WebDataset/`wids`**, and **Lightning LitData**.

---

## 📚 Repository Documentation & Audit Trail

- **Closeout & Academic Roadmap (Canonical):** [`docs/NRA_ROADMAP_2026-12-04.md`](docs/NRA_ROADMAP_2026-12-04.md)
- **Closeout Engineering Handoff:** [`docs/NRA_HANDOFF_NEXT_2026-12-04.md`](docs/NRA_HANDOFF_NEXT_2026-12-04.md)
- **Security Policy & Limitations:** [`SECURITY.md`](SECURITY.md)
- **Changelog (`2.7.0` Final Snapshot):** [`CHANGELOG.md`](CHANGELOG.md)
- **177-Finding Security & Code Audit (Sept 2026):** [`docs/NRA_AUDIT_PLAN_2026-09-30.md`](docs/NRA_AUDIT_PLAN_2026-09-30.md)
- **Architecture Decision Records (Phase 0–2):** [`docs/NRA_ADR_PHASE0_2026-09-21.md`](docs/NRA_ADR_PHASE0_2026-09-21.md) · [`docs/NRA_ADR_PHASE1_2026-09-21.md`](docs/NRA_ADR_PHASE1_2026-09-21.md) · [`docs/NRA_ADR_PHASE2_2026-09-24.md`](docs/NRA_ADR_PHASE2_2026-09-24.md)
- **Historical Benchmark Logs & Reports (Audit Trail):** [`docs/NRA_TESTING_AND_BENCHMARKS.md`](docs/NRA_TESTING_AND_BENCHMARKS.md) · [`docs/NRA_BENCHMARK_REPORTS_COMBINED.md`](docs/NRA_BENCHMARK_REPORTS_COMBINED.md) · [`docs/ПЛАН_v2x.md`](docs/ПЛАН_v2x.md)

## 📄 License

Released under the [MIT License](LICENSE). Provided strictly **as-is**, without warranty or active maintenance.
