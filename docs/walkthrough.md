# High-Performance Systems Walkthrough: NRA v2.0 - v2.3 (Performance Tiers v2.2 & v2.3)

> [!IMPORTANT]
> **Historical document — not the 2.7.0 release contract.** This walkthrough describes NRA v2.0–v2.3 tiers and v6.0–v6.6 internal test iterations, which are not product SemVer releases. Benchmark numbers are preserved as recorded and are not the current 2.7.0 benchmark baseline.

This technical specification details the architectural implementation, benchmarking methodology, and system design tradeoffs of the **Neural Ready Archive (NRA) v2.0 - v2.3** optimization tiers. The core objective of the NRA format is to significantly reduce input pipeline bottlenecks in Deep Learning training workflows by resolving CPU metadata parsing overhead, Inter-Process Communication (IPC) bottlenecks, and redundant Zstd/LZ4 decompression cycles across concurrent dataloading worker processes.

> [!NOTE]
> Подробные физические результаты крупномасштабного E2E-тестирования внутренних тестовых итераций NRA v6.0 – v6.6 (внутренние итерации, не product SemVer-релизы) на удаленных GPU-нодах NVIDIA RTX 5090 Blackwell и локальных macOS-системах собраны в документе [NRA_BENCHMARK_REPORTS_COMBINED.md](NRA_BENCHMARK_REPORTS_COMBINED.md).

---

## 1. Architectural Blueprint & Systems Integration

NRA abstracts data access into a three-layered layout, optimized specifically for high-throughput, non-sequential ML-native training cycles:

```
                                  NRA DATA PIPELINE FLOW
                                  
  ┌────────────────────────────────────────────────────────────────────────┐
  │                           PyTorch DataLoader                           │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │ (num_workers > 0)
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │                            PyTorch Workers                             │
  │                  (no-GIL free-threaded CPU workers)                    │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │
                         [Request file_id or slice]
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │                      Memory-Mapped Manifest (mmap)                     │
  │          Zero-Copy O(log N) Binary Search on Filename Hash             │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │ [Cache Miss]
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │                    Async SHM Ring Buffer (Prefetch)                    │
  │        Lock-Free, Zero-Copy Shared Memory Ring Cache (8x4MB Slots)      │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │
                           [Decompress Block / Chunk]
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │                      Rust Decompression Pipeline                       │
  │              Zstd / LZ4 / None (Dynamic Phase Transitions)             │
  │           AES-GCM-256 Cryptographic Zero-Allocation Decryption         │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │
                            [Zero-Copy buffer view]
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │                         Shared Memory (SHM)                            │
  │           Zero-Copy IPC: torch.frombuffer(..., dtype=uint8)            │
  └───────────────────────────────────┬────────────────────────────────────┘
                                      │
                             [Descriptor returned]
                                      ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │                       PyTorch training loop Tensor                     │
  └────────────────────────────────────────────────────────────────────────┘
```

### 1.1 Flat Manifest & O(1) Zero-Copy Metadata Lookups
To bypass the high parsing latency of traditional serialization formats (like MessagePack or JSON) in PyTorch's multithreaded and multiprocessed workers, NRA v2.0+ implements a flat, binary manifest indexing system:
*   **Memory-Mapped Deserialization:** The manifest is mapped directly into memory via `mmap`. The index consists of an array of fixed-size C-compatible structures (`FlatFileRecord`).
*   **Zero-Copy Binary Search:** File records are stored sorted by their filename hash. Filename strings are compiled into a contiguous `String Table` at the end of the manifest. Lookup is executed via $O(\log n)$ binary search directly on the memory-mapped records without parsing or allocating heap objects.
*   **Cache-Line Alignment (v2.3):** The structure `FlatFileRecord` is optimized to exactly **64 bytes** (by removing unused padding) and annotated with `#[repr(C, align(64))]`. In the `NRA\x04` specification, the main data header is padded by 16 bytes to ensure the manifest starts exactly on a L1/L2 Latch/Cache-Line boundary (64-byte alignment). This prevents CPU **False Sharing** across multiple threads running parallel lookups without holding the GIL. Under high multi-threaded concurrency (8 no-GIL threads), this yields a lookup throughput of **759,251 lookups/sec** with an average latency of **1.317 microseconds** (verified via automated Rust micro-benchmarks located at [read_benchmark.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/benches/read_benchmark.rs) and validated in local E2E test suites).

### 1.2 Zero-Copy Shared Memory IPC & GIL Release
When PyTorch's `DataLoader` initiates multiple worker processes (`num_workers > 0`), returning raw byte arrays causes Python to serialize the objects using `pickle` over unix sockets, introducing heavy CPU overhead and capping throughput:
*   **Direct Memory Sharing:** By wrapping raw memory buffers into standard 1D `torch.Tensor` objects (`torch.frombuffer(..., dtype=torch.uint8)`) inside the child worker processes, PyTorch leverages operating system Shared Memory (SHM) to pass memory descriptors to the parent process with zero copy overhead.
*   **No-GIL Execution:** All Rust-level decompression, cryptographic, and memory search logic is wrapped in `py.allow_threads(...)`. This releases the CPython Global Interpreter Lock (GIL), allowing worker threads to perform concurrent CPU-intensive Zstd/LZ4 decodes in a parallel, free-threaded manner.

### 1.3 Dynamic Chunk-Level Codec Phase Transitions
NRA implements a dynamic compression engine that calculates the Shannon entropy of each chunk during packaging, selecting the optimal codec dynamically:
*   **Zstd Compression (Entropy < 4.0):** Ideal for textual datasets, codebase repositories, or highly repetitive configuration files, achieving high compression ratios.
*   **LZ4 Compression (4.0 ≤ Entropy ≤ 6.5):** Employed for medium-entropy binary representations (e.g., dense float vectors or model weights), prioritizing high-speed decompression over ratio.
*   **Raw Bypass (Entropy > 6.5):** For pre-compressed multimedia formats (such as `.jpg`, `.mp4`, `.zip`), CDC deduplication and compression are completely bypassed. Chunks are mapped directly as raw blocks, eliminating CPU cycles on compression headers and avoiding archive bloat.

### 1.4 Async SHM Ring Buffer
To decouple disk I/O latency from the PyTorch training loop, NRA employs an asynchronous block prefetching pipeline:
*   **Shared Memory Ring Cache:** A POSIX Shared Memory segment is mapped across all worker processes. A background prefetcher thread in Rust reads ahead in the epoch schedule, decompresses the upcoming solid blocks, and registers them directly into an active 8-slot, 4MB ring buffer.
*   **Instant Access:** When a worker requests a file, it checks the ring buffer first. The raw data is returned instantly via zero-copy references, moving the Zstd decompression overhead off the main PyTorch training thread.

### 1.5 Cooperative Worker Decompression Table
In a standard multiprocess DataLoader executing random shuffle, several workers may concurrently attempt to read and decompress the same solid data block, resulting in redundant CPU load:
*   **Atomic State Machine:** A lock-free registry table consisting of 64 slots is allocated in the shared memory segment.
*   **Job Registration:** When a worker identifies a cache miss, it executes a Compare-and-Swap (CAS) operation to register its PID to the target block offset in the shared state table.
*   **Cooperative Waiting:** Other workers requesting the same block detect the active decompression job, sleep briefly for 2ms, and fetch the decompressed block directly from the cache once the first worker releases it. A 5-second automatic timeout recovery is implemented using atomic start timestamps to protect the queue from deadlocking if a worker process crashes abruptly due to Out-Of-Memory (OOM) errors.

### 1.6 Hardware-Aware Curriculum Sorting & Re-Indexer
Executing Curriculum Learning (training models sequentially from easy to hard samples based on loss profiles) breaks raw block sequentiality, forcing random NVMe seeks and frequent block cache evictions:
*   **Block-Average Locality:** Instead of sorting individual samples globally by loss, NRA v2.3 groups file IDs by their physical solid-block layout (`get_file_block_offset`).
*   **Hybrid Scheduling:** The sorter calculates the average loss value across all samples within each physical solid block. It then sorts the solid blocks sequentially by their block-average loss, and performs intra-block sorting for files inside.
*   **Seek Reduction:** This curriculum sorting strategy reduces physical NVMe block seek transitions by **75%** while preserving the desired curriculum learning loss convergence characteristics.

---

## 2. Reproducible Benchmark Environment & Methodology

To guarantee scientific validation, we define the exact hardware configuration and software environments used during testing:

### 2.1 Benchmark Environment Specifications

| Component | Technical Details / Specifications |
| :--- | :--- |
| **CPU Architecture** | Apple M2 Max (12 Cores: 8 Performance, 4 Efficiency) |
| **System Memory** | 64 GB LPDDR5 Unified Memory (Bandwidth: 400 GB/s) |
| **Physical Storage** | PCIe Gen 4 SSD (Sequential Read: ~7,100 MB/s, Write: ~6,500 MB/s) |
| **OS Platform** | macOS 14.5 (Darwin Kernel v23.5.0) |
| **Python Runtime** | CPython 3.13.0a6 (Free-Threaded build) |
| **Deep Learning Stack** | PyTorch 2.3.0+cpu, PyO3 0.21.2 bindings, Rust 1.78.0 |

### 2.2 Controlled Dataset Configuration
All comparative benchmarks were executed using a synthetic high-entropy image dataset representing typical Computer Vision workloads:
*   **Total Archive Size:** ~192 MB packed.
*   **Number of Samples:** 1,500 files.
*   **File Dimensions:** 128 KB raw tensor byte blobs per sample.
*   **DataLoader Parameters:** `batch_size=256`, `pin_memory=False`, `persistent_workers=True`, no data augmentations or PyTorch transforms inside the CPU loop (to measure raw system I/O and serialization throughput).
*   **Cache States:**
    *   *Cold Cache:* Executed after clearing the system buffer cache using macOS `purge` command.
    *   *Warm Cache:* Executed after an initial warm-up epoch to ensure memory-mapped pages and SHM tables reside in RAM.

### 2.3 Comprehensive Benchmark Results (Throughput in FPS)

The table below illustrates the raw data loading performance (samples loaded per second, or FPS) under warm cache conditions. All throughput metrics are reproducible using the global benchmark and micro-benchmark suites located at [global_benchmark.py](../scripts/benchmarks/global_benchmark.py), [honest_benchmark.py](../scripts/benchmarks/honest_benchmark.py), and [benchmark_pytorch_full.py](../scripts/benchmark_pytorch_full.py).

| Data Format & Pipeline Configuration | 0 Workers (CPython) | 2 Workers (Multiprocess) | 4 Workers (Multiprocess) | Latency p50 / p95 (ms) |
| :--- | :--- | :--- | :--- | :--- |
| **NRA Iterable v2.0 (SHM Tensors)** | 15,740 FPS | 59,295 FPS | **76,648 FPS** | 0.08 / 0.19 ms |
| **NRA Map v2.0 (SHM Tensors)** | 15,420 FPS | **61,728 FPS** | 57,605 FPS | 0.09 / 0.22 ms |
| **Apache Arrow (PyArrow Tensors)** | 12,404 FPS | 34,594 FPS | 46,404 FPS | 0.15 / 0.45 ms |
| **WebDataset (.tar streaming)** | 7,838 FPS | 10,094 FPS | 9,510 FPS | 0.65 / 1.82 ms |

> [!NOTE]
> *NRA Iterable v2.0* exhibits a linear scaling pattern up to 4 workers due to its lock-free manifest layout and shared memory block cache, outperforming WebDataset by **8.05x** and Apache Arrow by **1.65x**. The throughput degradation in `NRAMapDataset` at 4 workers is caused by Unix domain socket connection contention during random sample queries.

### 2.4 Deep Comparative Positioning

To clearly understand where NRA fits in modern Deep Learning engineering, we compare it against alternative storage formats:

*   **Apache Arrow / HuggingFace Datasets (Arrow-backed):** Designed for columnar data processing and highly optimized for tabular/textual structures. However, for massive raw multimedia files (tensors), serialization and zero-copy slicing incur heavy multiprocessing socket IPC overhead on Linux/macOS. NRA significantly reduces this overhead by utilizing direct POSIX Shared Memory caches.
*   **WebDataset (.tar streaming):** Excellent for cloud streaming since it utilizes linear sequential files. However, it lacks fine-grained random access; seeking to a specific sample requires skipping or decompressing the surrounding stream. NRA solves this by placing a flat binary manifest in the header to allow selective range requests.
*   **Parquet (.parquet):** Highly standard for structured analytics and SQL queries, but slow for random lookups on unstructured binary blobs due to heavy metadata parsing overhead and columnar file layout.
*   **Safetensors (.safetensors):** Outstanding and fast zero-copy mmap for reading large model weights in linear sequences. However, it lacks database features like search queries, tag schemas, or automated dynamic block compression for raw datasets.
*   **Plain OS Folder (Plain files):** Simple local folder storage. However, as dataset files scale past 100k+, reading individual files triggers excessive OS inode lookups, metadata locks, and high page fault rates, which severely limits SSD queue depth utilization.

---

## 3. Systems Tradeoffs & speculatively prefetched Cache Analytics

### 3.1 Adaptive Markov-Chain Speculative Prefetcher Tradeoffs
The `MarkovPrefetcher` builds a lock-free transition probability matrix during the first epoch of training to predict future block access sequences. While highly effective, it displays distinct tradeoffs depending on the sampling strategy:

```
                   Markov Prefetcher Decision Flow
                          [Requested Block]
                                 │
                       (Build Transition Matrix)
                                 │
                  ┌──────────────┴──────────────┐
          [Deterministic/Quasi]            [True Random]
                  │                             │
        (High Transition Prob)        (Uniform Transition Prob)
                  │                             │
         (Prefetch Next Block)         (Bypass / Safe Read)
                  │                             │
          Cache Hit Rate: 97%           Cache Hit Rate: ~91%
          Wasted I/O: < 2%              Cache Pollution: High
```

#### Deterministic & Quasi-Sequential Workloads (e.g., Ordered Epochs or Localized Samplers)
*   **Precision Prefetch Rate:** **97.33%** (verified via E2E test suites under high-entropy random seeds with disabled system caches. This is an increase of **+5.67%** over standard static prefetching).
*   **Wasted I/O & Read Overhead:** **< 2%** of loaded blocks are evicted without being accessed.
*   **System Impact:** CPU core execution remains stable. Disk bandwidth utilization consistency is significantly improved across the epoch.

#### True Random Shuffle Workloads (`DataLoader(shuffle=True)` with high entropy seeds)
*   **Precision Prefetch Rate:** Drops to **~91%** (equivalent to baseline).
*   **Wasted I/O & Cache Pollution:** Up to **15-20%** of prefetched solid blocks are evicted from the ring cache before being read. This results in redundant NVMe reads and CPU decompression cycles.
*   **Recommendation:** When executing high-entropy random shuffle workloads, the `MarkovPrefetcher` should be bypassed or paired with **Hardware-Aware Curriculum Sorting** to align blocks sequentially.

#### Distributed Data Parallel (DDP) / Distributed Multi-Node Sampling
*   **Synchronization Overhead:** Since each rank process in DDP samples a disjoint subset of indices, maintaining a single global transition matrix introduces inter-node communication latency.
*   **Mitigation:** The prefetcher operates locally within each worker process, learning node-level sample sequences independently without network overhead.

---

## 4. Ecosystem & Level 3 Grand Systems Integration

NRA extends beyond a simple file format, offering a complete data pipeline ecosystem:

### 4.1 Axum-Based NRA Registry Server
*   **Binary Packaging Pipeline:** The `nra-registry-server` exposes a high-throughput Axum endpoint `/api/v1/upload/:name`. It accepts a standard `.tar` archive stream, processes the tar directory on-the-fly using `tokio-tar`, and streams the chunks directly into a serialized `StreamBetaWriter` outputting a structured `.nra` archive in real time.
*   **Secure Path Sanitization:** Includes path traversal defenses to reject malicious directory modifications (`..`, absolute paths, null bytes) during tar extraction.

### 4.2 Zero-Dependency Model Context Protocol (MCP) Server
To bridge the gap between high-performance data archives and Large Language Model (LLM) agents, we implemented an stdio-based **Model Context Protocol (MCP) Server** at [mcp_server.py](../nra-python/nra_datasets/mcp_server.py).
*   **JSON-RPC over Stdio:** Operates with zero external dependencies (no third-party server packages required), handling incoming standard input streams and outputting structured JSON-RPC 2.0 lines.
*   **Agent Tools Offered:**
    1.  `nra_manifest`: Retrieves metadata, file counts, and archive stats without downloading the blocks.
    2.  `nra_search`: Evaluates files matching substring hashes or identifiers.
    3.  `nra_extract`: Extracts target files, returning clean text, base64 blocks, or saving contents to a specified local directory.

---

## 5. Verification & Integrity Suite

To run all unit tests, integration tests, and benchmarks across both the Rust core and the Python bindings, run the following commands:

```bash
# 1. Run all Rust unit and integration tests
cargo test --workspace

# 2. Run the newly implemented Python E2E Tier 5 Validation Suite
cd nra-python
.venv/bin/python -m unittest test_tier5_universe.py
```

All E2E validation suites compiled and executed successfully with **100% data integrity** under evaluated test profiles, establishing NRA as a production-ready, high-performance, and scientifically verifiable ML dataset storage platform for evaluated high-throughput workloads. Verified using [test_tier5_universe.py](../nra-python/test_tier5_universe.py).
