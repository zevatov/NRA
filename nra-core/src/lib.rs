pub mod checksum;
pub mod compression;
pub mod format;
pub mod manifest;
pub mod reader;
pub mod writer;

// NRA BETA: Content-Defined Deduplication
pub mod dedup;
pub mod beta_writer;
pub mod beta_reader;
pub mod async_reader;
#[cfg(feature = "fuse")]
pub mod fuse;

// Stage 3: Advanced Features
pub mod codec;    // Dual codec: Zstd + LZ4
pub mod crypto;   // AES-256-GCM block encryption
pub mod metrics;  // Lock-free performance counters
pub mod stream_writer;  // Streaming single-pass writer
pub mod delta;    // Delta updates (append without rebuild)
#[cfg(not(target_family = "wasm"))]
pub mod shm_cache; // Cross-process block cache in Shared Memory

#[cfg(target_family = "wasm")]
pub mod shm_cache {
    pub struct ShmBlockCache;
    impl ShmBlockCache {
        pub fn open(_name: &str) -> std::io::Result<Self> {
            Ok(Self)
        }
        pub fn unlink(_name: &str) -> std::io::Result<()> {
            Ok(())
        }
        pub fn read_quantum(&self, _block_offset: u64) -> Option<Vec<u8>> {
            None
        }
        pub fn read_quantum_chunk(&self, _block_offset: u64, _inner_offset: usize, _length: usize) -> Option<Vec<u8>> {
            None
        }
        pub fn read_quantum_chunk_into(&self, _block_offset: u64, _inner_offset: usize, _length: usize, _out: &mut [u8]) -> bool {
            false
        }
        pub fn write_quantum(&self, _block_offset: u64, _data: &[u8]) -> bool {
            false
        }
        pub fn try_register_decompression_job(&self, _block_offset: u64) -> bool {
            true
        }
        pub fn finish_decompression_job(&self, _block_offset: u64) {}
        pub fn read_block(&self, _block_offset: u64) -> Option<Vec<u8>> {
            None
        }
        pub fn read_block_chunk(&self, _block_offset: u64, _inner_offset: usize, _length: usize) -> Option<Vec<u8>> {
            None
        }
        pub fn read_block_chunk_into(&self, _block_offset: u64, _inner_offset: usize, _length: usize, _out: &mut [u8]) -> bool {
            false
        }
        pub fn contains(&self, _block_offset: u64) -> bool {
            false
        }
        pub fn write_block(&self, _block_offset: u64, _data: &[u8]) -> bool {
            false
        }
    }
}
pub mod io_uring_reader; // io_uring async random access reader
pub mod vectored_reader; // High-performance parallel vectored random-access reads
pub mod varint_manifest; // Compact Landmarked Varint manifest indexes

// Stage 4: Revenue-Critical Features
pub mod sampler;        // Elastic Determinism + Mid-Epoch Resumption
pub mod vector_index;   // Embedded ANN for RAG pipelines
pub mod lensing;        // Gravitational Lensing Hilbert layout
pub mod recovery;       // Dataset check and self-healing recovery
pub mod bit_slicer;     // Floating point transposition for embedding compaction
pub mod self_healing;   // Poincaré holographic semantic prefetch & XOR correction
pub mod gpu_direct;     // GPUDirect Storage & GPU Decompression support
pub mod gpu_decompress;   // GPU Batch decompression & decryption
pub mod poincare_compress; // Poincaré non-Euclidean delta-compression
pub mod ebpf_prefetcher; // eBPF Kernel-Level Prefetcher
pub mod nra_protocol;    // NRA network client protocol


pub use format::{FORMAT_VERSION, HEADER_SIZE, MAGIC_BYTES, NraHeader};
pub use manifest::{Compression, EmbeddingSpace, FileRecord, FileVector, Manifest};
pub use manifest::{BetaManifest, BetaChunkRecord, BetaFileRecord, BetaSummary};
pub use reader::NraReader;
pub use writer::{NraWriter, OptimizationMode};
pub use beta_writer::{BetaWriter, optimize_archive_hot};
pub use beta_reader::BetaReader;
pub use async_reader::{AsyncRandomAccess, AsyncBetaReader};
pub use io_uring_reader::IoUringReader;
pub use vectored_reader::{VectoredReadRequest, read_vectored};
pub use varint_manifest::VarintManifest;
pub use codec::Codec;
pub use crypto::{encrypt_block, decrypt_block, key_from_env};
pub use metrics::{Metrics, MetricsSnapshot};
pub use lensing::sort_by_lensing;
pub use recovery::{check_archive_integrity, recover_archive, ArchiveIntegrityReport};
pub use bit_slicer::{transpose_f32, untranspose_f32, untranspose_f32_into, transpose_bytes_if_embedding, untranspose_bytes_if_embedding};
pub use self_healing::{generate_parity_block, reconstruct_via_parity, get_holographic_fallback};
pub use gpu_direct::{GpuDirectBuffer, decompress_buffers_gpu};
pub use gpu_decompress::decompress_batch_gpu;
pub use poincare_compress::PoincareCompressor;
pub use ebpf_prefetcher::EbpfPrefetcher;
pub use nra_protocol::{NraUrl, BloomManifest, Landmark, NraProtocolClient};
