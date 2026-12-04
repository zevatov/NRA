pub mod checksum;
pub mod compression;
pub mod format;
pub mod limits;
pub mod manifest;
pub mod reader;
pub mod writer;

// NRA BETA: Content-Defined Deduplication
pub mod async_reader;
pub mod beta_reader;
pub mod beta_writer;
pub mod dedup;
#[cfg(all(target_family = "unix", feature = "fuse"))]
pub mod fuse;

// Stage 3: Advanced Features
pub mod codec; // Dual codec: Zstd + LZ4
pub mod crypto; // AES-256-GCM block encryption
pub mod delta; // Delta updates (append without rebuild)
pub mod metrics; // Lock-free performance counters
#[cfg(target_family = "unix")]
pub mod shm_cache;
pub mod stream_writer; // Streaming single-pass writer // Cross-process block cache in Shared Memory

#[cfg(not(target_family = "unix"))]
pub mod shm_cache {
    pub fn env_opt_in() -> bool {
        false
    }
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
        pub fn read_quantum_chunk(
            &self,
            _block_offset: u64,
            _inner_offset: usize,
            _length: usize,
        ) -> Option<Vec<u8>> {
            None
        }
        pub fn read_quantum_chunk_into(
            &self,
            _block_offset: u64,
            _inner_offset: usize,
            _length: usize,
            _out: &mut [u8],
        ) -> bool {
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
        pub fn read_block_chunk(
            &self,
            _block_offset: u64,
            _inner_offset: usize,
            _length: usize,
        ) -> Option<Vec<u8>> {
            None
        }
        pub fn read_block_chunk_into(
            &self,
            _block_offset: u64,
            _inner_offset: usize,
            _length: usize,
            _out: &mut [u8],
        ) -> bool {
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
pub mod varint_manifest;
pub mod vectored_reader; // High-performance parallel vectored random-access reads // Compact Landmarked Varint manifest indexes

// Stage 4: Revenue-Critical Features
pub mod bit_slicer; // Floating point transposition for embedding compaction
pub mod ebpf_prefetcher; // eBPF Kernel-Level Prefetcher
pub mod gpu_decompress; // GPU Batch decompression & decryption
pub mod gpu_direct; // GPUDirect Storage & GPU Decompression support
pub mod lensing; // Gravitational Lensing Hilbert layout
pub mod nra_protocol;
pub mod poincare_compress; // Poincaré non-Euclidean delta-compression
pub mod recovery; // Dataset check and self-healing recovery
pub mod sampler; // Elastic Determinism + Mid-Epoch Resumption
pub mod self_healing; // Poincaré holographic semantic prefetch & XOR correction
pub mod vector_index; // Embedded ANN for RAG pipelines // NRA network client protocol

pub use async_reader::{AsyncBetaReader, AsyncRandomAccess};
pub use beta_reader::BetaReader;
pub use beta_writer::{BetaWriter, optimize_archive_hot};
pub use bit_slicer::{
    is_embedding_id, transpose_bytes_if_embedding, transpose_f32, untranspose_bytes_if_embedding,
    untranspose_f32, untranspose_f32_into,
};
pub use codec::Codec;
pub use crypto::{
    CRYPTO_VERSION_AAD_V1, FLAG_AAD_V1, FLAG_ENCRYPTED, build_block_aad, decrypt_block,
    decrypt_block_inplace, encrypt_block, key_from_env, uses_aad_v1,
};
pub use dedup::canonical_bytes;
pub use ebpf_prefetcher::EbpfPrefetcher;
pub use format::{FORMAT_VERSION, HEADER_SIZE, MAGIC_BYTES, NraHeader};
pub use gpu_decompress::decompress_batch_gpu;
pub use gpu_direct::{GpuDirectBuffer, decompress_buffers_gpu};
pub use io_uring_reader::IoUringReader;
pub use lensing::sort_by_lensing;
pub use limits::{
    MAX_COMPRESSED_BLOCK, MAX_FILE_ORIGINAL, MAX_MANIFEST_BYTES, MAX_PATH, MAX_UNCOMPRESSED_BLOCK,
    MAX_VARINT_BYTES, MAX_VARINT_DATA, MAX_VARINT_LANDMARKS,
};
pub use manifest::{BetaChunkRecord, BetaFileRecord, BetaManifest, BetaSummary};
pub use manifest::{Compression, EmbeddingSpace, FileRecord, FileVector, Manifest};
pub use metrics::{Metrics, MetricsSnapshot};
pub use nra_protocol::{BloomManifest, Landmark, NraProtocolClient, NraUrl};
pub use poincare_compress::PoincareCompressor;
pub use reader::NraReader;
pub use recovery::{ArchiveIntegrityReport, check_archive_integrity, recover_archive};
pub use self_healing::{generate_parity_block, get_holographic_fallback, reconstruct_via_parity};
pub use varint_manifest::VarintManifest;
pub use vectored_reader::{VectoredReadRequest, read_vectored};
pub use writer::{NraWriter, OptimizationMode};
