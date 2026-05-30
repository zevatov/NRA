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
pub mod shm_cache; // Cross-process block cache in Shared Memory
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
pub mod poincare_compress; // Poincaré non-Euclidean delta-compression

pub use format::{FORMAT_VERSION, HEADER_SIZE, MAGIC_BYTES, NraHeader};
pub use manifest::{Compression, EmbeddingSpace, FileRecord, FileVector, Manifest};
pub use manifest::{BetaManifest, BetaChunkRecord, BetaFileRecord, BetaSummary};
pub use reader::NraReader;
pub use writer::{NraWriter, OptimizationMode};
pub use beta_writer::BetaWriter;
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
pub use gpu_direct::GpuDirectBuffer;
pub use poincare_compress::PoincareCompressor;
