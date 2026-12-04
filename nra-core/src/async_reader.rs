//! NRA Async Reader: Zero-download streaming for Cloud Native workloads.
//!
//! This module provides the core abstraction for reading NRA BETA archives
//! from any async random-access source (HTTP Range, S3, local async file, etc.)
//!
//! ## Prefetch API
//!
//! When the reader is wrapped in `Arc`, call `prefetch_blocks()` to schedule
//! background downloads of blocks that will likely be needed soon. This enables
//! double-buffering: GPU processes block N while block N+1 is downloading.

use crate::checksum::calc_crc32;
use crate::metrics::{Metrics, MetricsSnapshot};

use crate::format::{HEADER_SIZE, NraHeader};
use crate::manifest::BetaManifest;
use std::collections::{HashMap, HashSet};
use std::io;
use std::sync::Arc;
use tokio::sync::{Mutex, OnceCell};

/// Maximum manifest size we will accept from an untrusted source (1 GiB).
/// Protects against malicious servers advertising absurdly large manifests.
const MAX_MANIFEST_SIZE: u64 = 1 << 30;

/// Abstract trait for stateless, asynchronous random access (e.g. HTTP Range).
pub trait AsyncRandomAccess: Send + Sync {
    /// Read exactly `length` bytes at `offset`.
    fn read_at(
        &self,
        offset: u64,
        length: usize,
    ) -> impl std::future::Future<Output = io::Result<Vec<u8>>> + Send;

    /// Get the total size of the resource, if known.
    fn size(&self) -> impl std::future::Future<Output = io::Result<u64>> + Send;
}

/// Default maximum number of decompressed blocks to keep in the async cache.
/// At 4 MB per block, 64 entries ≈ 256 MB max cache footprint.
const DEFAULT_MAX_CACHED_BLOCKS: usize = 64;

/// Asynchronous reader for NRA BETA archives (Cloud Streaming).
pub struct AsyncBetaReader<R: AsyncRandomAccess> {
    source: R,
    #[allow(dead_code)]
    header: NraHeader,
    manifest: BetaManifest,
    /// Fast lookup: chunk hash → index into chunk_table
    chunk_index: HashMap<[u8; 32], usize>,
    /// Fast lookup: file_id → index into manifest.files
    file_index: HashMap<String, usize>,
    /// Thread-safe block cache using single-flight pattern (OnceCell).
    /// Prevents the Thundering Herd problem: if 10 tasks request the same
    /// block concurrently, only the first one fetches it; the rest await.
    /// Bounded to max_cached_blocks entries to prevent OOM.
    block_cache: Mutex<BlockCache>,
    max_cached_blocks: usize,
    /// Decoded Zstd dictionary for decompression (if archive was built with one).
    dictionary: Option<Vec<u8>>,
    /// Lock-free performance counters for cache hits, misses, bytes streamed, etc.
    metrics: Metrics,
    /// Tracks block offsets currently being fetched by prefetch_blocks spawned tasks.
    /// Prevents duplicate HTTP Range requests for the same block.
    in_flight: Mutex<HashSet<u64>>,
}

/// LRU-bounded block cache for async reader.
struct BlockCache {
    entries: HashMap<u64, Arc<OnceCell<Vec<u8>>>>,
    order: Vec<u64>,
}

impl<R: AsyncRandomAccess> AsyncBetaReader<R> {
    /// Open an archive from an async random access source (e.g. HTTP server).
    pub async fn open(source: R, max_cached_blocks: Option<usize>) -> io::Result<Self> {
        // 1. Read 32-byte header
        let header_buf = source.read_at(0, HEADER_SIZE).await?;
        let header_array: [u8; HEADER_SIZE] = header_buf
            .try_into()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Invalid header length"))?;
        let header = NraHeader::from_bytes(&header_array)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        // 2. Validate manifest size against DoS limit (КРИТИЧНО-2 fix)
        if header.manifest_size > MAX_MANIFEST_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Manifest size {} bytes exceeds safety limit of {} bytes",
                    header.manifest_size, MAX_MANIFEST_SIZE
                ),
            ));
        }

        // 3. Read manifest bytes
        let manifest_buf = source
            .read_at(header.manifest_offset, header.manifest_size as usize)
            .await?;

        // 4. Deserialize manifest (supports legacy, flat V3/V4/V5, and varint V6 manifests)
        let is_flat = manifest_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V3)
            || manifest_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V4)
            || manifest_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V5);
        let is_v6 = manifest_buf.starts_with(crate::varint_manifest::MANIFEST_MAGIC_V6);
        let manifest = if is_v6 {
            let varint_man = crate::varint_manifest::VarintManifest::deserialize(&manifest_buf)?;
            varint_man.to_flat_manifest()?.to_beta_manifest()
        } else if is_flat {
            let flat = crate::manifest::FlatManifest::deserialize(&manifest_buf)?;
            flat.to_beta_manifest()
        } else {
            BetaManifest::deserialize(&manifest_buf)?
        };

        // 5. Decode Zstd dictionary if present (CRIT-1 fix)
        let dictionary = if let Some(dict_b64) = &manifest.dictionary {
            use base64::{Engine as _, engine::general_purpose::STANDARD};
            Some(STANDARD.decode(dict_b64).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Dictionary decode error: {}", e),
                )
            })?)
        } else {
            None
        };

        let chunk_index: HashMap<[u8; 32], usize> = manifest
            .chunk_table
            .iter()
            .enumerate()
            .map(|(i, c)| (c.hash, i))
            .collect();

        let file_index: HashMap<String, usize> = manifest
            .files
            .iter()
            .enumerate()
            .map(|(i, f)| (f.id.clone(), i))
            .collect();

        let cache_limit = max_cached_blocks.unwrap_or(DEFAULT_MAX_CACHED_BLOCKS);

        Ok(Self {
            source,
            header,
            manifest,
            chunk_index,
            file_index,
            block_cache: Mutex::new(BlockCache {
                entries: HashMap::new(),
                order: Vec::new(),
            }),
            max_cached_blocks: cache_limit,
            dictionary,
            metrics: Metrics::new(),
            in_flight: Mutex::new(HashSet::new()),
        })
    }

    pub fn manifest(&self) -> &BetaManifest {
        &self.manifest
    }

    pub fn file_ids(&self) -> Vec<&str> {
        self.manifest.files.iter().map(|f| f.id.as_str()).collect()
    }

    /// Take a snapshot of all runtime metrics (cache hits/misses, bytes streamed, etc.).
    pub fn metrics_snapshot(&self) -> MetricsSnapshot {
        self.metrics.snapshot()
    }

    /// Given a list of upcoming file_ids, return unique block offsets to prefetch.
    ///
    /// Scans the chunk table for each file_id and collects the unique block
    /// offsets that contain those chunks, up to `max_blocks` entries.
    pub fn next_block_offsets(&self, upcoming_file_ids: &[&str], max_blocks: usize) -> Vec<u64> {
        let mut offsets = Vec::new();
        let mut seen = HashSet::new();
        for file_id in upcoming_file_ids {
            if let Some(&idx) = self.file_index.get(*file_id) {
                let file_record = &self.manifest.files[idx];
                for chunk_hash in &file_record.chunks {
                    if let Some(&idx) = self.chunk_index.get(chunk_hash) {
                        let offset = self.manifest.chunk_table[idx].offset;
                        if seen.insert(offset) {
                            offsets.push(offset);
                        }
                    }
                }
            }
            if offsets.len() >= max_blocks {
                break;
            }
        }
        offsets.truncate(max_blocks);
        offsets
    }

    /// Retrieve the physical block offset of the first chunk of a file.
    /// Useful for curriculum-aware sorting and block locality optimization.
    pub fn get_file_block_offset(&self, file_id: &str) -> Option<u64> {
        if let Some(&idx) = self.file_index.get(file_id) {
            let file_record = &self.manifest.files[idx];
            if let Some(chunk_hash) = file_record.chunks.first()
                && let Some(&idx) = self.chunk_index.get(chunk_hash)
            {
                return Some(self.manifest.chunk_table[idx].offset);
            }
        }
        None
    }

    /// Read and reconstruct a file asynchronously.
    pub async fn read_file(&self, file_id: &str) -> io::Result<Vec<u8>> {
        self.metrics.record_file_read();

        let idx = self.file_index.get(file_id).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "File not found in BETA manifest")
        })?;
        let file_record = &self.manifest.files[*idx];

        let expected_size = file_record.original_size as usize;

        let mut result = Vec::with_capacity(expected_size);

        for hash_hex in &file_record.chunks {
            let chunk_data = self.read_chunk(hash_hex).await?;
            result.extend_from_slice(&chunk_data);
        }

        if result.len() != expected_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Reconstructed size mismatch for '{}': expected {}, got {}",
                    file_id,
                    expected_size,
                    result.len()
                ),
            ));
        }

        Ok(result)
    }

    /// Ensure a block at the given offset is loaded into the cache.
    ///
    /// This is the internal workhorse used by both `read_chunk` and `prefetch_blocks`.
    /// It uses the single-flight OnceCell pattern: the first caller fetches,
    /// all concurrent callers for the same offset await the same result.
    ///
    /// Returns the CRC and compressed_size needed for the fetch. These are
    /// looked up from the first chunk that maps to this block_offset.
    pub async fn ensure_block_loaded(&self, block_offset: u64) -> io::Result<()> {
        // Find any chunk record that belongs to this block to get compressed_size and crc32.
        let (compressed_size, expected_crc) = self
            .manifest
            .chunk_table
            .iter()
            .find(|c| c.offset == block_offset)
            .map(|c| (c.compressed_size as usize, c.crc32))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("No chunk found for block offset {}", block_offset),
                )
            })?;

        let cell = {
            let mut cache = self.block_cache.lock().await;

            // If already cached, nothing to do
            if let Some(existing) = cache.entries.get(&block_offset)
                && existing.initialized()
            {
                return Ok(());
            }

            // Evict oldest block if cache is full
            #[allow(clippy::collapsible_if)]
            if cache.entries.len() >= self.max_cached_blocks
                && !cache.entries.contains_key(&block_offset)
            {
                if let Some(oldest) = cache.order.first().copied() {
                    cache.entries.remove(&oldest);
                    cache.order.remove(0);
                }
            }

            let cell = cache
                .entries
                .entry(block_offset)
                .or_insert_with(|| Arc::new(OnceCell::new()))
                .clone();

            if !cache.order.contains(&block_offset) {
                cache.order.push(block_offset);
            }

            cell
        }; // Mutex released here — no lock held during I/O.

        let dict_ref = self.dictionary.as_deref();
        let _ = cell
            .get_or_try_init(|| async {
                self.metrics.record_cache_miss();

                let start_time = std::time::Instant::now();
                let buf = self.source.read_at(block_offset, compressed_size).await?;
                let duration = start_time.elapsed().as_millis() as u64;
                self.metrics.record_rtt(duration);

                self.metrics.record_chunk_read(buf.len() as u64);

                let computed_crc = calc_crc32(&buf);
                if computed_crc != expected_crc {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "CRC32 mismatch for block at offset {}: expected 0x{:08X}, got 0x{:08X}",
                            block_offset, expected_crc, computed_crc
                        ),
                    ));
                }

                self.metrics.record_block_decompressed();
                crate::codec::decompress(&buf, dict_ref)
            })
            .await?;

        Ok(())
    }

    /// Fetch and decompress a specific chunk asynchronously.
    ///
    /// Uses a single-flight pattern (OnceCell) to prevent the Thundering Herd
    /// problem: if N tasks request chunks from the same block concurrently,
    /// only the first one performs the HTTP fetch + Zstd decompression.
    /// The remaining N-1 tasks await the same OnceCell future.
    async fn read_chunk(&self, chunk_hash: &[u8; 32]) -> io::Result<Vec<u8>> {
        let idx = *self.chunk_index.get(chunk_hash).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("Chunk not found: {:?}", chunk_hash),
            )
        })?;

        let record = &self.manifest.chunk_table[idx];
        let block_offset = record.offset;
        let compressed_size = record.compressed_size as usize;
        let inner_offset = record.inner_offset as usize;
        let original_size = record.original_size as usize;
        let expected_crc = record.crc32;

        // Single-flight pattern via OnceCell.
        // Acquire lock only briefly to get-or-insert the OnceCell, then drop it.
        let (cell, was_cached) = {
            let mut cache = self.block_cache.lock().await;

            let was_cached = cache
                .entries
                .get(&block_offset)
                .is_some_and(|c| c.initialized());

            // WARN-4 fix: Evict oldest block if cache is full
            #[allow(clippy::collapsible_if)]
            if cache.entries.len() >= self.max_cached_blocks
                && !cache.entries.contains_key(&block_offset)
            {
                if let Some(oldest) = cache.order.first().copied() {
                    cache.entries.remove(&oldest);
                    cache.order.remove(0);
                }
            }

            let cell = cache
                .entries
                .entry(block_offset)
                .or_insert_with(|| Arc::new(OnceCell::new()))
                .clone();

            if !cache.order.contains(&block_offset) {
                cache.order.push(block_offset);
            }

            (cell, was_cached)
        }; // Mutex released here — no lock held during I/O.

        if was_cached {
            self.metrics.record_cache_hit();
        }

        // Only the first caller to reach this point will execute the closure.
        // All other concurrent callers for the same block_offset will await.
        let dict_ref = self.dictionary.as_deref();
        let block_data = cell
            .get_or_try_init(|| async {
                self.metrics.record_cache_miss();

                let start_time = std::time::Instant::now();
                let buf = self.source.read_at(block_offset, compressed_size).await?;
                let duration = start_time.elapsed().as_millis() as u64;
                self.metrics.record_rtt(duration);

                self.metrics.record_chunk_read(buf.len() as u64);

                // Verify CRC32 before decompression
                let computed_crc = calc_crc32(&buf);
                if computed_crc != expected_crc {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "CRC32 mismatch for block at offset {}: expected 0x{:08X}, got 0x{:08X}",
                            block_offset, expected_crc, computed_crc
                        ),
                    ));
                }

                self.metrics.record_block_decompressed();

                // CRIT-1 fix: pass dictionary to decompressor
                crate::codec::decompress(&buf, dict_ref)
            })
            .await?;

        let end = inner_offset + original_size;

        if end > block_data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Chunk inner offset out of bounds: {}..{} > {}",
                    inner_offset,
                    end,
                    block_data.len()
                ),
            ));
        }

        // Clone the specific chunk bytes out of the cached block
        Ok(block_data[inner_offset..end].to_vec())
    }

    /// Read the entire decompressed block at the given offset.
    /// Used by Python bindings for Hot Cache / Metamorphic mode.
    pub async fn read_block_decompressed(&self, block_offset: u64) -> io::Result<Vec<u8>> {
        self.ensure_block_loaded(block_offset).await?;
        let cache = self.block_cache.lock().await;
        if let Some(cell) = cache.entries.get(&block_offset)
            && let Some(data) = cell.get()
        {
            return Ok(data.clone());
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "Block at offset {} was loaded but could not be retrieved",
                block_offset
            ),
        ))
    }
}

/// Prefetch API — available when the reader is wrapped in Arc.
///
/// This allows spawning background tokio tasks that download and decompress
/// blocks ahead of time, enabling GPU double-buffering (process block N
/// while block N+1 is downloading).
#[cfg(not(target_family = "wasm"))]
impl<R: AsyncRandomAccess + 'static> AsyncBetaReader<R> {
    /// Schedule background prefetch of blocks that will likely be needed soon.
    ///
    /// Returns immediately. Blocks are loaded into `block_cache` asynchronously.
    /// Errors during prefetch are silently logged — they are not fatal because
    /// the block will be fetched on-demand when actually needed.
    ///
    /// # Safety
    /// Requires `self` to be behind `Arc` so background tasks can hold a reference.
    pub fn prefetch_blocks(self: &Arc<Self>, block_offsets: &[u64]) {
        for &offset in block_offsets {
            // Best-effort dedup: skip blocks already cached or in-flight.
            // Uses try_lock() because this method is called from sync Python context
            // (blocking_lock / .await would be a Tokio anti-pattern here).
            // If the lock is contended we simply skip this offset — it will be
            // fetched on-demand later if needed.

            // 1. Check block_cache — skip if already decompressed
            if let Ok(cache) = self.block_cache.try_lock()
                && let Some(cell) = cache.entries.get(&offset)
                && cell.initialized()
            {
                continue;
            }

            // 2. Check in_flight — skip if already being fetched
            if let Ok(mut flight) = self.in_flight.try_lock() {
                if !flight.insert(offset) {
                    // offset was already in the set → another task is fetching it
                    continue;
                }
            } else {
                // Lock contended — skip this offset (best-effort)
                continue;
            }

            let reader = Arc::clone(self);
            tokio::spawn(async move {
                // Errors are intentionally swallowed — prefetch is best-effort.
                // If the block fails to load here, it will be retried on-demand
                // in read_chunk() when the data is actually needed.
                let _ = reader.ensure_block_loaded(offset).await;
                // Remove from in_flight set (async context — .lock().await is fine)
                reader.in_flight.lock().await.remove(&offset);
            });
        }
    }
}

#[cfg(target_family = "wasm")]
impl<R: AsyncRandomAccess + 'static> AsyncBetaReader<R> {
    /// No-op prefetch on WebAssembly due to single-threaded runtime.
    pub fn prefetch_blocks(self: &Arc<Self>, _block_offsets: &[u64]) {}
}
