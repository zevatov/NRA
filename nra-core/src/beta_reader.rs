//! NRA BETA Reader: Reconstructs files from deduplicated solid-compressed chunks.

use crate::checksum::calc_crc32;
use crate::codec;
use crate::format::{HEADER_SIZE, NraHeader};
use crate::manifest::BetaManifest;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;
use memmap2::Mmap;
use crate::crypto;
use crate::metrics::{Metrics, MetricsSnapshot};
use crate::shm_cache::ShmBlockCache;

struct CacheInner {
    block_cache: HashMap<u64, Arc<Vec<u8>>>,
    block_cache_order: Vec<u64>,
}

struct PrefetchInner {
    schedule: Vec<String>,
    current_idx: usize,
    prefetching_offsets: HashSet<u64>,
}

pub struct BetaReader {
    mmap: Mmap,
    #[allow(dead_code)]
    header: NraHeader,
    manifest: BetaManifest,
    /// Fast lookup: chunk hash → index into chunk_table
    chunk_index: HashMap<[u8; 32], usize>,
    /// Fast lookup: file_id → index into files
    file_index: HashMap<String, usize>,
    /// Bounded cache of decompressed blocks: block_offset → decompressed data.
    /// Limited to MAX_CACHED_BLOCKS entries to prevent OOM on large archives.
    cache: std::sync::Mutex<CacheInner>,
    decryption_key: std::sync::RwLock<Option<[u8; 32]>>,
    metrics: Metrics,
    dictionary: Option<Vec<u8>>,
    /// Cached file IDs for zero-alloc access
    file_id_cache: Vec<String>,
    prefetch: std::sync::Mutex<PrefetchInner>,
    prefetch_lookahead: std::sync::atomic::AtomicUsize,
    shm_cache: Option<Arc<ShmBlockCache>>,
}

/// Maximum number of decompressed blocks to keep in cache.
/// At 4 MB per block, 64 entries ≈ 256 MB max cache footprint.
const MAX_CACHED_BLOCKS: usize = 64;

impl BetaReader {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut file = File::open(path.as_ref())?;

        let mut header_buf = [0u8; HEADER_SIZE];
        file.read_exact(&mut header_buf)?;
        let header = NraHeader::from_bytes(&header_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let mut manifest_buf = vec![0u8; header.manifest_size as usize];
        file.seek(SeekFrom::Start(header.manifest_offset))?;
        file.read_exact(&mut manifest_buf)?;

        let manifest = BetaManifest::deserialize(&manifest_buf)?;

        let chunk_index: HashMap<[u8; 32], usize> = manifest
            .chunk_table
            .iter()
            .enumerate()
            .map(|(i, c)| (c.hash, i))
            .collect();

        let mmap = unsafe { Mmap::map(&file)? };

        #[cfg(target_family = "unix")]
        {
            unsafe {
                let ptr = mmap.as_ptr() as *mut libc::c_void;
                let len = mmap.len();
                libc::madvise(ptr, len, libc::MADV_SEQUENTIAL);
                #[cfg(target_os = "linux")]
                {
                    libc::madvise(ptr, len, libc::MADV_HUGEPAGE);
                }
            }
        }

        let dictionary = if let Some(dict_b64) = &manifest.dictionary {
            use base64::{Engine as _, engine::general_purpose::STANDARD};
            Some(STANDARD.decode(dict_b64).map_err(|e| {
                io::Error::new(io::ErrorKind::InvalidData, format!("Failed to decode dictionary: {}", e))
            })?)
        } else {
            None
        };

        let file_id_cache: Vec<String> = manifest.files.iter().map(|f| f.id.clone()).collect();
        let file_index: HashMap<String, usize> = manifest
            .files
            .iter()
            .enumerate()
            .map(|(i, f)| (f.id.clone(), i))
            .collect();

        // Sanity check: manifest summary must match actual file count
        if manifest.summary.total_files != manifest.files.len() as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Manifest integrity error: summary claims {} files, but manifest contains {} file records",
                    manifest.summary.total_files, manifest.files.len()
                ),
            ));
        }

        let path_buf = std::fs::canonicalize(path.as_ref())
            .unwrap_or_else(|_| path.as_ref().to_path_buf());
        let path_str = path_buf.to_string_lossy();
        let hash_str = blake3::hash(path_str.as_bytes()).to_hex();
        let shm_name = format!("nra_shm_{}", hash_str);

        let use_shm = std::env::var("NRA_SHM_CACHE")
            .map(|v| v != "false" && v != "0")
            .unwrap_or(true);

        let shm_cache = if use_shm {
            match ShmBlockCache::open(&shm_name) {
                Ok(cache) => Some(Arc::new(cache)),
                Err(e) => {
                    eprintln!("⚠️ Warning: Failed to open Shared Memory Block Cache: {}. Falling back to process-local cache.", e);
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            mmap,
            header,
            manifest,
            chunk_index,
            file_index,
            cache: std::sync::Mutex::new(CacheInner {
                block_cache: HashMap::new(),
                block_cache_order: Vec::new(),
            }),
            decryption_key: std::sync::RwLock::new(crypto::key_from_env()?),
            metrics: Metrics::new(),
            dictionary,
            file_id_cache,
            prefetch: std::sync::Mutex::new(PrefetchInner {
                schedule: Vec::new(),
                current_idx: 0,
                prefetching_offsets: HashSet::new(),
            }),
            prefetch_lookahead: std::sync::atomic::AtomicUsize::new(16),
            shm_cache,
        })
    }

    pub fn set_decryption_key(&self, key: [u8; 32]) {
        *self.decryption_key.write().unwrap() = Some(key);
    }

    pub fn metrics_snapshot(&self) -> MetricsSnapshot {
        self.metrics.snapshot()
    }

    pub fn manifest(&self) -> &BetaManifest {
        &self.manifest
    }

    /// Returns cached list of file IDs (zero-alloc on repeated calls).
    pub fn file_ids(&self) -> &[String] {
        &self.file_id_cache
    }

    pub fn file_size(&self, id: &str) -> Option<u64> {
        self.file_index.get(id).map(|&idx| self.manifest.files[idx].original_size)
    }

    /// Read and reconstruct a file from its chunk recipe.
    #[must_use = "The read data should be used"]
    pub fn read_file(&self, file_id: &str) -> io::Result<Vec<u8>> {
        // Update current schedule index if the file_id is part of the schedule
        {
            let mut prefetch = self.prefetch.lock().unwrap();
            if !prefetch.schedule.is_empty() {
                if prefetch.current_idx < prefetch.schedule.len()
                    && prefetch.schedule[prefetch.current_idx] == file_id
                {
                    prefetch.current_idx += 1;
                    self.advise_next_lookahead_locked(&prefetch);
                } else if let Some(pos) = prefetch.schedule.iter().position(|x| x == file_id) {
                    // If it's a random jump, align the schedule index to it
                    prefetch.current_idx = pos + 1;
                    self.advise_next_lookahead_locked(&prefetch);
                }
            }
        }

        let idx = *self.file_index.get(file_id).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "File not found in BETA manifest")
        })?;
        let file_record = &self.manifest.files[idx];

        let expected_size = file_record.original_size as usize;
        let mut result = Vec::with_capacity(expected_size);

        for hash in &file_record.chunks {
            let chunk_data = self.read_chunk(hash)?;
            result.extend_from_slice(&chunk_data);
        }

        if result.len() != expected_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Reconstructed size mismatch for '{}': expected {}, got {}",
                    file_id, expected_size, result.len()
                ),
            ));
        }

        self.metrics.record_file_read();
        Ok(result)
    }

    /// Given a list of upcoming file_ids, return unique block offsets to prefetch.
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

    /// Ensure a block at the given offset is loaded and decompressed in the cache.
    pub fn ensure_block_loaded(&self, block_offset: u64) -> io::Result<()> {
        {
            let cache = self.cache.lock().unwrap();
            if cache.block_cache.contains_key(&block_offset) {
                return Ok(());
            }
        }
        if let Some(ref shm) = self.shm_cache {
            if shm.contains(block_offset) {
                return Ok(());
            }
        }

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

        // Fetch the whole block from memory map
        let end_offset = block_offset as usize + compressed_size;
        if end_offset > self.mmap.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Block read past end of file",
            ));
        }
        let buf = &self.mmap[block_offset as usize..end_offset];

        // Verify CRC32
        let computed_crc = calc_crc32(buf);
        if computed_crc != expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "CRC32 mismatch for block at offset {}: expected 0x{:08X}, got 0x{:08X}",
                    block_offset, expected_crc, computed_crc
                ),
            ));
        }

        // Decrypt if necessary, otherwise use the raw mmap slice directly
        let key_opt = *self.decryption_key.read().unwrap();
        let decompression_input: std::borrow::Cow<[u8]> = if self.manifest.summary.encrypted {
            let key = key_opt.ok_or_else(|| {
                io::Error::new(io::ErrorKind::PermissionDenied, "Archive is encrypted, but no key provided")
            })?;
            std::borrow::Cow::Owned(crypto::decrypt_block(buf, &key)?)
        } else {
            std::borrow::Cow::Borrowed(buf)
        };

        let decompressed = codec::decompress(
            &decompression_input,
            self.dictionary.as_deref()
        )?;

        if let Some(ref shm) = self.shm_cache {
            shm.write_block(block_offset, &decompressed);
        } else {
            let mut cache = self.cache.lock().unwrap();
            // Evict oldest block if cache is full
            if cache.block_cache.len() >= MAX_CACHED_BLOCKS {
                if let Some(oldest_offset) = cache.block_cache_order.first().copied() {
                    cache.block_cache.remove(&oldest_offset);
                    cache.block_cache_order.remove(0);
                }
            }

            cache.block_cache_order.push(block_offset);
            cache.block_cache.insert(block_offset, Arc::new(decompressed));
        }

        Ok(())
    }

    /// Read a single chunk by its hash, using block cache for solid blocks.
    fn read_chunk(&self, hash: &[u8; 32]) -> io::Result<Vec<u8>> {
        let idx = *self
            .chunk_index
            .get(hash)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("Chunk not found: {}", crate::dedup::hash_to_hex(hash)),
                )
            })?;

        let record = &self.manifest.chunk_table[idx];
        let block_offset = record.offset;
        let inner_offset = record.inner_offset as usize;
        let original_size = record.original_size as usize;

        let shm = self.shm_cache.clone();
        if let Some(shm) = shm {
            if let Some(chunk_data) = shm.read_block_chunk(block_offset, inner_offset, original_size) {
                self.metrics.record_cache_hit();
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(chunk_data);
            }
            self.metrics.record_cache_miss();
            self.ensure_block_loaded(block_offset)?;
            if let Some(chunk_data) = shm.read_block_chunk(block_offset, inner_offset, original_size) {
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(chunk_data);
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Failed to read chunk from shared memory cache after loading",
            ));
        }

        let cached_block = {
            let cache = self.cache.lock().unwrap();
            cache.block_cache.get(&block_offset).cloned()
        };

        let block_data = if let Some(block) = cached_block {
            self.metrics.record_cache_hit();
            block
        } else {
            self.metrics.record_cache_miss();
            self.ensure_block_loaded(block_offset)?;
            let cache = self.cache.lock().unwrap();
            cache.block_cache.get(&block_offset).cloned().ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "Block missing from cache after loading")
            })?
        };

        let end = inner_offset + original_size;
        if end > block_data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Chunk inner offset out of bounds: {}..{} > {}", inner_offset, end, block_data.len()),
            ));
        }

        self.metrics.record_chunk_read(original_size as u64);
        Ok(block_data[inner_offset..end].to_vec())
    }

    /// Read a single chunk by its hash directly into the output slice.
    fn read_chunk_into(&self, hash: &[u8; 32], out: &mut [u8]) -> io::Result<usize> {
        let idx = *self
            .chunk_index
            .get(hash)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("Chunk not found: {}", crate::dedup::hash_to_hex(hash)),
                )
            })?;

        let record = &self.manifest.chunk_table[idx];
        let block_offset = record.offset;
        let inner_offset = record.inner_offset as usize;
        let original_size = record.original_size as usize;

        if out.len() < original_size {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Output buffer too small for chunk"));
        }

        let shm = self.shm_cache.clone();
        if let Some(shm) = shm {
            if shm.read_block_chunk_into(block_offset, inner_offset, original_size, &mut out[..original_size]) {
                self.metrics.record_cache_hit();
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(original_size);
            }
            self.metrics.record_cache_miss();
            self.ensure_block_loaded(block_offset)?;
            if shm.read_block_chunk_into(block_offset, inner_offset, original_size, &mut out[..original_size]) {
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(original_size);
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Failed to read chunk from shared memory cache after loading",
            ));
        }

        let cached_block = {
            let cache = self.cache.lock().unwrap();
            cache.block_cache.get(&block_offset).cloned()
        };

        let block_data = if let Some(block) = cached_block {
            self.metrics.record_cache_hit();
            block
        } else {
            self.metrics.record_cache_miss();
            self.ensure_block_loaded(block_offset)?;
            let cache = self.cache.lock().unwrap();
            cache.block_cache.get(&block_offset).cloned().ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "Block missing from cache after loading")
            })?
        };

        let end = inner_offset + original_size;
        if end > block_data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Chunk inner offset out of bounds: {}..{} > {}", inner_offset, end, block_data.len()),
            ));
        }

        out[..original_size].copy_from_slice(&block_data[inner_offset..end]);
        self.metrics.record_chunk_read(original_size as u64);
        Ok(original_size)
    }

    /// Read and reconstruct a file from its chunk recipe directly into the output slice.
    pub fn read_file_into(&self, file_id: &str, out: &mut [u8]) -> io::Result<usize> {
        // Update current schedule index if the file_id is part of the schedule
        {
            let mut prefetch = self.prefetch.lock().unwrap();
            if !prefetch.schedule.is_empty() {
                if prefetch.current_idx < prefetch.schedule.len()
                    && prefetch.schedule[prefetch.current_idx] == file_id
                {
                    prefetch.current_idx += 1;
                    self.advise_next_lookahead_locked(&prefetch);
                } else if let Some(pos) = prefetch.schedule.iter().position(|x| x == file_id) {
                    prefetch.current_idx = pos + 1;
                    self.advise_next_lookahead_locked(&prefetch);
                }
            }
        }

        let idx = *self.file_index.get(file_id).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "File not found in BETA manifest")
        })?;
        let file_record = &self.manifest.files[idx];

        let expected_size = file_record.original_size as usize;
        if out.len() < expected_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Output buffer too small: expected {}, got {}", expected_size, out.len()),
            ));
        }

        let mut offset = 0;
        for hash in &file_record.chunks {
            let chunk_idx = *self.chunk_index.get(hash).ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "Chunk index lookup failed")
            })?;
            let chunk_size = self.manifest.chunk_table[chunk_idx].original_size as usize;
            self.read_chunk_into(hash, &mut out[offset..offset + chunk_size])?;
            offset += chunk_size;
        }

        self.metrics.record_file_read();
        Ok(expected_size)
    }

    /// Prefetch blocks for upcoming file IDs.
    pub fn prefetch_schedule(&self, upcoming_file_ids: &[&str]) {
        let offsets = self.next_block_offsets(upcoming_file_ids, upcoming_file_ids.len());
        for offset in offsets {
            let _ = self.ensure_block_loaded(offset);
        }
    }

    pub fn set_prefetch_schedule(&self, schedule: Vec<String>) {
        {
            let mut prefetch = self.prefetch.lock().unwrap();
            prefetch.schedule = schedule;
            prefetch.current_idx = 0;
            prefetch.prefetching_offsets.clear();
            self.advise_next_lookahead_locked(&prefetch);
        }
    }

    pub fn set_prefetch_lookahead(&self, lookahead: usize) {
        self.prefetch_lookahead.store(lookahead, std::sync::atomic::Ordering::Relaxed);
    }

    /// Returns the next block offset to prefetch, if any, within the lookahead window.
    pub fn next_prefetch_offset(&self) -> Option<u64> {
        let mut prefetch = self.prefetch.lock().unwrap();
        let start = prefetch.current_idx;
        let lookahead = self.prefetch_lookahead.load(std::sync::atomic::Ordering::Relaxed);
        let end = std::cmp::min(start + lookahead, prefetch.schedule.len());
        
        for idx in start..end {
            let file_id = &prefetch.schedule[idx];
            if let Some(&idx) = self.file_index.get(file_id) {
                let file_record = &self.manifest.files[idx];
                for chunk_hash in &file_record.chunks {
                    if let Some(&idx) = self.chunk_index.get(chunk_hash) {
                        let offset = self.manifest.chunk_table[idx].offset;
                        let is_cached = if let Some(ref shm) = self.shm_cache {
                            shm.contains(offset)
                        } else {
                            let cache = self.cache.lock().unwrap();
                            cache.block_cache.contains_key(&offset)
                        };
                        if !is_cached && !prefetch.prefetching_offsets.contains(&offset) {
                            prefetch.prefetching_offsets.insert(offset);
                            return Some(offset);
                        }
                    }
                }
            }
        }
        None
    }

    pub fn cancel_prefetch(&self, offset: u64) {
        let mut prefetch = self.prefetch.lock().unwrap();
        prefetch.prefetching_offsets.remove(&offset);
    }

    pub fn get_block_info_and_compressed_data(&self, block_offset: u64) -> io::Result<(Vec<u8>, u32, bool)> {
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

        let end_offset = block_offset as usize + compressed_size;
        if end_offset > self.mmap.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Block read past end of file",
            ));
        }
        let buf = &self.mmap[block_offset as usize..end_offset];
        Ok((buf.to_vec(), expected_crc, self.manifest.summary.encrypted))
    }

    pub fn get_decryption_key_and_dict(&self) -> (Option<[u8; 32]>, Option<Vec<u8>>) {
        (*self.decryption_key.read().unwrap(), self.dictionary.clone())
    }

    pub fn decompress_block_data(
        compressed: &[u8],
        expected_crc: u32,
        encrypted: bool,
        key: Option<[u8; 32]>,
        dict: Option<&[u8]>,
    ) -> io::Result<Vec<u8>> {
        // Verify CRC32
        let computed_crc = calc_crc32(compressed);
        if computed_crc != expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "CRC32 mismatch for block: expected 0x{:08X}, got 0x{:08X}",
                    expected_crc, computed_crc
                ),
            ));
        }

        // Decrypt if necessary
        let decompression_input: std::borrow::Cow<[u8]> = if encrypted {
            let k = key.ok_or_else(|| {
                io::Error::new(io::ErrorKind::PermissionDenied, "Archive is encrypted, but no key provided")
            })?;
            std::borrow::Cow::Owned(crypto::decrypt_block(compressed, &k)?)
        } else {
            std::borrow::Cow::Borrowed(compressed)
        };

        let decompressed = codec::decompress(
            &decompression_input,
            dict
        )?;

        Ok(decompressed)
    }

    pub fn insert_prefetched_block(&self, offset: u64, decompressed: Vec<u8>) {
        {
            let mut prefetch = self.prefetch.lock().unwrap();
            prefetch.prefetching_offsets.remove(&offset);
        }
        
        if let Some(ref shm) = self.shm_cache {
            shm.write_block(offset, &decompressed);
        } else {
            let mut cache = self.cache.lock().unwrap();
            // Evict oldest block if cache is full
            if cache.block_cache.len() >= MAX_CACHED_BLOCKS {
                if let Some(oldest_offset) = cache.block_cache_order.first().copied() {
                    cache.block_cache.remove(&oldest_offset);
                    cache.block_cache_order.remove(0);
                }
            }

            cache.block_cache_order.push(offset);
            cache.block_cache.insert(offset, Arc::new(decompressed));
        }
    }

    fn advise_willneed(&self, offset: u64, size: usize) {
        #[cfg(target_family = "unix")]
        {
            let end = offset as usize + size;
            if end <= self.mmap.len() {
                unsafe {
                    let page_size = libc::sysconf(libc::_SC_PAGESIZE) as usize;
                    if page_size > 0 {
                        let aligned_offset = (offset as usize / page_size) * page_size;
                        let aligned_ptr = self.mmap.as_ptr().add(aligned_offset) as *mut libc::c_void;
                        let aligned_size = ((offset as usize + size - aligned_offset + page_size - 1) / page_size) * page_size;
                        libc::madvise(aligned_ptr, aligned_size, libc::MADV_WILLNEED);
                    }
                }
            }
        }
    }

    fn advise_next_lookahead_locked(&self, prefetch: &PrefetchInner) {
        if prefetch.schedule.is_empty() {
            return;
        }
        let start = prefetch.current_idx;
        let lookahead = self.prefetch_lookahead.load(std::sync::atomic::Ordering::Relaxed);
        let end = std::cmp::min(start + lookahead, prefetch.schedule.len());
        let schedule_refs: Vec<&str> = prefetch.schedule[start..end].iter().map(|s| s.as_str()).collect();
        let upcoming_offsets = self.next_block_offsets(&schedule_refs, lookahead);
        for offset in upcoming_offsets {
            if let Some(c) = self.manifest.chunk_table.iter().find(|c| c.offset == offset) {
                let size = c.compressed_size as usize;
                self.advise_willneed(offset, size);
            }
        }
    }

    fn advise_next_lookahead(&self) {
        let prefetch = self.prefetch.lock().unwrap();
        self.advise_next_lookahead_locked(&prefetch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::beta_writer::BetaWriter;

    #[test]
    fn beta_roundtrip() {
        let dir = std::env::temp_dir().join("nra_beta_roundtrip.nra");

        let mut writer = BetaWriter::new();
        writer.set_name("Beta Test Archive");
        writer.add_file("hello.txt", b"Hello, NRA BETA! This is a dedup test.");
        writer.add_file("data.bin", &[0xDE, 0xAD, 0xBE, 0xEF].repeat(2048));
        writer.save(&dir).unwrap();

        let mut reader = BetaReader::open(&dir).unwrap();
        assert_eq!(reader.manifest().summary.total_files, 2);

        let hello = reader.read_file("hello.txt").unwrap();
        assert_eq!(&hello, b"Hello, NRA BETA! This is a dedup test.");

        let data = reader.read_file("data.bin").unwrap();
        assert_eq!(data, [0xDE, 0xAD, 0xBE, 0xEF].repeat(2048));

        std::fs::remove_file(&dir).ok();
    }

    #[test]
    fn beta_dedup_identical_files() {
        let dir = std::env::temp_dir().join("nra_beta_dedup.nra");

        let data = vec![0x42u8; 65536]; // 64 KB

        let mut writer = BetaWriter::new();
        for i in 0..10 {
            writer.add_file(&format!("copy_{}.bin", i), &data);
        }
        writer.print_stats();
        writer.save(&dir).unwrap();

        let archive_size = std::fs::metadata(&dir).unwrap().len();
        let raw_size = 10 * 65536;
        eprintln!("Archive: {} bytes, Raw: {} bytes, Ratio: {:.1}x",
            archive_size, raw_size, raw_size as f64 / archive_size as f64);
        assert!(archive_size < raw_size / 5, "Dedup should reduce size significantly");

        let mut reader = BetaReader::open(&dir).unwrap();
        for i in 0..10 {
            let result = reader.read_file(&format!("copy_{}.bin", i)).unwrap();
            assert_eq!(result, data);
        }

        std::fs::remove_file(&dir).ok();
    }
    
    #[test]
    fn crypto_roundtrip_beta() {
        let dir = std::env::temp_dir().join("nra_beta_crypto.nra");
        let key = [0x42u8; 32];

        let mut writer = BetaWriter::new();
        writer.set_encryption_key(key);
        writer.add_file("secret.txt", b"Top secret data");
        writer.save(&dir).unwrap();

        let mut reader = BetaReader::open(&dir).unwrap();
        reader.set_decryption_key(key);
        let data = reader.read_file("secret.txt").unwrap();
        assert_eq!(&data, b"Top secret data");
        
        std::fs::remove_file(&dir).ok();
    }

    #[test]
    fn wrong_key_fails_beta() {
        let dir = std::env::temp_dir().join("nra_beta_wrong_key.nra");
        let key = [0x42u8; 32];
        let wrong_key = [0x00u8; 32];

        let mut writer = BetaWriter::new();
        writer.set_encryption_key(key);
        writer.add_file("secret.txt", b"Top secret data");
        writer.save(&dir).unwrap();

        let mut reader = BetaReader::open(&dir).unwrap();
        reader.set_decryption_key(wrong_key);
        let result = reader.read_file("secret.txt");
        assert!(result.is_err());
        
        std::fs::remove_file(&dir).ok();
    }

    #[test]
    fn pack_beta_lz4_roundtrip() {
        let dir = std::env::temp_dir().join("nra_beta_lz4.nra");

        let mut writer = BetaWriter::new();
        writer.set_codec(crate::codec::Codec::Lz4);
        writer.add_file("fast.txt", b"LZ4 goes brrrrrr");
        writer.save(&dir).unwrap();

        let mut reader = BetaReader::open(&dir).unwrap();
        let data = reader.read_file("fast.txt").unwrap();
        assert_eq!(&data, b"LZ4 goes brrrrrr");
        
        std::fs::remove_file(&dir).ok();
    }

    #[test]
    fn beta_many_small_files() {
        let dir = std::env::temp_dir().join("nra_beta_small.nra");

        let mut writer = BetaWriter::new();
        // 100 JSON files with common schema — should compress extremely well in solid blocks
        for i in 0..100 {
            let json = format!(
                r#"{{"id":{},"label":"class_{}","score":0.{:04},"metadata":{{"width":224,"height":224,"format":"JPEG"}}}}"#,
                i, i % 10, i * 7
            );
            writer.add_file(&format!("meta_{:04}.json", i), json.as_bytes());
        }
        writer.save(&dir).unwrap();

        let mut reader = BetaReader::open(&dir).unwrap();
        assert_eq!(reader.manifest().summary.total_files, 100);

        // Verify first and last file
        let first = reader.read_file("meta_0000.json").unwrap();
        assert!(String::from_utf8_lossy(&first).contains(r#""id":0"#));

        let last = reader.read_file("meta_0099.json").unwrap();
        assert!(String::from_utf8_lossy(&last).contains(r#""id":99"#));

        std::fs::remove_file(&dir).ok();
    }

    #[test]
    fn dictionary_roundtrip() {
        let dir = std::env::temp_dir().join("nra_beta_dictionary.nra");

        let mut writer = BetaWriter::new();
        // Add a bunch of small, highly repetitive JSON files
        for i in 0..200 {
            let json = format!(
                r#"{{"id":{},"label":"class_{}","score":0.{:04},"metadata":{{"width":224,"height":224,"format":"JPEG"}}}}"#,
                i, i % 10, i * 7
            );
            writer.add_file(&format!("meta_{:04}.json", i), json.as_bytes());
        }

        // Train dictionary
        writer.train_dictionary(110 * 1024).unwrap();
        writer.save(&dir).unwrap();

        let mut reader = BetaReader::open(&dir).unwrap();
        assert!(reader.manifest().dictionary.is_some());

        // Verify decompression still works with the dictionary
        let first = reader.read_file("meta_0000.json").unwrap();
        assert!(String::from_utf8_lossy(&first).contains(r#""id":0"#));

        std::fs::remove_file(&dir).ok();
    }

    #[test]
    fn test_beta_large_manifest_zstd_compression() {
        let dir = std::env::temp_dir().join("nra_beta_large_manifest_zstd.nra");

        let mut writer = BetaWriter::new();
        writer.set_name("Beta Zstd Test");

        // Add 100 files with long names to make manifest large enough for Zstd compression
        for i in 0..100 {
            let id = format!("this_is_a_very_long_file_path_for_testing_manifest_compression_beta_format_{:04}.bin", i);
            writer.add_file(&id, format!("Data contents for block {}", i).as_bytes());
        }

        writer.save(&dir).unwrap();

        // Read back and check that the magic bytes on disk (after the 32-byte header) are NRA\x02
        let mut file = std::fs::File::open(&dir).unwrap();
        let mut magic = [0u8; 4];
        file.seek(std::io::SeekFrom::Start(32)).unwrap();
        file.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, b"NRA\x02", "Large Beta manifest must be compressed using Zstd (NRA\\x02)");

        // Verify with BetaReader
        let mut reader = BetaReader::open(&dir).unwrap();
        assert_eq!(reader.manifest().summary.total_files, 100);
        for i in 0..100 {
            let id = format!("this_is_a_very_long_file_path_for_testing_manifest_compression_beta_format_{:04}.bin", i);
            let content = reader.read_file(&id).unwrap();
            assert_eq!(content, format!("Data contents for block {}", i).as_bytes());
        }

        std::fs::remove_file(&dir).ok();
    }

    #[test]
    fn test_prefetch_schedule_local() {
        let dir = std::env::temp_dir().join("nra_beta_prefetch_test.nra");

        let mut writer = BetaWriter::new();
        writer.set_name("Beta Prefetch Test");

        // Add 10 files
        for i in 0..10 {
            writer.add_file(&format!("file_{}.bin", i), format!("Content of file {}", i).as_bytes());
        }
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();
        
        // Before prefetching, block cache should be empty
        assert_eq!(reader.cache.lock().unwrap().block_cache.len(), 0);

        // Prefetch files 2, 5, 8
        let upcoming = vec!["file_2.bin", "file_5.bin", "file_8.bin"];
        reader.prefetch_schedule(&upcoming);

        // After prefetching, some blocks should be in the cache
        assert!(reader.cache.lock().unwrap().block_cache.len() > 0, "Block cache should have prefetched blocks loaded");

        // Verify we can read files normally (hits cache)
        let content_2 = reader.read_file("file_2.bin").unwrap();
        assert_eq!(content_2, b"Content of file 2");

        std::fs::remove_file(&dir).ok();
    }

    #[test]
    fn test_beta_and_stream_block_alignment() {
        use crate::stream_writer::StreamBetaWriter;
        use std::io::Cursor;

        // 1. Test BetaWriter block alignment
        {
            let dir = std::env::temp_dir().join("nra_beta_alignment.nra");
            let mut writer = BetaWriter::new();
            writer.add_file("f1.bin", &[0x11; 1000]);
            // Force a new block by adding enough data or different files (since BetaWriter packs chunks)
            // Wait, to force different blocks in BetaWriter we can let it pack multiple blocks
            // or just write a large amount of unique data.
            // Let's add 3 files of size > 4MB to get multiple solid blocks.
            writer.add_file("large1.bin", &vec![0xAA; 5 * 1024 * 1024]);
            writer.add_file("large2.bin", &vec![0xBB; 5 * 1024 * 1024]);
            writer.save(&dir).unwrap();

            let reader = BetaReader::open(&dir).unwrap();
            for chunk in &reader.manifest().chunk_table {
                assert_eq!(chunk.offset % 4096, 0, "BetaWriter chunk offset must be aligned to 4096: {}", chunk.offset);
            }
            std::fs::remove_file(&dir).ok();
        }

        // 2. Test StreamBetaWriter block alignment
        {
            let mut buf = Cursor::new(Vec::new());
            {
                let mut sw = StreamBetaWriter::new(&mut buf).unwrap();
                sw.add_file("f1.bin", &[0x11; 1000]).unwrap();
                // Force flush by adding a large file (> 4MB)
                sw.add_file("large.bin", &vec![0x22; 5 * 1024 * 1024]).unwrap();
                sw.add_file("f2.bin", &[0x33; 1000]).unwrap();
                sw.finalize().unwrap();
            }

            let dir = std::env::temp_dir().join("nra_stream_alignment.nra");
            std::fs::write(&dir, buf.into_inner()).unwrap();

            let reader = BetaReader::open(&dir).unwrap();
            for chunk in &reader.manifest().chunk_table {
                assert_eq!(chunk.offset % 4096, 0, "StreamBetaWriter chunk offset must be aligned to 4096: {}", chunk.offset);
            }
            std::fs::remove_file(&dir).ok();
        }
    }
}
