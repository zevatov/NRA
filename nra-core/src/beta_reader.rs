//! NRA BETA Reader: Reconstructs files from deduplicated solid-compressed chunks.

use crate::checksum::calc_crc32;
use crate::codec;
use crate::crypto;
use crate::format::{HEADER_SIZE, NraHeader};
use crate::limits::{
    self, MAX_COMPRESSED_BLOCK, MAX_FILE_ORIGINAL, MAX_MANIFEST_BYTES, MAX_PATH,
    MAX_UNCOMPRESSED_BLOCK, MAX_VARINT_DATA, MAX_VARINT_LANDMARKS,
};
use crate::manifest::BetaManifest;
use crate::metrics::{Metrics, MetricsSnapshot};
use crate::shm_cache::ShmBlockCache;
use memmap2::Mmap;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

#[inline(always)]
pub fn prefetch_data_l1(ptr: *const u8) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    unsafe {
        std::arch::asm!("prefetcht0 [{}]", in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{}]", in(reg) ptr, options(nostack, readonly, preserves_flags));
    }
}

struct CacheInner {
    block_cache: HashMap<u64, Arc<Vec<u8>>>,
    block_cache_order: Vec<u64>,
}

struct PrefetchInner {
    schedule: Vec<String>,
    current_idx: usize,
    prefetching_offsets: HashSet<u64>,
}

struct VectoredRequestHelper {
    offset: u64,
    size: usize,
}

struct RiemannianSemanticPrefetcher {
    transitions: HashMap<u64, HashMap<u64, usize>>,
    last_block: Option<u64>,
    last_file_id: Option<String>,
    enabled: bool,
}

impl RiemannianSemanticPrefetcher {
    fn new() -> Self {
        Self {
            transitions: HashMap::new(),
            last_block: None,
            last_file_id: None,
            enabled: true,
        }
    }

    fn record_transition(&mut self, current_block: u64, file_id: &str) {
        if !self.enabled {
            return;
        }
        if let Some(prev) = self.last_block
            && prev != current_block
        {
            let entry = self.transitions.entry(prev).or_default();
            let count = entry.entry(current_block).or_insert(0);
            *count += 1;
        }
        self.last_block = Some(current_block);
        self.last_file_id = Some(file_id.to_string());
    }

    fn predict_next(
        &self,
        current_block: u64,
        vector_index: &Option<crate::vector_index::VectorIndex>,
        reader: &BetaReader,
        limit: usize,
    ) -> Vec<u64> {
        if !self.enabled {
            return Vec::new();
        }

        if let Some(idx) = vector_index
            && let Some(last_id) = &self.last_file_id
            && let Some(current_vec) = idx.get_vector(last_id)
        {
            let neighbors = idx.search_poincare(current_vec, limit + 2);
            let mut predicted_blocks = Vec::new();
            for neighbor in neighbors {
                if neighbor.file_id != *last_id
                    && let Some(blk_offset) = reader.get_file_block_offset(&neighbor.file_id)
                    && blk_offset != current_block
                    && !predicted_blocks.contains(&blk_offset)
                {
                    predicted_blocks.push(blk_offset);
                    if predicted_blocks.len() >= limit {
                        break;
                    }
                }
            }
            if !predicted_blocks.is_empty() {
                return predicted_blocks;
            }
        }

        if let Some(next_blocks) = self.transitions.get(&current_block) {
            let mut sorted: Vec<(&u64, &usize)> = next_blocks.iter().collect();
            sorted.sort_by(|a, b| b.1.cmp(a.1));
            sorted.into_iter().take(limit).map(|(&b, _)| b).collect()
        } else {
            Vec::new()
        }
    }
}

pub struct BetaReader {
    pub mmap: Mmap,
    archive_uuid: [u8; 16],
    file: File,
    #[allow(dead_code)]
    header: NraHeader,
    manifest_lazy: std::sync::OnceLock<BetaManifest>,
    pub flat_manifest_bytes: Option<(usize, usize)>,
    /// Fast lookup: chunk hash → index into chunk_table
    chunk_index: HashMap<[u8; 32], usize>,
    /// Fast lookup: file_id → index into files
    file_index: HashMap<String, usize>,
    /// Reverse lookup: chunk hash → file_id string (avoids O(N×M) linear scan)
    chunk_to_file_id: HashMap<[u8; 32], String>,
    /// Bounded cache of decompressed blocks: block_offset → decompressed data.
    /// Limited to MAX_CACHED_BLOCKS entries to prevent OOM on large archives.
    cache: std::sync::Mutex<CacheInner>,
    pub decryption_key: std::sync::RwLock<Option<[u8; 32]>>,
    metrics: Metrics,
    dictionary: Option<Vec<u8>>,
    /// Cached file IDs for zero-alloc access
    file_id_cache: Vec<String>,
    prefetch: std::sync::Mutex<PrefetchInner>,
    prefetch_lookahead: std::sync::atomic::AtomicUsize,
    shm_cache: Option<Arc<ShmBlockCache>>,
    /// Number of DataLoader workers sharing this archive (for advise_dontneed guard)
    num_workers: std::sync::atomic::AtomicUsize,
    prefetch_version: std::sync::atomic::AtomicU64,
    prefetch_thread: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
    ai_prefetcher: std::sync::Mutex<RiemannianSemanticPrefetcher>,
    vector_index: std::sync::RwLock<Option<crate::vector_index::VectorIndex>>,
    #[allow(dead_code)]
    ebpf_prefetcher: std::sync::Mutex<Option<crate::ebpf_prefetcher::EbpfPrefetcher>>,
    io_uring_reader: Option<crate::io_uring_reader::IoUringReader>,
    /// Fast lookup: block_offset -> index in chunk_table
    offset_to_chunk: std::sync::OnceLock<HashMap<u64, usize>>,
}

/// Maximum number of decompressed blocks to keep in cache.
/// At 4 MB per block, 64 entries ≈ 256 MB max cache footprint.
const MAX_CACHED_BLOCKS: usize = 64;

type LastBlockCell = Option<(usize, u64, std::sync::Arc<Vec<u8>>)>;

thread_local! {
    static LAST_BLOCK: std::cell::RefCell<LastBlockCell> = const { std::cell::RefCell::new(None) };
}

impl BetaReader {
    pub fn open_with_options<P: AsRef<Path>>(path: P, use_io_uring: bool) -> io::Result<Self> {
        let mut reader = Self::open(&path)?;
        if use_io_uring {
            reader.io_uring_reader =
                crate::io_uring_reader::IoUringReader::open_with_sqpoll(path, None).ok();
        }
        Ok(reader)
    }

    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut file = File::open(path.as_ref())?;

        let mut header_buf = [0u8; HEADER_SIZE];
        file.read_exact(&mut header_buf)?;
        let header = NraHeader::from_bytes(&header_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let manifest_len =
            limits::checked_len(header.manifest_size, MAX_MANIFEST_BYTES, "manifest_size")?;
        let mut manifest_buf = vec![0u8; manifest_len];
        file.seek(SeekFrom::Start(header.manifest_offset))?;
        file.read_exact(&mut manifest_buf)?;

        let is_flat = manifest_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V3)
            || manifest_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V4)
            || manifest_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V5)
            || manifest_buf.starts_with(crate::varint_manifest::MANIFEST_MAGIC_V6);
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

        let mut uuid_bytes = [0u8; 16];

        let (
            manifest_lazy,
            flat_manifest_bytes,
            chunk_index,
            file_index,
            chunk_to_file_id,
            file_id_cache,
            dictionary,
        ) = if is_flat {
            let is_v6 = manifest_buf.starts_with(crate::varint_manifest::MANIFEST_MAGIC_V6);
            let is_v5 = manifest_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V5);
            let is_v4 = manifest_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V4);
            let mut file_id_cache = Vec::new();

            if is_v6 {
                if manifest_buf.len() >= 44 {
                    uuid_bytes.copy_from_slice(&manifest_buf[28..44]);
                }

                let landmarks_count = limits::read_u32_le(&manifest_buf, 44)? as usize;
                if landmarks_count > MAX_VARINT_LANDMARKS {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Varint landmarks_count exceeds MAX_VARINT_LANDMARKS",
                    ));
                }
                let landmarks_start: usize = 48_usize.div_ceil(64) * 64;
                let landmarks_end = landmarks_start
                    .checked_add(landmarks_count.checked_mul(8).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "Varint landmarks overflow")
                    })?)
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "Varint landmarks overflow")
                    })?;

                if manifest_buf.len() >= landmarks_end.saturating_add(4) {
                    let varint_data_size =
                        limits::read_u32_le(&manifest_buf, landmarks_end)? as usize;
                    if varint_data_size > MAX_VARINT_DATA {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "varint_data_size exceeds MAX_VARINT_DATA",
                        ));
                    }
                    let varint_data_end = landmarks_end
                        .checked_add(4)
                        .and_then(|v| v.checked_add(varint_data_size))
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "Varint data overflow")
                        })?;

                    if manifest_buf.len() >= varint_data_end {
                        let mut current = &manifest_buf[varint_data_end..];
                        while !current.is_empty() {
                            if let Some(null_pos) = current.iter().position(|&b| b == 0) {
                                if let Ok(s) = std::str::from_utf8(&current[..null_pos]) {
                                    if s.len() > MAX_PATH {
                                        return Err(io::Error::new(
                                            io::ErrorKind::InvalidData,
                                            "File id exceeds MAX_PATH",
                                        ));
                                    }
                                    if !s.is_empty() {
                                        file_id_cache.push(s.to_string());
                                    }
                                }
                                current = &current[null_pos + 1..];
                            } else {
                                break;
                            }
                        }
                    }
                }
            } else {
                let header_offset: usize = if is_v5 {
                    8256
                } else if is_v4 {
                    64
                } else {
                    48
                };
                let records_size = limits::read_u32_le(&manifest_buf, 28)? as usize;
                if records_size as u64 > MAX_MANIFEST_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Flat manifest records_size exceeds MAX_MANIFEST_BYTES",
                    ));
                }
                let string_table_start =
                    header_offset.checked_add(records_size).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "Flat manifest records overflow")
                    })?;

                // D6: срез строковой таблицы возможен только внутри буфера манифеста (F000)
                if string_table_start > manifest_buf.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "string table start {string_table_start} beyond manifest length {}",
                            manifest_buf.len()
                        ),
                    ));
                }

                if manifest_buf.len() >= 48 {
                    uuid_bytes.copy_from_slice(&manifest_buf[32..48]);
                }

                let mut current = &manifest_buf[string_table_start..];
                while !current.is_empty() {
                    if let Some(null_pos) = current.iter().position(|&b| b == 0) {
                        if let Ok(s) = std::str::from_utf8(&current[..null_pos]) {
                            if s.len() > MAX_PATH {
                                return Err(io::Error::new(
                                    io::ErrorKind::InvalidData,
                                    "File id exceeds MAX_PATH",
                                ));
                            }
                            if !s.is_empty() {
                                file_id_cache.push(s.to_string());
                            }
                        }
                        current = &current[null_pos + 1..];
                    } else {
                        break;
                    }
                }
            }

            (
                std::sync::OnceLock::new(),
                Some((
                    header.manifest_offset as usize,
                    header.manifest_size as usize,
                )),
                HashMap::new(),
                HashMap::new(),
                HashMap::new(),
                file_id_cache,
                None,
            )
        } else {
            let manifest = BetaManifest::deserialize(&manifest_buf).map_err(|e| {
                let magic_bytes = &manifest_buf[..std::cmp::min(16, manifest_buf.len())];
                let magic_str = format!("{:?}", magic_bytes);
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{} (magic: {}, len: {})", e, magic_str, manifest_buf.len()),
                )
            })?;
            uuid_bytes = manifest.uuid;

            let chunk_index: HashMap<[u8; 32], usize> = manifest
                .chunk_table
                .iter()
                .enumerate()
                .map(|(i, c)| (c.hash, i))
                .collect();

            let file_id_cache: Vec<String> = manifest.files.iter().map(|f| f.id.clone()).collect();
            let file_index: HashMap<String, usize> = manifest
                .files
                .iter()
                .enumerate()
                .map(|(i, f)| (f.id.clone(), i))
                .collect();

            // BUG 24 fix: build reverse lookup chunk_hash → file_id for O(1) access
            let mut chunk_to_file_id: HashMap<[u8; 32], String> = HashMap::new();
            for f in &manifest.files {
                for h in &f.chunks {
                    chunk_to_file_id.entry(*h).or_insert_with(|| f.id.clone());
                }
            }

            // Sanity check: manifest summary must match actual file count
            if manifest.summary.total_files != manifest.files.len() as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Manifest integrity error: summary claims {} files, but manifest contains {} file records",
                        manifest.summary.total_files,
                        manifest.files.len()
                    ),
                ));
            }

            let dictionary = if let Some(dict_b64) = &manifest.dictionary {
                use base64::{Engine as _, engine::general_purpose::STANDARD};
                Some(STANDARD.decode(dict_b64).map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Failed to decode dictionary: {}", e),
                    )
                })?)
            } else {
                None
            };

            let lock = std::sync::OnceLock::new();
            let _ = lock.set(manifest);
            (
                lock,
                None,
                chunk_index,
                file_index,
                chunk_to_file_id,
                file_id_cache,
                dictionary,
            )
        };

        let path_buf =
            std::fs::canonicalize(path.as_ref()).unwrap_or_else(|_| path.as_ref().to_path_buf());
        let path_str = path_buf.to_string_lossy();

        let mut hasher = blake3::Hasher::new();
        hasher.update(path_str.as_bytes());
        hasher.update(&uuid_bytes);
        let hash_str = hasher.finalize().to_hex();

        // macOS limits POSIX shared memory name length to 31 characters (including leading slash).
        // Use prefix "nra_" (4 chars) + first 22 chars of the hex hash.
        let shm_name = format!("nra_{}", &hash_str[..22]);

        let use_shm = crate::shm_cache::env_opt_in();

        let shm_cache = if use_shm {
            match ShmBlockCache::open(&shm_name) {
                Ok(cache) => Some(Arc::new(cache)),
                Err(e) => {
                    eprintln!(
                        "⚠️ Warning: Failed to open Shared Memory Block Cache: {}. Falling back to process-local cache.",
                        e
                    );
                    None
                }
            }
        } else {
            None
        };

        let reader = Self {
            mmap,
            archive_uuid: uuid_bytes,
            file: file.try_clone()?,
            header,
            manifest_lazy,
            flat_manifest_bytes,
            chunk_index,
            file_index,
            chunk_to_file_id,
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
            num_workers: std::sync::atomic::AtomicUsize::new(1),
            prefetch_version: std::sync::atomic::AtomicU64::new(0),
            prefetch_thread: std::sync::Mutex::new(None),
            ai_prefetcher: std::sync::Mutex::new(RiemannianSemanticPrefetcher::new()),
            vector_index: std::sync::RwLock::new(None),
            ebpf_prefetcher: std::sync::Mutex::new(None),
            io_uring_reader: None,
            offset_to_chunk: std::sync::OnceLock::new(),
        };

        #[cfg(all(target_os = "linux", feature = "ebpf"))]
        {
            use std::os::unix::io::AsRawFd;
            let fd = reader.file.as_raw_fd();
            let size = reader.mmap.len() as u64;
            let mut prefetcher = crate::ebpf_prefetcher::EbpfPrefetcher::new();
            let self_ptr = &reader as *const Self as usize;
            if let Ok(_) = prefetcher.start_polling(move |_fd, offset, _len| {
                let reader = unsafe { &*(self_ptr as *const Self) };
                if let Some(current_block) = reader.find_block_offset_for_file_offset(offset) {
                    if let Some(next_block) = reader.get_next_block_offset(current_block) {
                        if let Some(size) = reader.get_block_compressed_size(next_block) {
                            reader.advise_willneed(next_block, size);
                        }
                    }
                }
            }) {
                let _ = prefetcher.register_archive(fd, size);
                *reader.ebpf_prefetcher.lock().unwrap() = Some(prefetcher);
            }
        }

        reader.adjust_lookahead_based_on_ram();
        Ok(reader)
    }

    pub fn set_decryption_key(&self, key: [u8; 32]) {
        *self.decryption_key.write().unwrap() = Some(key);
    }

    pub fn load_semantic_embeddings(&self, index_bytes: &[u8], dimension: usize) -> io::Result<()> {
        let index = crate::vector_index::VectorIndex::deserialize(index_bytes, dimension)?;
        *self.vector_index.write().unwrap() = Some(index);
        Ok(())
    }

    pub fn get_vector_index(&self) -> &std::sync::RwLock<Option<crate::vector_index::VectorIndex>> {
        &self.vector_index
    }

    pub fn metrics_snapshot(&self) -> MetricsSnapshot {
        self.metrics.snapshot()
    }

    /// Fallible access to the parsed manifest; no panic on malformed input (D6).
    pub fn try_manifest(&self) -> io::Result<&BetaManifest> {
        if self.manifest_lazy.get().is_some() {
            return Ok(self.manifest_lazy.get().unwrap());
        }
        let manifest = if let Some((offset, size)) = self.flat_manifest_bytes {
            let end = offset.checked_add(size).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "manifest range overflow")
            })?;
            let buf = self.mmap.get(offset..end).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "manifest range out of bounds")
            })?;
            if buf.starts_with(crate::varint_manifest::MANIFEST_MAGIC_V6) {
                let varint_man = crate::varint_manifest::VarintManifest::deserialize(buf)?;
                varint_man.to_flat_manifest()?.to_beta_manifest()
            } else {
                let flat = crate::manifest::FlatManifest::deserialize(buf)?;
                flat.to_beta_manifest()
            }
        } else {
            // Для legacy v1/v2 манифест уже разобран в open() и лежит в OnceLock
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "manifest was not initialized during open",
            ));
        };
        let _ = self.manifest_lazy.set(manifest);
        self.manifest_lazy
            .get()
            .ok_or_else(|| io::Error::other("manifest init race"))
    }

    pub fn manifest(&self) -> &BetaManifest {
        if self.manifest_lazy.get().is_some() {
            // Инвариант: set() в try_manifest() выше гарантирует наличие значения
            return self.manifest_lazy.get().unwrap();
        }
        let _ = self.try_manifest();
        if let Some(m) = self.manifest_lazy.get() {
            return m;
        }
        // Достижимо только если try_manifest() ошибся на malformed-входе; open()
        // в этом случае уже вернул бы Err, поэтому fallback пустой манифест —
        // безопасная заглушка для совместимости сигнатуры.
        static EMPTY: std::sync::OnceLock<BetaManifest> = std::sync::OnceLock::new();
        EMPTY.get_or_init(BetaManifest::new)
    }

    pub fn archive_uuid(&self) -> [u8; 16] {
        self.archive_uuid
    }

    fn decrypt_aad_for_offset(&self, block_offset: u64) -> Vec<u8> {
        let (crypto_version, encrypted_summary) = {
            let m = self.manifest();
            (m.summary.crypto_version, m.summary.encrypted)
        };
        let flags = if let Some(r) = self.lookup_file_record_by_offset(block_offset) {
            r.flags
        } else {
            let mut flags = 0u32;
            if encrypted_summary {
                flags |= crypto::FLAG_ENCRYPTED;
            }
            if crypto_version >= crypto::CRYPTO_VERSION_AAD_V1 {
                flags |= crypto::FLAG_AAD_V1;
            }
            flags
        };
        if crypto::uses_aad_v1(crypto_version, flags) {
            crypto::build_block_aad(&self.archive_uuid, block_offset).to_vec()
        } else {
            Vec::new()
        }
    }

    fn lookup_file_record_by_offset(
        &self,
        block_offset: u64,
    ) -> Option<crate::manifest::FlatFileRecord> {
        if let Some((offset, size)) = self.flat_manifest_bytes {
            let end = offset.checked_add(size)?;
            let manifest_buf = self.mmap.get(offset..end)?;
            if manifest_buf.starts_with(crate::varint_manifest::MANIFEST_MAGIC_V6) {
                for idx in 0..self.file_id_cache.len() {
                    if let Ok(r) =
                        crate::varint_manifest::VarintManifest::lookup_raw(manifest_buf, idx)
                        && r.block_offset == block_offset
                    {
                        return Some(r);
                    }
                }
                None
            } else if let Ok(flat) = crate::manifest::FlatManifest::deserialize(manifest_buf) {
                flat.records
                    .into_iter()
                    .find(|r| r.block_offset == block_offset)
            } else {
                None
            }
        } else {
            None
        }
    }

    /// Helper to look up block size, crc and encryption status by block offset.
    pub fn get_block_info(&self, block_offset: u64) -> io::Result<(usize, u32, bool)> {
        let manifest = self.manifest();
        if let Some(&idx) = self.offset_to_chunk().get(&block_offset) {
            let c = &manifest.chunk_table[idx];
            let compressed_size =
                limits::checked_len(c.compressed_size, MAX_COMPRESSED_BLOCK, "compressed_size")?;
            let encrypted = manifest.summary.encrypted
                || self
                    .lookup_file_record_by_offset(block_offset)
                    .map(|r| (r.flags & crypto::FLAG_ENCRYPTED) != 0)
                    .unwrap_or(false);
            return Ok((compressed_size, c.crc32, encrypted));
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("No block found at offset {}", block_offset),
        ))
    }

    /// Fast lookup: block_offset -> index in chunk_table
    pub fn offset_to_chunk(&self) -> &HashMap<u64, usize> {
        self.offset_to_chunk.get_or_init(|| {
            self.manifest()
                .chunk_table
                .iter()
                .enumerate()
                .map(|(i, c)| (c.offset, i))
                .collect()
        })
    }

    /// Returns cached list of file IDs (zero-alloc on repeated calls).
    pub fn file_ids(&self) -> &[String] {
        &self.file_id_cache
    }

    /// Returns reference to the trained compression dictionary if present.
    pub fn dictionary(&self) -> Option<&[u8]> {
        self.dictionary.as_deref()
    }

    pub fn file_size(&self, id: &str) -> Option<u64> {
        if let Some((offset, size)) = self.flat_manifest_bytes {
            let manifest_buf = &self.mmap[offset..offset + size];
            if manifest_buf.starts_with(crate::varint_manifest::MANIFEST_MAGIC_V6) {
                if let Ok(idx) = self
                    .file_id_cache
                    .binary_search_by(|probe| probe.as_str().cmp(id))
                {
                    crate::varint_manifest::VarintManifest::lookup_raw(manifest_buf, idx)
                        .ok()
                        .map(|r| r.original_size as u64)
                } else {
                    None
                }
            } else {
                crate::manifest::FlatManifest::lookup_raw(manifest_buf, id)
                    .map(|r| r.original_size as u64)
            }
        } else {
            self.file_index
                .get(id)
                .map(|&idx| self.manifest().files[idx].original_size)
        }
    }

    /// Read and reconstruct a file from its chunk recipe.
    #[must_use = "The read data should be used"]
    pub fn read_file(&self, file_id: &str) -> io::Result<Vec<u8>> {
        self.read_file_inner(file_id)
    }

    #[must_use = "The read data should be used"]
    fn read_file_inner(&self, file_id: &str) -> io::Result<Vec<u8>> {
        // Speculative hardware prefetch: load metadata of files 16 steps ahead into L1 CPU cache
        {
            if let Ok(prefetch) = self.prefetch.lock()
                && !prefetch.schedule.is_empty()
            {
                let lookahead_idx = prefetch.current_idx + 16;
                if lookahead_idx < prefetch.schedule.len() {
                    let future_file_id = &prefetch.schedule[lookahead_idx];
                    if let Some(r) = self.lookup_file_record(future_file_id) {
                        // Prefetch the flat record bytes
                        let ptr = &r as *const crate::manifest::FlatFileRecord as *const u8;
                        prefetch_data_l1(ptr);

                        // Prefetch the start of the compressed block page on mmap
                        if r.block_offset < self.mmap.len() as u64 {
                            let block_ptr =
                                unsafe { self.mmap.as_ptr().add(r.block_offset as usize) };
                            prefetch_data_l1(block_ptr);
                        }
                    }
                }
            }
        }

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

        // Fast path for zero-parse flat / varint manifest
        if let Some(r) = self.lookup_file_record(file_id) {
            self.ai_prefetcher
                .lock()
                .unwrap()
                .record_transition(r.block_offset, file_id);
            let encrypted = (r.flags & crypto::FLAG_ENCRYPTED) != 0;
            let compressed_size = limits::checked_len(
                r.compressed_size as u64,
                MAX_COMPRESSED_BLOCK,
                "compressed_size",
            )?;
            let original_size = limits::checked_len(
                r.original_size as u64,
                MAX_UNCOMPRESSED_BLOCK,
                "original_size",
            )?;
            let block_data =
                self.get_or_load_block(r.block_offset, compressed_size, r.crc32, encrypted)?;
            let inner_offset = r.inner_offset as usize;
            let end = inner_offset + original_size;
            if end > block_data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Chunk inner offset out of bounds in flat path: {}..{} > {}",
                        inner_offset,
                        end,
                        block_data.len()
                    ),
                ));
            }
            self.metrics.record_file_read();
            self.metrics.record_chunk_read(original_size as u64);
            let raw_data = block_data[inner_offset..end].to_vec();
            if let Some(untransposed) =
                crate::bit_slicer::untranspose_bytes_if_embedding(file_id, &raw_data)
            {
                return Ok(untransposed);
            }
            return Ok(raw_data);
        }

        let idx = *self.file_index.get(file_id).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "File not found in BETA manifest")
        })?;
        let file_record = &self.manifest().files[idx];

        let expected_size = limits::checked_len(
            file_record.original_size,
            MAX_FILE_ORIGINAL,
            "original_size",
        )?;
        let mut result = Vec::new();
        result.try_reserve(expected_size).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "File original_size too large to allocate",
            )
        })?;

        for hash in &file_record.chunks {
            let chunk_data = self.read_chunk(hash)?;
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

        self.metrics.record_file_read();
        if let Some(untransposed) =
            crate::bit_slicer::untranspose_bytes_if_embedding(file_id, &result)
        {
            return Ok(untransposed);
        }
        Ok(result)
    }

    /// Retrieve the flat file record for a file ID, if present in a flat manifest.
    pub fn lookup_file_record(&self, file_id: &str) -> Option<crate::manifest::FlatFileRecord> {
        if let Some((offset, size)) = self.flat_manifest_bytes {
            let manifest_buf = &self.mmap[offset..offset + size];
            if manifest_buf.starts_with(crate::varint_manifest::MANIFEST_MAGIC_V6) {
                if let Ok(idx) = self
                    .file_id_cache
                    .binary_search_by(|probe| probe.as_str().cmp(file_id))
                {
                    crate::varint_manifest::VarintManifest::lookup_raw(manifest_buf, idx).ok()
                } else {
                    None
                }
            } else {
                crate::manifest::FlatManifest::lookup_raw(manifest_buf, file_id)
            }
        } else {
            None
        }
    }

    /// Helper to look up the compressed size of a block from its offset in the archive.
    pub fn get_block_compressed_size(&self, block_offset: u64) -> Option<usize> {
        self.get_block_info(block_offset)
            .ok()
            .map(|(size, _, _)| size)
    }

    pub fn find_block_offset_for_file_offset(&self, file_offset: u64) -> Option<u64> {
        let mut best = None;
        if let Some(manifest) = self.manifest_lazy.get() {
            for c in &manifest.chunk_table {
                if c.offset <= file_offset {
                    match best {
                        None => best = Some(c.offset),
                        Some(val) => {
                            if c.offset > val {
                                best = Some(c.offset);
                            }
                        }
                    }
                }
            }
        } else if self.flat_manifest_bytes.is_some() {
            let manifest = self.manifest();
            for c in &manifest.chunk_table {
                if c.offset <= file_offset {
                    match best {
                        None => best = Some(c.offset),
                        Some(val) => {
                            if c.offset > val {
                                best = Some(c.offset);
                            }
                        }
                    }
                }
            }
        }
        best
    }

    pub fn get_next_block_offset(&self, current_offset: u64) -> Option<u64> {
        let mut offsets = Vec::new();
        if let Some(manifest) = self.manifest_lazy.get() {
            for c in &manifest.chunk_table {
                offsets.push(c.offset);
            }
        } else if self.flat_manifest_bytes.is_some() {
            let manifest = self.manifest();
            for c in &manifest.chunk_table {
                offsets.push(c.offset);
            }
        }
        offsets.sort_unstable();
        offsets.dedup();

        if let Ok(idx) = offsets.binary_search(&current_offset)
            && idx + 1 < offsets.len()
        {
            return Some(offsets[idx + 1]);
        }
        None
    }

    /// Advise the OS page cache that the given block offset is no longer needed.
    /// This immediately reclaims physical memory for the compressed data of the block.
    pub fn release_block_memory(&self, block_offset: u64) {
        if let Some(comp_size) = self.get_block_compressed_size(block_offset) {
            self.advise_dontneed(block_offset, comp_size);
        }
    }

    /// Advise the OS page cache to reclaim all physical memory mapped for this archive.
    /// Excellent for calling at the end of an epoch or when shutting down the loader.
    pub fn release_all_memory(&self) {
        #[cfg(target_family = "unix")]
        {
            unsafe {
                let ptr = self.mmap.as_ptr() as *mut libc::c_void;
                let len = self.mmap.len();
                libc::madvise(ptr, len, libc::MADV_DONTNEED);
            }
        }
    }

    /// Read multiple files concurrently in a parallel, lock-free batch operation.
    /// Bypasses serial bottlenecks and runs block retrievals/decodes in parallel using Rayon.
    pub fn read_files_batched(&self, file_ids: &[&str]) -> io::Result<Vec<Option<Vec<u8>>>> {
        let mut results = vec![None; file_ids.len()];
        let mut block_requests = Vec::new();
        let mut request_map = Vec::new(); // map request_idx to metadata tuple

        for (idx, &file_id) in file_ids.iter().enumerate() {
            if let Some(r) = self.lookup_file_record(file_id) {
                // If it is in block cache already, we can read it instantly!
                let cache_hit = {
                    let cache = self.cache.lock().unwrap();
                    cache.block_cache.get(&r.block_offset).cloned()
                };

                if let Some(block) = cache_hit {
                    let start = r.inner_offset as usize;
                    let end = start + r.original_size as usize;
                    if end <= block.len() {
                        results[idx] = Some(block[start..end].to_vec());
                    }
                } else {
                    // Cache miss: schedule block read!
                    if let Some(comp_size) = self.get_block_compressed_size(r.block_offset) {
                        block_requests.push(VectoredRequestHelper {
                            offset: r.block_offset,
                            size: comp_size,
                        });
                        request_map.push((
                            idx,
                            r.block_offset,
                            r.inner_offset,
                            r.original_size,
                            comp_size,
                        ));
                    }
                }
            }
        }

        if !block_requests.is_empty() {
            use rayon::prelude::*;

            // 1. Prepare vectored read requests to gather physical file data in parallel
            let mut vectored_reqs: Vec<crate::vectored_reader::VectoredReadRequest> =
                block_requests
                    .iter()
                    .map(|req| crate::vectored_reader::VectoredReadRequest {
                        offset: req.offset,
                        buf: vec![0u8; req.size],
                    })
                    .collect();

            // 2. Perform parallel scattered preads across PCIe NVMe channels
            crate::vectored_reader::read_vectored(&self.file, &mut vectored_reqs)?;

            // 3. Decompress the fetched blocks concurrently
            let decompressed_blocks: Vec<Result<Vec<u8>, io::Error>> = vectored_reqs
                .into_par_iter()
                .map(|req| {
                    let compressed_data = &req.buf;
                    let encrypted = self.decryption_key.read().unwrap().is_some();
                    let decompressed = if encrypted {
                        let key_opt = *self.decryption_key.read().unwrap();
                        let key = key_opt.ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::PermissionDenied,
                                "Archive is encrypted, but no key provided",
                            )
                        })?;
                        let mut dec_buf = vec![0u8; compressed_data.len()];
                        let aad = self.decrypt_aad_for_offset(req.offset);
                        crypto::decrypt_block_inplace(compressed_data, &key, &aad, &mut dec_buf)?;
                        codec::decompress(&dec_buf, self.dictionary.as_deref())
                    } else {
                        codec::decompress(compressed_data, self.dictionary.as_deref())
                    }?;
                    Ok(decompressed)
                })
                .collect();

            // 4. Populate cache and results
            for (i, res_block) in decompressed_blocks.into_iter().enumerate() {
                let (idx, block_offset, inner_offset, original_size, comp_size) = request_map[i];
                let block_data = res_block?;
                let block = Arc::new(block_data);

                // BUG 28 fix: only reclaim pages if single-worker or SHM cache active
                if self.num_workers.load(std::sync::atomic::Ordering::Relaxed) <= 1
                    || self.shm_cache.is_some()
                {
                    self.advise_dontneed(block_offset, comp_size);
                }

                let mut cache = self.cache.lock().unwrap();
                cache.block_cache.insert(block_offset, block.clone());
                // BUG 25 fix: prevent duplicate entries in block_cache_order
                if !cache.block_cache_order.contains(&block_offset) {
                    cache.block_cache_order.push(block_offset);
                }

                let start = inner_offset as usize;
                let end = start + original_size as usize;
                if end <= block.len() {
                    results[idx] = Some(block[start..end].to_vec());
                }
            }
        }

        Ok(results)
    }

    /// Given a list of upcoming file_ids, return unique block offsets to prefetch.
    pub fn next_block_offsets(&self, upcoming_file_ids: &[&str], max_blocks: usize) -> Vec<u64> {
        let mut offsets = Vec::new();
        let mut seen = HashSet::new();

        if let Some((offset, size)) = self.flat_manifest_bytes {
            let manifest_buf = &self.mmap[offset..offset + size];
            for file_id in upcoming_file_ids {
                if let Some(r) = crate::manifest::FlatManifest::lookup_raw(manifest_buf, file_id) {
                    let block_offset = r.block_offset;
                    if seen.insert(block_offset) {
                        offsets.push(block_offset);
                    }
                }
                if offsets.len() >= max_blocks {
                    break;
                }
            }
        } else {
            for file_id in upcoming_file_ids {
                if let Some(&idx) = self.file_index.get(*file_id) {
                    let file_record = &self.manifest().files[idx];
                    for chunk_hash in &file_record.chunks {
                        if let Some(&idx) = self.chunk_index.get(chunk_hash) {
                            let offset = self.manifest().chunk_table[idx].offset;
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
        }
        offsets.truncate(max_blocks);
        offsets
    }

    /// Retrieve the physical block offset of the first chunk of a file.
    /// Useful for curriculum-aware sorting and block locality optimization.
    pub fn get_file_block_offset(&self, file_id: &str) -> Option<u64> {
        if let Some((offset, size)) = self.flat_manifest_bytes {
            let manifest_buf = &self.mmap[offset..offset + size];
            crate::manifest::FlatManifest::lookup_raw(manifest_buf, file_id).map(|r| r.block_offset)
        } else {
            if let Some(&idx) = self.file_index.get(file_id) {
                let file_record = &self.manifest().files[idx];
                if let Some(chunk_hash) = file_record.chunks.first()
                    && let Some(&idx) = self.chunk_index.get(chunk_hash)
                {
                    return Some(self.manifest().chunk_table[idx].offset);
                }
            }
            None
        }
    }

    /// Helper to load, verify, decrypt, and decompress block directly.
    fn get_or_load_block(
        &self,
        block_offset: u64,
        compressed_size: usize,
        expected_crc: u32,
        encrypted: bool,
    ) -> io::Result<Arc<Vec<u8>>> {
        let _ = limits::checked_len(
            compressed_size as u64,
            MAX_COMPRESSED_BLOCK,
            "compressed_size",
        )?;
        let self_ptr = self as *const Self as usize;
        if let Some(block) = LAST_BLOCK.with(|cell| {
            let borrow = cell.borrow();
            if let Some((reader_ptr, offset, ref block)) = *borrow
                && reader_ptr == self_ptr
                && offset == block_offset
            {
                return Some(block.clone());
            }
            None
        }) {
            self.metrics.record_cache_hit();
            return Ok(block);
        }

        {
            let cache = self.cache.lock().unwrap();
            if let Some(block) = cache.block_cache.get(&block_offset) {
                self.metrics.record_cache_hit();
                LAST_BLOCK.with(|cell| {
                    *cell.borrow_mut() = Some((self_ptr, block_offset, block.clone()));
                });
                return Ok(block.clone());
            }
        }

        if let Some(ref shm) = self.shm_cache {
            if let Some(data) = shm.read_quantum(block_offset) {
                self.metrics.record_cache_hit();
                let block = Arc::new(data);
                LAST_BLOCK.with(|cell| {
                    *cell.borrow_mut() = Some((self_ptr, block_offset, block.clone()));
                });
                let mut cache = self.cache.lock().unwrap();
                if cache.block_cache.len() >= MAX_CACHED_BLOCKS
                    && let Some(oldest_offset) = cache.block_cache_order.first().copied()
                {
                    cache.block_cache.remove(&oldest_offset);
                    cache.block_cache_order.remove(0);
                }
                // BUG 25 fix: prevent duplicate entries in block_cache_order
                if !cache.block_cache_order.contains(&block_offset) {
                    cache.block_cache_order.push(block_offset);
                }
                cache.block_cache.insert(block_offset, block.clone());
                return Ok(block);
            }
            if let Some(data) = shm.read_block(block_offset) {
                self.metrics.record_cache_hit();
                let block = Arc::new(data);
                LAST_BLOCK.with(|cell| {
                    *cell.borrow_mut() = Some((self_ptr, block_offset, block.clone()));
                });
                let mut cache = self.cache.lock().unwrap();
                if cache.block_cache.len() >= MAX_CACHED_BLOCKS
                    && let Some(oldest_offset) = cache.block_cache_order.first().copied()
                {
                    cache.block_cache.remove(&oldest_offset);
                    cache.block_cache_order.remove(0);
                }
                cache.block_cache_order.push(block_offset);
                cache.block_cache.insert(block_offset, block.clone());
                return Ok(block);
            }
        }

        self.metrics.record_cache_miss();

        // checked-арифметика и get() вместо паникующего среза (D6/F000)
        let start_offset = usize::try_from(block_offset).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "block_offset does not fit usize",
            )
        })?;
        let end_offset = start_offset
            .checked_add(compressed_size)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "block range overflow"))?;
        if end_offset > self.mmap.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Block read past end of file",
            ));
        }
        // If io_uring reader is available, use it to read block data synchronously
        // instead of slicing mmap directly, to bypass mmap page faults.
        let buf = if let Some(ref reader) = self.io_uring_reader {
            match reader.read_at_sync(block_offset, compressed_size) {
                Ok(data) => std::borrow::Cow::Owned(data),
                Err(e) => {
                    eprintln!(
                        "⚠️ io_uring read failed at offset {}: {}. Falling back to mmap.",
                        block_offset, e
                    );
                    std::borrow::Cow::Borrowed(&self.mmap[start_offset..end_offset])
                }
            }
        } else {
            std::borrow::Cow::Borrowed(&self.mmap[start_offset..end_offset])
        };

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

        thread_local! {
            static DECRYPT_BUFFER: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }

        let decompressed = if encrypted {
            let key_opt = *self.decryption_key.read().unwrap();
            let key = key_opt.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "Archive is encrypted, but no key provided",
                )
            })?;
            DECRYPT_BUFFER.with(|cell| {
                let mut cell_buf = cell.borrow_mut();
                let aad = self.decrypt_aad_for_offset(block_offset);
                crypto::decrypt_block_inplace(&buf, &key, &aad, &mut cell_buf)?;
                codec::decompress(&cell_buf, self.dictionary.as_deref())
            })?
        } else {
            codec::decompress(&buf, self.dictionary.as_deref())?
        };

        let block = Arc::new(decompressed);

        // BUG 28 fix: only reclaim pages if single-worker or SHM cache active
        if self.num_workers.load(std::sync::atomic::Ordering::Relaxed) <= 1
            || self.shm_cache.is_some()
        {
            self.advise_dontneed(block_offset, compressed_size);
        }

        if let Some(ref shm) = self.shm_cache {
            shm.write_block(block_offset, &block);
        }

        let mut cache = self.cache.lock().unwrap();
        if cache.block_cache.len() >= MAX_CACHED_BLOCKS
            && let Some(oldest_offset) = cache.block_cache_order.first().copied()
        {
            cache.block_cache.remove(&oldest_offset);
            cache.block_cache_order.remove(0);
        }
        // BUG 25 fix: prevent duplicate entries in block_cache_order
        if !cache.block_cache_order.contains(&block_offset) {
            cache.block_cache_order.push(block_offset);
        }
        cache.block_cache.insert(block_offset, block.clone());

        LAST_BLOCK.with(|cell| {
            *cell.borrow_mut() = Some((self_ptr, block_offset, block.clone()));
        });

        Ok(block)
    }

    /// Ensure a block at the given offset is loaded and decompressed in the cache.
    pub fn ensure_block_loaded(&self, block_offset: u64) -> io::Result<()> {
        let (compressed_size, expected_crc, encrypted) = self.get_block_info(block_offset)?;
        self.get_or_load_block(block_offset, compressed_size, expected_crc, encrypted)?;
        Ok(())
    }

    /// Read a single chunk by its hash, using block cache for solid blocks.
    /// Публичен для per-chunk BLAKE3-сверки в verify-beta (QA-B4): манифест
    /// хранит хэш каждого чанка, и проверяющий обязан уметь прочитать ровно
    /// один чанк без аллокации всего файла.
    pub fn read_chunk(&self, hash: &[u8; 32]) -> io::Result<Vec<u8>> {
        let idx = *self.chunk_index.get(hash).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("Chunk not found: {}", crate::dedup::hash_to_hex(hash)),
            )
        })?;

        let record = &self.manifest().chunk_table[idx];
        let block_offset = record.offset;
        // BUG 24 fix: O(1) reverse lookup instead of O(N×M) linear scan
        let file_id = self
            .chunk_to_file_id
            .get(hash)
            .map(|s| s.as_str())
            .unwrap_or("");
        self.ai_prefetcher
            .lock()
            .unwrap()
            .record_transition(block_offset, file_id);
        let inner_offset = record.inner_offset as usize;
        let original_size = record.original_size as usize;

        let shm = self.shm_cache.clone();
        if let Some(shm) = shm {
            if let Some(chunk_data) =
                shm.read_quantum_chunk(block_offset, inner_offset, original_size)
            {
                self.metrics.record_cache_hit();
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(chunk_data);
            }
            if let Some(chunk_data) =
                shm.read_block_chunk(block_offset, inner_offset, original_size)
            {
                self.metrics.record_cache_hit();
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(chunk_data);
            }
            self.metrics.record_cache_miss();
            self.ensure_block_loaded(block_offset)?;
            if let Some(chunk_data) =
                shm.read_quantum_chunk(block_offset, inner_offset, original_size)
            {
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(chunk_data);
            }
            if let Some(chunk_data) =
                shm.read_block_chunk(block_offset, inner_offset, original_size)
            {
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(chunk_data);
            }
            // Fall back to thread-local cache if SHM read failed (e.g. block size exceeds SLOT_SIZE limit or SHM timeout)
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
            let (compressed_data, _expected_crc, encrypted) =
                self.get_block_info_and_compressed_data(block_offset)?;
            let key_opt = *self.decryption_key.read().unwrap();
            let chunk_data = if encrypted {
                let key = key_opt.ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "Archive is encrypted, but no key provided",
                    )
                })?;
                let mut dec_buf = vec![0u8; compressed_data.len()];
                let aad = self.decrypt_aad_for_offset(block_offset);
                crypto::decrypt_block_inplace(&compressed_data, &key, &aad, &mut dec_buf)?;
                codec::decompress_slice(
                    &dec_buf,
                    inner_offset,
                    original_size,
                    self.dictionary.as_deref(),
                )
            } else {
                codec::decompress_slice(
                    &compressed_data,
                    inner_offset,
                    original_size,
                    self.dictionary.as_deref(),
                )
            }?;
            self.metrics.record_chunk_read(original_size as u64);
            return Ok(chunk_data);
        };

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

        self.metrics.record_chunk_read(original_size as u64);
        Ok(block_data[inner_offset..end].to_vec())
    }

    /// Read a single chunk by its hash directly into the output slice.
    fn read_chunk_into(&self, hash: &[u8; 32], out: &mut [u8]) -> io::Result<usize> {
        let idx = *self.chunk_index.get(hash).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("Chunk not found: {}", crate::dedup::hash_to_hex(hash)),
            )
        })?;

        let record = &self.manifest().chunk_table[idx];
        let block_offset = record.offset;
        // BUG 24 fix: O(1) reverse lookup instead of O(N×M) linear scan
        let file_id = self
            .chunk_to_file_id
            .get(hash)
            .map(|s| s.as_str())
            .unwrap_or("");
        self.ai_prefetcher
            .lock()
            .unwrap()
            .record_transition(block_offset, file_id);
        let inner_offset = record.inner_offset as usize;
        let original_size = record.original_size as usize;

        if out.len() < original_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Output buffer too small for chunk",
            ));
        }

        let shm = self.shm_cache.clone();
        if let Some(shm) = shm {
            if shm.read_quantum_chunk_into(
                block_offset,
                inner_offset,
                original_size,
                &mut out[..original_size],
            ) {
                self.metrics.record_cache_hit();
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(original_size);
            }
            if shm.read_block_chunk_into(
                block_offset,
                inner_offset,
                original_size,
                &mut out[..original_size],
            ) {
                self.metrics.record_cache_hit();
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(original_size);
            }
            self.metrics.record_cache_miss();
            self.ensure_block_loaded(block_offset)?;
            if shm.read_quantum_chunk_into(
                block_offset,
                inner_offset,
                original_size,
                &mut out[..original_size],
            ) {
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(original_size);
            }
            if shm.read_block_chunk_into(
                block_offset,
                inner_offset,
                original_size,
                &mut out[..original_size],
            ) {
                self.metrics.record_chunk_read(original_size as u64);
                return Ok(original_size);
            }
            // Fall back to thread-local cache if SHM read failed (e.g. block size exceeds SLOT_SIZE limit or SHM timeout)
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
            let (compressed_data, _expected_crc, encrypted) =
                self.get_block_info_and_compressed_data(block_offset)?;
            let key_opt = *self.decryption_key.read().unwrap();
            let chunk_data = if encrypted {
                let key = key_opt.ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "Archive is encrypted, but no key provided",
                    )
                })?;
                let mut dec_buf = vec![0u8; compressed_data.len()];
                let aad = self.decrypt_aad_for_offset(block_offset);
                crypto::decrypt_block_inplace(&compressed_data, &key, &aad, &mut dec_buf)?;
                codec::decompress_slice(
                    &dec_buf,
                    inner_offset,
                    original_size,
                    self.dictionary.as_deref(),
                )
            } else {
                codec::decompress_slice(
                    &compressed_data,
                    inner_offset,
                    original_size,
                    self.dictionary.as_deref(),
                )
            }?;
            out[..original_size].copy_from_slice(&chunk_data);
            self.metrics.record_chunk_read(original_size as u64);
            return Ok(original_size);
        };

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

        out[..original_size].copy_from_slice(&block_data[inner_offset..end]);
        self.metrics.record_chunk_read(original_size as u64);
        Ok(original_size)
    }

    /// Read and reconstruct a file from its chunk recipe directly into the output slice.
    pub fn read_file_into(&self, file_id: &str, out: &mut [u8]) -> io::Result<usize> {
        let is_float_embedding = file_id.ends_with(".f32")
            || file_id.ends_with(".emb")
            || file_id.ends_with(".embeddings");
        if is_float_embedding {
            let data = self.read_file(file_id)?;
            let to_copy = std::cmp::min(data.len(), out.len());
            out[..to_copy].copy_from_slice(&data[..to_copy]);
            return Ok(to_copy);
        }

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

        // Fast path for zero-parse flat manifest
        if let Some((offset, size)) = self.flat_manifest_bytes {
            let manifest_buf = &self.mmap[offset..offset + size];
            if let Some(r) = crate::manifest::FlatManifest::lookup_raw(manifest_buf, file_id) {
                self.ai_prefetcher
                    .lock()
                    .unwrap()
                    .record_transition(r.block_offset, file_id);
                let encrypted = (r.flags & crypto::FLAG_ENCRYPTED) != 0;
                let block_data = self.get_or_load_block(
                    r.block_offset,
                    r.compressed_size as usize,
                    r.crc32,
                    encrypted,
                )?;
                let inner_offset = r.inner_offset as usize;
                let original_size = r.original_size as usize;
                let end = inner_offset + original_size;
                if end > block_data.len() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Chunk inner offset out of bounds in flat path: {}..{} > {}",
                            inner_offset,
                            end,
                            block_data.len()
                        ),
                    ));
                }
                let to_copy = std::cmp::min(original_size, out.len());
                out[..to_copy].copy_from_slice(&block_data[inner_offset..inner_offset + to_copy]);
                self.metrics.record_file_read();
                self.metrics.record_chunk_read(to_copy as u64);
                return Ok(to_copy);
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "File not found in flat manifest",
                ));
            }
        }

        let idx = *self.file_index.get(file_id).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "File not found in BETA manifest")
        })?;
        let file_record = &self.manifest().files[idx];

        let mut offset = 0;
        for hash in &file_record.chunks {
            let chunk_idx = *self.chunk_index.get(hash).ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "Chunk index lookup failed")
            })?;
            let chunk_size = self.manifest().chunk_table[chunk_idx].original_size as usize;
            if offset >= out.len() {
                break;
            }
            let to_read = std::cmp::min(chunk_size, out.len() - offset);
            if to_read == chunk_size {
                self.read_chunk_into(hash, &mut out[offset..offset + chunk_size])?;
            } else {
                let mut temp = vec![0u8; chunk_size];
                self.read_chunk_into(hash, &mut temp)?;
                out[offset..offset + to_read].copy_from_slice(&temp[..to_read]);
            }
            offset += to_read;
        }

        self.metrics.record_file_read();
        Ok(offset)
    }

    /// Read file slice by sample index. Returns (block_data, inner_offset, original_size).
    pub fn read_file_slice_by_index(&self, idx: usize) -> io::Result<(Arc<Vec<u8>>, usize, usize)> {
        if idx >= self.file_id_cache.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Index out of bounds",
            ));
        }
        let file_id = &self.file_id_cache[idx];

        if let Some((offset, size)) = self.flat_manifest_bytes {
            let manifest_buf = &self.mmap[offset..offset + size];
            let r = if manifest_buf.starts_with(crate::varint_manifest::MANIFEST_MAGIC_V6) {
                crate::varint_manifest::VarintManifest::lookup_raw(manifest_buf, idx)?
            } else {
                crate::manifest::FlatManifest::lookup_raw(manifest_buf, file_id).ok_or_else(
                    || io::Error::new(io::ErrorKind::NotFound, "File not found in flat manifest"),
                )?
            };

            self.ai_prefetcher
                .lock()
                .unwrap()
                .record_transition(r.block_offset, file_id);
            let encrypted = (r.flags & crypto::FLAG_ENCRYPTED) != 0;
            let block_data = self.get_or_load_block(
                r.block_offset,
                r.compressed_size as usize,
                r.crc32,
                encrypted,
            )?;
            let inner_offset = r.inner_offset as usize;
            let original_size = r.original_size as usize;
            let end = inner_offset + original_size;
            if end > block_data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Chunk inner offset out of bounds in flat path: {}..{} > {}",
                        inner_offset,
                        end,
                        block_data.len()
                    ),
                ));
            }
            self.metrics.record_file_read();
            self.metrics.record_chunk_read(original_size as u64);
            Ok((block_data, inner_offset, original_size))
        } else {
            let file_record = &self.manifest().files[idx];
            if file_record.chunks.len() == 1 {
                let hash = &file_record.chunks[0];
                let chunk_idx = *self.chunk_index.get(hash).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, "Chunk index lookup failed")
                })?;
                let record = &self.manifest().chunk_table[chunk_idx];
                let block_offset = record.offset;
                self.ai_prefetcher
                    .lock()
                    .unwrap()
                    .record_transition(block_offset, file_id);
                let inner_offset = record.inner_offset as usize;
                let original_size = record.original_size as usize;

                let encrypted = self.manifest().summary.encrypted;
                let block_data = self.get_or_load_block(
                    block_offset,
                    record.compressed_size as usize,
                    record.crc32,
                    encrypted,
                )?;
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
                self.metrics.record_file_read();
                self.metrics.record_chunk_read(original_size as u64);
                Ok((block_data, inner_offset, original_size))
            } else {
                let mut data = Vec::with_capacity(file_record.original_size as usize);
                for hash in &file_record.chunks {
                    let chunk_data = self.read_chunk(hash)?;
                    data.extend_from_slice(&chunk_data);
                }
                let original_size = data.len();
                self.metrics.record_file_read();
                Ok((Arc::new(data), 0, original_size))
            }
        }
    }

    /// Read file content by sample index.
    pub fn read_file_by_index(&self, idx: usize) -> io::Result<Vec<u8>> {
        if idx >= self.file_id_cache.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Index out of bounds",
            ));
        }
        let file_id = &self.file_id_cache[idx];
        let (block_data, offset, len) = self.read_file_slice_by_index(idx)?;
        let raw_data = block_data[offset..offset + len].to_vec();
        if let Some(untransposed) =
            crate::bit_slicer::untranspose_bytes_if_embedding(file_id, &raw_data)
        {
            return Ok(untransposed);
        }
        Ok(raw_data)
    }

    /// Read file slice by file ID. Returns (block_data, inner_offset, original_size).
    pub fn read_file_slice(&self, file_id: &str) -> io::Result<(Arc<Vec<u8>>, usize, usize)> {
        if let Some(r) = self.lookup_file_record(file_id) {
            self.ai_prefetcher
                .lock()
                .unwrap()
                .record_transition(r.block_offset, file_id);
            let encrypted = (r.flags & crypto::FLAG_ENCRYPTED) != 0;
            let block_data = self.get_or_load_block(
                r.block_offset,
                r.compressed_size as usize,
                r.crc32,
                encrypted,
            )?;
            let inner_offset = r.inner_offset as usize;
            let original_size = r.original_size as usize;
            let end = inner_offset + original_size;
            if end > block_data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Chunk inner offset out of bounds in flat path: {}..{} > {}",
                        inner_offset,
                        end,
                        block_data.len()
                    ),
                ));
            }
            self.metrics.record_file_read();
            self.metrics.record_chunk_read(original_size as u64);
            Ok((block_data, inner_offset, original_size))
        } else {
            let idx = *self.file_index.get(file_id).ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "File not found in BETA manifest")
            })?;
            let file_record = &self.manifest().files[idx];
            if file_record.chunks.len() == 1 {
                let hash = &file_record.chunks[0];
                let chunk_idx = *self.chunk_index.get(hash).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, "Chunk index lookup failed")
                })?;
                let record = &self.manifest().chunk_table[chunk_idx];
                let block_offset = record.offset;
                self.ai_prefetcher
                    .lock()
                    .unwrap()
                    .record_transition(block_offset, file_id);
                let inner_offset = record.inner_offset as usize;
                let original_size = record.original_size as usize;

                let encrypted = self.manifest().summary.encrypted;
                let block_data = self.get_or_load_block(
                    block_offset,
                    record.compressed_size as usize,
                    record.crc32,
                    encrypted,
                )?;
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
                self.metrics.record_file_read();
                self.metrics.record_chunk_read(original_size as u64);
                Ok((block_data, inner_offset, original_size))
            } else {
                let mut data = Vec::with_capacity(file_record.original_size as usize);
                for hash in &file_record.chunks {
                    let chunk_data = self.read_chunk(hash)?;
                    data.extend_from_slice(&chunk_data);
                }
                let original_size = data.len();
                self.metrics.record_file_read();
                Ok((Arc::new(data), 0, original_size))
            }
        }
    }

    /// Prefetch blocks for upcoming file IDs.
    pub fn prefetch_schedule(&self, upcoming_file_ids: &[&str]) {
        let offsets = self.next_block_offsets(upcoming_file_ids, upcoming_file_ids.len());
        for offset in offsets {
            let _ = self.ensure_block_loaded(offset);
        }
    }

    pub fn set_prefetch_schedule(self: &Arc<Self>, schedule: Vec<String>) {
        let version = {
            let mut prefetch = self.prefetch.lock().unwrap();
            prefetch.schedule = schedule;
            prefetch.current_idx = 0;
            prefetch.prefetching_offsets.clear();
            self.advise_next_lookahead_locked(&prefetch);

            // Increment version to stop any currently running prefetch thread
            self.prefetch_version
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1
        };

        // Stop the old thread if any
        {
            let mut lock = self.prefetch_thread.lock().unwrap();
            if let Some(handle) = lock.take() {
                let _ = handle.join();
            }
        }

        let weak_self = Arc::downgrade(self);
        let shm_cache_opt = self.shm_cache.clone();

        let handle = std::thread::spawn(move || {
            loop {
                // Try to upgrade weak reference. If reader is dropped, exit.
                let Some(reader) = weak_self.upgrade() else {
                    break;
                };

                // Check if cancelled
                if reader
                    .prefetch_version
                    .load(std::sync::atomic::Ordering::SeqCst)
                    != version
                {
                    break;
                }

                let next_offset = reader.next_prefetch_offset();
                let Some(block_offset) = next_offset else {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    continue;
                };

                // Warm up CPU L1 cache on the block offset data page
                if block_offset < reader.mmap.len() as u64 {
                    let block_ptr = unsafe { reader.mmap.as_ptr().add(block_offset as usize) };
                    prefetch_data_l1(block_ptr);
                }

                let should_decompress = if let Some(ref shm) = shm_cache_opt {
                    shm.try_register_decompression_job(block_offset)
                } else {
                    true
                };

                if !should_decompress {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    reader.cancel_prefetch(block_offset);
                    continue;
                }

                if let Err(e) = reader.ensure_block_loaded(block_offset) {
                    eprintln!(
                        "⚠️ Prefetch decompression failed for block at offset {}: {}",
                        block_offset, e
                    );
                } else {
                    if let Some(ref shm) = shm_cache_opt
                        && let Some(block) = {
                            let cache = reader.cache.lock().unwrap();
                            cache.block_cache.get(&block_offset).cloned()
                        }
                    {
                        shm.write_quantum(block_offset, &block);
                    }
                }

                if let Some(ref shm) = shm_cache_opt {
                    shm.finish_decompression_job(block_offset);
                }
            }
        });

        *self.prefetch_thread.lock().unwrap() = Some(handle);
    }

    pub fn set_prefetch_lookahead(&self, lookahead: usize) {
        self.prefetch_lookahead
            .store(lookahead, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn adjust_lookahead_based_on_ram(&self) {
        if let Some(free_mem) = get_free_memory() {
            // BUG 27 fix: use u64 literals to prevent integer overflow on 32-bit platforms
            let lookahead = if free_mem < 500u64 * 1024 * 1024 {
                1
            } else if free_mem < 2u64 * 1024 * 1024 * 1024 {
                4
            } else if free_mem < 4u64 * 1024 * 1024 * 1024 {
                8
            } else {
                16
            };
            self.set_prefetch_lookahead(lookahead);
            eprintln!(
                "⚙️ Adjusted prefetch lookahead to {} based on system memory limit",
                lookahead
            );
        }
    }

    /// Set the number of DataLoader workers sharing this archive.
    /// Used to guard advise_dontneed: with multiple workers, evicting pages
    /// could hurt a sibling worker that mmaps the same file.
    pub fn set_num_workers(&self, n: usize) {
        self.num_workers
            .store(n, std::sync::atomic::Ordering::Relaxed);
    }

    /// Returns the next block offset to prefetch, if any, within the lookahead window.
    /// BUG 26 fix: manifest lookups are performed outside the prefetch mutex scope
    /// to avoid holding the lock during potentially expensive I/O operations.
    pub fn next_prefetch_offset(&self) -> Option<u64> {
        // Step 1: snapshot the schedule window under the lock, then release it
        let (_start, _end, schedule_slice) = {
            let prefetch = self.prefetch.lock().unwrap();
            let s = prefetch.current_idx;
            let lookahead = self
                .prefetch_lookahead
                .load(std::sync::atomic::Ordering::Relaxed);
            let e = std::cmp::min(s + lookahead, prefetch.schedule.len());
            let slice: Vec<String> = prefetch.schedule[s..e].to_vec();
            (s, e, slice)
        };

        // Step 2: perform manifest lookups WITHOUT holding the prefetch lock
        let mut candidates: Vec<u64> = Vec::new();

        if let Some((offset, size)) = self.flat_manifest_bytes {
            let manifest_buf = &self.mmap[offset..offset + size];
            for file_id in &schedule_slice {
                if let Some(r) = crate::manifest::FlatManifest::lookup_raw(manifest_buf, file_id) {
                    candidates.push(r.block_offset);
                }
            }
        } else {
            for file_id in &schedule_slice {
                if let Some(&idx) = self.file_index.get(file_id) {
                    let file_record = &self.manifest().files[idx];
                    for chunk_hash in &file_record.chunks {
                        if let Some(&idx) = self.chunk_index.get(chunk_hash) {
                            candidates.push(self.manifest().chunk_table[idx].offset);
                        }
                    }
                }
            }
        }

        // Step 3: re-acquire lock only to check/update prefetch state
        {
            let mut prefetch = self.prefetch.lock().unwrap();
            for block_offset in &candidates {
                let is_cached = if let Some(ref shm) = self.shm_cache {
                    shm.contains(*block_offset)
                } else {
                    let cache = self.cache.lock().unwrap();
                    cache.block_cache.contains_key(block_offset)
                };
                if !is_cached && !prefetch.prefetching_offsets.contains(block_offset) {
                    prefetch.prefetching_offsets.insert(*block_offset);
                    return Some(*block_offset);
                }
            }
        }

        // Step 4: AI predictions (also outside the prefetch lock)
        let predictions = {
            let ai = self.ai_prefetcher.lock().unwrap();
            let idx_guard = self.vector_index.read().unwrap();
            let lookahead = self
                .prefetch_lookahead
                .load(std::sync::atomic::Ordering::Relaxed);
            if let Some(last_blk) = ai.last_block {
                ai.predict_next(last_blk, &idx_guard, self, lookahead)
            } else {
                Vec::new()
            }
        };

        // Step 5: re-acquire lock only to check/update prefetch state for predictions
        {
            let mut prefetch = self.prefetch.lock().unwrap();
            for block_offset in predictions {
                let is_cached = if let Some(ref shm) = self.shm_cache {
                    shm.contains(block_offset)
                } else {
                    let cache = self.cache.lock().unwrap();
                    cache.block_cache.contains_key(&block_offset)
                };
                if !is_cached && !prefetch.prefetching_offsets.contains(&block_offset) {
                    prefetch.prefetching_offsets.insert(block_offset);
                    return Some(block_offset);
                }
            }
        }

        None
    }

    pub fn cancel_prefetch(&self, offset: u64) {
        let mut prefetch = self.prefetch.lock().unwrap();
        prefetch.prefetching_offsets.remove(&offset);
    }

    pub fn get_block_info_and_compressed_data(
        &self,
        block_offset: u64,
    ) -> io::Result<(Vec<u8>, u32, bool)> {
        let (compressed_size, expected_crc, encrypted) = self.get_block_info(block_offset)?;

        let start_offset = usize::try_from(block_offset).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "block_offset does not fit usize",
            )
        })?;
        let end_offset = start_offset
            .checked_add(compressed_size)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "block range overflow"))?;
        if end_offset > self.mmap.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Block read past end of file",
            ));
        }
        let buf = &self.mmap[start_offset..end_offset];
        Ok((buf.to_vec(), expected_crc, encrypted))
    }

    pub fn read_block_decompressed(&self, block_offset: u64) -> io::Result<Arc<Vec<u8>>> {
        let (compressed_size, expected_crc, encrypted) = self.get_block_info(block_offset)?;
        self.get_or_load_block(block_offset, compressed_size, expected_crc, encrypted)
    }

    pub fn get_decryption_key_and_dict(&self) -> (Option<[u8; 32]>, Option<Vec<u8>>) {
        (
            *self.decryption_key.read().unwrap(),
            self.dictionary.clone(),
        )
    }

    pub fn decompress_block_data(
        compressed: &[u8],
        expected_crc: u32,
        encrypted: bool,
        key: Option<[u8; 32]>,
        dict: Option<&[u8]>,
        aad: &[u8],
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
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "Archive is encrypted, but no key provided",
                )
            })?;
            std::borrow::Cow::Owned(crypto::decrypt_block(compressed, &k, aad)?)
        } else {
            std::borrow::Cow::Borrowed(compressed)
        };

        let decompressed = codec::decompress(&decompression_input, dict)?;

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
            if cache.block_cache.len() >= MAX_CACHED_BLOCKS
                && let Some(oldest_offset) = cache.block_cache_order.first().copied()
            {
                cache.block_cache.remove(&oldest_offset);
                cache.block_cache_order.remove(0);
            }

            // BUG 25 fix: prevent duplicate entries in block_cache_order
            if !cache.block_cache_order.contains(&offset) {
                cache.block_cache_order.push(offset);
            }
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
                    if let Some(pages) = (offset as usize).checked_div(page_size) {
                        let aligned_offset = pages * page_size;
                        let aligned_ptr =
                            self.mmap.as_ptr().add(aligned_offset) as *mut libc::c_void;
                        let aligned_size = (offset as usize + size - aligned_offset)
                            .div_ceil(page_size)
                            * page_size;
                        libc::madvise(aligned_ptr, aligned_size, libc::MADV_WILLNEED);
                    }
                }
            }
        }
    }

    fn advise_dontneed(&self, offset: u64, size: usize) {
        #[cfg(target_family = "unix")]
        {
            let end = offset as usize + size;
            if end <= self.mmap.len() {
                unsafe {
                    let page_size = libc::sysconf(libc::_SC_PAGESIZE) as usize;
                    if let Some(pages) = (offset as usize).checked_div(page_size) {
                        let aligned_offset = pages * page_size;
                        let aligned_ptr =
                            self.mmap.as_ptr().add(aligned_offset) as *mut libc::c_void;
                        let aligned_size = (offset as usize + size - aligned_offset)
                            .div_ceil(page_size)
                            * page_size;
                        libc::madvise(aligned_ptr, aligned_size, libc::MADV_DONTNEED);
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
        let lookahead = self
            .prefetch_lookahead
            .load(std::sync::atomic::Ordering::Relaxed);
        let end = std::cmp::min(start + lookahead, prefetch.schedule.len());
        let schedule_refs: Vec<&str> = prefetch.schedule[start..end]
            .iter()
            .map(|s| s.as_str())
            .collect();
        let upcoming_offsets = self.next_block_offsets(&schedule_refs, lookahead);
        for offset in upcoming_offsets {
            let size = self.get_block_compressed_size(offset);
            if let Some(size) = size {
                self.advise_willneed(offset, size);
            }
        }
    }
}

impl Drop for BetaReader {
    fn drop(&mut self) {
        // Signal background thread to exit immediately
        self.prefetch_version
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // Join the background thread if it exists and we are not on it
        if let Ok(mut lock) = self.prefetch_thread.lock()
            && let Some(handle) = lock.take()
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
        // Invalidate thread-local cache for this reader instance to prevent address-reuse collisions
        let self_ptr = self as *const Self as usize;
        LAST_BLOCK.with(|cell| {
            let mut borrow = cell.borrow_mut();
            if let Some((reader_ptr, _, _)) = *borrow
                && reader_ptr == self_ptr
            {
                *borrow = None;
            }
        });
    }
}

fn get_free_memory() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if line.starts_with("MemAvailable:") {
                    let parts: Vec<&str> = line.split_whitespace().collect();
                    if parts.len() >= 2 {
                        if let Ok(kb) = parts[1].parse::<u64>() {
                            return Some(kb * 1024);
                        }
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        use std::mem;
        use std::ptr;
        let mut physical_memory: u64 = 0;
        let mut len = mem::size_of::<u64>();
        let name = [libc::CTL_HW, libc::HW_MEMSIZE];
        let res = unsafe {
            libc::sysctl(
                name.as_ptr() as *mut libc::c_int,
                2,
                &mut physical_memory as *mut u64 as *mut libc::c_void,
                &mut len,
                ptr::null_mut(),
                0,
            )
        };
        if res == 0 {
            return Some(physical_memory / 4); // эвристика: считаем свободной 25% от физической памяти
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::beta_writer::BetaWriter;

    fn temp_archive_path(prefix: &str) -> std::path::PathBuf {
        let rand_val: u32 = rand::random();
        std::env::temp_dir().join(format!(
            "{}_{}_{}.nra",
            prefix,
            std::process::id(),
            rand_val
        ))
    }

    #[test]
    fn test_poincare_prefetch() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_poincare_prefetch");

        let mut dummy_data = Vec::with_capacity(9_000_000);
        let mut seed: u32 = 42;
        for _ in 0..9_000_000 {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            dummy_data.push((seed >> 16) as u8);
        }
        let mut dog_data = Vec::with_capacity(250_000);
        let mut seed_dog: u32 = 43;
        for _ in 0..250_000 {
            seed_dog = seed_dog.wrapping_mul(1103515245).wrapping_add(12345);
            dog_data.push((seed_dog >> 16) as u8);
        }

        let mut car_data = Vec::with_capacity(250_000);
        let mut seed_car: u32 = 44;
        for _ in 0..250_000 {
            seed_car = seed_car.wrapping_mul(1103515245).wrapping_add(12345);
            car_data.push((seed_car >> 16) as u8);
        }

        let mut writer = BetaWriter::new();
        writer.set_name("Poincare Test Archive");
        writer.add_file("cat.png", &vec![0x11; 250_000])?;
        writer.add_file("dummy.bin", &dummy_data)?;
        writer.add_file("dog.png", &dog_data)?;
        writer.add_file("car.png", &car_data)?;
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();

        // Create vector index
        let mut idx = crate::vector_index::VectorIndex::new(3);
        idx.insert("cat.png", vec![0.5, 0.0, 0.0]);
        idx.insert("dog.png", vec![0.49, 0.01, 0.0]);
        idx.insert("car.png", vec![0.0, 0.0, 0.8]);

        let index_bytes = idx.serialize().unwrap();
        reader.load_semantic_embeddings(&index_bytes, 3).unwrap();

        // Record a transition for "cat.png"
        let cat_offset = reader.get_file_block_offset("cat.png").unwrap();
        reader
            .ai_prefetcher
            .lock()
            .unwrap()
            .record_transition(cat_offset, "cat.png");

        // Now next prefetch prediction should yield "dog.png"'s block because it is Poincaré-closest to "cat.png"
        let predicted_offset = reader.next_prefetch_offset();
        assert!(predicted_offset.is_some());

        let dog_offset = reader.get_file_block_offset("dog.png").unwrap();
        assert_eq!(predicted_offset.unwrap(), dog_offset);
        Ok(())
    }

    #[test]
    fn test_kolmogorov_compression_ratio() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_kolmogorov_compression");

        let mut writer = BetaWriter::new();
        writer.set_name("Kolmogorov Test Archive");

        // Low entropy text files
        for i in 0..10 {
            writer.add_file(
                &format!("text_{}.txt", i),
                b"The quick brown fox jumps over the lazy dog. "
                    .repeat(1000)
                    .as_slice(),
            )?;
        }
        // High entropy files
        for i in 0..10 {
            let mut rand_bytes = vec![0u8; 10000];
            for val in &mut rand_bytes {
                *val = rand::random::<u8>();
            }
            writer.add_file(&format!("rand_{}.bin", i), &rand_bytes)?;
        }
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();
        // Verify we can read everything back properly
        for i in 0..10 {
            let text = reader.read_file(&format!("text_{}.txt", i)).unwrap();
            assert_eq!(text.len(), 45000);
        }
        Ok(())
    }

    #[test]
    fn beta_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_roundtrip");

        let mut writer = BetaWriter::new();
        writer.set_name("Beta Test Archive");
        writer.add_file("hello.txt", b"Hello, NRA BETA! This is a dedup test.")?;
        writer.add_file("data.bin", &[0xDE, 0xAD, 0xBE, 0xEF].repeat(2048))?;
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();
        assert_eq!(reader.manifest().summary.total_files, 2);

        if let Some((offset, size)) = reader.flat_manifest_bytes {
            let manifest_buf = &reader.mmap[offset..offset + size];
            let flat = crate::manifest::FlatManifest::deserialize(manifest_buf).unwrap();
            for (idx, r) in flat.records.iter().enumerate() {
                let name =
                    crate::manifest::FlatManifest::get_string_raw(manifest_buf, r.string_offset)
                        .unwrap();
                println!(
                    "DEBUG: Record {}: name='{}', block_offset={}, inner_offset={}, original_size={}, hash={:?}",
                    idx,
                    name,
                    r.block_offset,
                    r.inner_offset,
                    r.original_size,
                    &r.hash[..4]
                );
            }
        }

        let hello = reader.read_file("hello.txt").unwrap();
        assert_eq!(&hello, b"Hello, NRA BETA! This is a dedup test.");

        let data = reader.read_file("data.bin").unwrap();
        assert_eq!(data, [0xDE, 0xAD, 0xBE, 0xEF].repeat(2048));

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn beta_raw_mode_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_raw_roundtrip");

        let mut writer = BetaWriter::new();
        writer.set_name("Beta Raw Test Archive");
        writer.set_raw_mode(true);
        writer.add_file("hello.txt", b"Hello, NRA RAW MODE! No compression used.")?;
        writer.add_file("data.bin", &[0x11, 0x22, 0x33, 0x44].repeat(2048))?;
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();
        assert_eq!(reader.manifest().summary.total_files, 2);

        let hello = reader.read_file("hello.txt").unwrap();
        assert_eq!(&hello, b"Hello, NRA RAW MODE! No compression used.");

        let data = reader.read_file("data.bin").unwrap();
        assert_eq!(data, [0x11, 0x22, 0x33, 0x44].repeat(2048));

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn test_quantum_superposition_buffer_read() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_quantum_test");

        let mut writer = BetaWriter::new();
        writer.set_name("Beta Quantum Test Archive");
        writer.add_file("hello.txt", b"Hello, NRA QUANTUM SUPERPOSITION BUFFER!")?;
        writer.save(&dir).unwrap();

        let reader = Arc::new(BetaReader::open(&dir).unwrap());
        assert_eq!(reader.manifest().summary.total_files, 1);

        // Call set_prefetch_schedule to trigger background decompression
        reader.set_prefetch_schedule(vec!["hello.txt".to_string()]);

        // Sleep briefly for background thread to run
        std::thread::sleep(std::time::Duration::from_millis(150));

        // Verify that the block was decompressed into the Quantum Buffer in SHM!
        if let Some(ref shm) = reader.shm_cache {
            // Find block offset of hello.txt
            let block_offset = if let Some((offset, size)) = reader.flat_manifest_bytes {
                let manifest_buf = &reader.mmap[offset..offset + size];
                let r =
                    crate::manifest::FlatManifest::lookup_raw(manifest_buf, "hello.txt").unwrap();
                r.block_offset
            } else {
                let idx = *reader.file_index.get("hello.txt").unwrap();
                let hash = &reader.manifest().files[idx].chunks[0];
                let chunk_idx = *reader.chunk_index.get(hash).unwrap();
                reader.manifest().chunk_table[chunk_idx].offset
            };

            let quantum_data = shm
                .read_quantum(block_offset)
                .expect("Block should be prefetched into Quantum Buffer!");
            assert!(!quantum_data.is_empty());
        }

        // Read hello.txt
        let hello = reader.read_file("hello.txt").unwrap();
        assert_eq!(&hello, b"Hello, NRA QUANTUM SUPERPOSITION BUFFER!");

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn test_mycelium_coordination_read() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_mycelium_test");

        let mut writer = BetaWriter::new();
        writer.set_name("Beta Mycelium Test Archive");
        writer.add_file("hello.txt", b"Hello, NRA MYCELIUM COORD!")?;
        writer.save(&dir).unwrap();

        let reader1 = BetaReader::open(&dir).unwrap();
        let reader2 = BetaReader::open(&dir).unwrap();

        // If both opened successfully and use POSIX SHM, they should share the segment!
        if let (Some(shm1), Some(shm2)) = (&reader1.shm_cache, &reader2.shm_cache) {
            let dummy_offset = 99999u64;

            // Worker 1 registers decompression job
            let claim1 = shm1.try_register_decompression_job(dummy_offset);
            assert!(claim1);

            // Worker 2 tries to register same job: fails
            let claim2 = shm2.try_register_decompression_job(dummy_offset);
            assert!(!claim2);

            // Worker 1 finishes job
            shm1.finish_decompression_job(dummy_offset);

            // Worker 2 can now claim it
            let claim3 = shm2.try_register_decompression_job(dummy_offset);
            assert!(claim3);

            shm2.finish_decompression_job(dummy_offset);
        }

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn test_shm_cache_invalidation_via_uuid() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_shm_uuid_test");

        // 1. Write archive V1 with data "VERSION 1"
        {
            let mut writer = BetaWriter::new();
            writer.add_file("f1.txt", b"VERSION 1")?;
            writer.save(&dir).unwrap();
        }

        // Open with BetaReader. The block cache should cache "VERSION 1".
        let reader1 = BetaReader::open(&dir).unwrap();
        let d1 = reader1.read_file("f1.txt").unwrap();
        assert_eq!(&d1, b"VERSION 1");

        // 2. Overwrite the SAME file path with data "VERSION 2"
        {
            let mut writer = BetaWriter::new();
            writer.add_file("f1.txt", b"VERSION 2")?;
            writer.save(&dir).unwrap();
        }

        // Open again. Because of UUID block cache invalidation, we should get "VERSION 2"
        // even though the filesystem path is exactly the same!
        let reader2 = BetaReader::open(&dir).unwrap();
        let d2 = reader2.read_file("f1.txt").unwrap();
        assert_eq!(&d2, b"VERSION 2");

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn beta_dedup_identical_files() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_dedup");

        let data = vec![0x42u8; 65536]; // 64 KB

        let mut writer = BetaWriter::new();
        for i in 0..10 {
            writer.add_file(&format!("copy_{}.bin", i), &data)?;
        }
        writer.print_stats();
        writer.save(&dir).unwrap();

        let archive_size = std::fs::metadata(&dir).unwrap().len();
        let raw_size = 10 * 65536;
        eprintln!(
            "Archive: {} bytes, Raw: {} bytes, Ratio: {:.1}x",
            archive_size,
            raw_size,
            raw_size as f64 / archive_size as f64
        );
        assert!(
            archive_size < raw_size / 5,
            "Dedup should reduce size significantly"
        );

        let reader = BetaReader::open(&dir).unwrap();
        for i in 0..10 {
            let result = reader.read_file(&format!("copy_{}.bin", i)).unwrap();
            assert_eq!(result, data);
        }

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn crypto_roundtrip_beta() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_crypto");
        let key = [0x42u8; 32];

        let mut writer = BetaWriter::new();
        writer.set_encryption_key(key);
        writer.add_file("secret.txt", b"Top secret data")?;
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();
        reader.set_decryption_key(key);
        let data = reader.read_file("secret.txt").unwrap();
        assert_eq!(&data, b"Top secret data");

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn wrong_key_fails_beta() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_wrong_key");
        let key = [0x42u8; 32];
        let wrong_key = [0x00u8; 32];

        let mut writer = BetaWriter::new();
        writer.set_encryption_key(key);
        writer.add_file("secret.txt", b"Top secret data")?;
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();
        reader.set_decryption_key(wrong_key);
        let result = reader.read_file("secret.txt");
        assert!(result.is_err());

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn pack_beta_lz4_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_lz4");

        let mut writer = BetaWriter::new();
        writer.set_codec(crate::codec::Codec::Lz4);
        writer.add_file("fast.txt", b"LZ4 goes brrrrrr")?;
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();
        let data = reader.read_file("fast.txt").unwrap();
        assert_eq!(&data, b"LZ4 goes brrrrrr");

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn beta_many_small_files() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_small");

        let mut writer = BetaWriter::new();
        // 100 JSON files with common schema — should compress extremely well in solid blocks
        for i in 0..100 {
            let json = format!(
                r#"{{"id":{},"label":"class_{}","score":0.{:04},"metadata":{{"width":224,"height":224,"format":"JPEG"}}}}"#,
                i,
                i % 10,
                i * 7
            );
            writer.add_file(&format!("meta_{:04}.json", i), json.as_bytes())?;
        }
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();
        assert_eq!(reader.manifest().summary.total_files, 100);

        // Verify first and last file
        let first = reader.read_file("meta_0000.json").unwrap();
        assert!(String::from_utf8_lossy(&first).contains(r#""id":0"#));

        let last = reader.read_file("meta_0099.json").unwrap();
        assert!(String::from_utf8_lossy(&last).contains(r#""id":99"#));

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn dictionary_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_dictionary");

        let mut writer = BetaWriter::new();
        // Force legacy NRA\x02 path so dictionaries are serialized and testable
        writer.add_file(
            "multi_chunk_file.bin",
            &[0xDE, 0xAD, 0xBE, 0xEF].repeat(65536),
        )?;
        // Add a bunch of small, highly repetitive JSON files
        for i in 0..200 {
            let json = format!(
                r#"{{"id":{},"label":"class_{}","score":0.{:04},"metadata":{{"width":224,"height":224,"format":"JPEG"}}}}"#,
                i,
                i % 10,
                i * 7
            );
            writer.add_file(&format!("meta_{:04}.json", i), json.as_bytes())?;
        }

        // Train dictionary
        writer.train_dictionary(110 * 1024).unwrap();
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();
        assert!(reader.manifest().dictionary.is_some());

        // Verify decompression still works with the dictionary
        let first = reader.read_file("meta_0000.json").unwrap();
        assert!(String::from_utf8_lossy(&first).contains(r#""id":0"#));

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn test_beta_large_manifest_zstd_compression() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_large_manifest_zstd");

        let mut writer = BetaWriter::new();
        writer.set_name("Beta Zstd Test");

        // Add a larger file that gets sliced into multiple chunks by Gear CDC to force legacy fallback (NRA\x02)
        writer.add_file(
            "multi_chunk_file.bin",
            &[0xDE, 0xAD, 0xBE, 0xEF].repeat(65536),
        )?;

        // Add 100 files with long names to make manifest large enough for Zstd compression
        for i in 0..100 {
            let id = format!(
                "this_is_a_very_long_file_path_for_testing_manifest_compression_beta_format_{:04}.bin",
                i
            );
            writer.add_file(&id, format!("Data contents for block {}", i).as_bytes())?;
        }

        writer.save(&dir).unwrap();

        // Read back and check that the magic bytes on disk (after the 32-byte header) are NRA\x02
        let mut file = std::fs::File::open(&dir).unwrap();
        let mut magic = [0u8; 4];
        file.seek(std::io::SeekFrom::Start(32)).unwrap();
        file.read_exact(&mut magic).unwrap();
        assert_eq!(
            &magic, b"NRA\x02",
            "Large Beta manifest must be compressed using Zstd (NRA\\x02)"
        );

        // Verify with BetaReader
        let reader = BetaReader::open(&dir).unwrap();
        assert_eq!(reader.manifest().summary.total_files, 101);
        let multi_chunk_content = reader.read_file("multi_chunk_file.bin").unwrap();
        assert_eq!(multi_chunk_content, [0xDE, 0xAD, 0xBE, 0xEF].repeat(65536));

        for i in 0..100 {
            let id = format!(
                "this_is_a_very_long_file_path_for_testing_manifest_compression_beta_format_{:04}.bin",
                i
            );
            let content = reader.read_file(&id).unwrap();
            assert_eq!(content, format!("Data contents for block {}", i).as_bytes());
        }

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn test_prefetch_schedule_local() -> Result<(), Box<dyn std::error::Error>> {
        let dir = temp_archive_path("nra_beta_prefetch_test");

        let mut writer = BetaWriter::new();
        writer.set_name("Beta Prefetch Test");

        // Add 10 files
        for i in 0..10 {
            writer.add_file(
                &format!("file_{}.bin", i),
                format!("Content of file {}", i).as_bytes(),
            )?;
        }
        writer.save(&dir).unwrap();

        let reader = BetaReader::open(&dir).unwrap();

        // Before prefetching, block cache should be empty
        assert_eq!(reader.cache.lock().unwrap().block_cache.len(), 0);

        // Prefetch files 2, 5, 8
        let upcoming = vec!["file_2.bin", "file_5.bin", "file_8.bin"];
        reader.prefetch_schedule(&upcoming);

        // After prefetching, some blocks should be in the cache (either local or SHM)
        let local_cached = !reader.cache.lock().unwrap().block_cache.is_empty();
        let shm_cached = reader
            .shm_cache
            .as_ref()
            .map(|shm| {
                let offsets = reader.next_block_offsets(&upcoming, upcoming.len());
                offsets.iter().any(|&o| shm.contains(o))
            })
            .unwrap_or(false);
        assert!(
            local_cached || shm_cached,
            "Block cache should have prefetched blocks loaded"
        );

        // Verify we can read files normally (hits cache)
        let content_2 = reader.read_file("file_2.bin").unwrap();
        assert_eq!(content_2, b"Content of file 2");

        std::fs::remove_file(&dir).ok();
        Ok(())
    }

    #[test]
    fn test_beta_and_stream_block_alignment() -> Result<(), Box<dyn std::error::Error>> {
        use crate::stream_writer::StreamBetaWriter;
        use std::io::Cursor;

        // 1. Test BetaWriter block alignment
        {
            let dir = temp_archive_path("nra_beta_alignment");
            let mut writer = BetaWriter::new();
            writer.add_file("f1.bin", &[0x11; 1000])?; // Force a new block by adding enough data or different files (since BetaWriter packs chunks)
            // Wait, to force different blocks in BetaWriter we can let it pack multiple blocks
            // or just write a large amount of unique data.
            // Let's add 3 files of size > 4MB to get multiple solid blocks.
            writer.add_file("large1.bin", &vec![0xAA; 5 * 1024 * 1024])?;
            writer.add_file("large2.bin", &vec![0xBB; 5 * 1024 * 1024])?;
            writer.save(&dir).unwrap();

            let reader = BetaReader::open(&dir).unwrap();
            for chunk in &reader.manifest().chunk_table {
                assert_eq!(
                    chunk.offset % 4096,
                    0,
                    "BetaWriter chunk offset must be aligned to 4096: {}",
                    chunk.offset
                );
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
                sw.add_file("large.bin", &vec![0x22; 5 * 1024 * 1024])
                    .unwrap();
                sw.add_file("f2.bin", &[0x33; 1000]).unwrap();
                sw.finalize().unwrap();
            }

            let dir = temp_archive_path("nra_stream_alignment");
            std::fs::write(&dir, buf.into_inner()).unwrap();

            let reader = BetaReader::open(&dir).unwrap();
            for chunk in &reader.manifest().chunk_table {
                assert_eq!(
                    chunk.offset % 4096,
                    0,
                    "StreamBetaWriter chunk offset must be aligned to 4096: {}",
                    chunk.offset
                );
            }
            std::fs::remove_file(&dir).ok();
        }
        Ok(())
    }

    #[test]
    fn test_holographic_partial_read() -> Result<(), Box<dyn std::error::Error>> {
        let temp_dir = tempfile::tempdir().unwrap();
        let archive_path = temp_dir.path().join("holographic.nra");

        // 1. Pack some mock data
        let mut writer = crate::beta_writer::BetaWriter::new();
        writer.add_file("file1.bin", b"Hello holographic progressive loading! This is structured mock data of significant length.")?;
        writer.save(&archive_path).unwrap();

        // 2. Open and perform partial holographic reads
        let reader = BetaReader::open(&archive_path).unwrap();
        let mut buf1 = vec![0u8; 5];
        let read1 = reader.read_file_into("file1.bin", &mut buf1).unwrap();
        assert_eq!(read1, 5);
        assert_eq!(&buf1, b"Hello");

        let mut buf2 = vec![0u8; 11];
        let read2 = reader.read_file_into("file1.bin", &mut buf2).unwrap();
        assert_eq!(read2, 11);
        assert_eq!(&buf2, b"Hello holog");
        Ok(())
    }

    #[test]
    fn test_prefetch_hardware_l1() {
        let dummy_data = vec![0u8; 1024];
        let ptr = dummy_data.as_ptr();
        prefetch_data_l1(ptr);
    }

    #[test]
    fn test_holographic_semantic_fallback() -> Result<(), Box<dyn std::error::Error>> {
        let temp_dir = tempfile::tempdir().unwrap();
        let archive_path = temp_dir.path().join("holographic_fallback.nra");

        // 1. Pack files
        let mut writer = BetaWriter::new();
        // .emb обязаны быть валидным f32-представлением (длина кратна 4), QA-B1
        writer.add_file("cat.emb", b"Cat embedding data simulation content...")?;
        writer.add_file("dog.emb", b"Dog embedding data simulation content...")?;
        writer.add_file("car.emb", b"Car embedding data simulation content...")?;
        writer.save(&archive_path).unwrap();

        let reader = BetaReader::open(&archive_path).unwrap();

        // 2. Load vector index
        let mut idx = crate::vector_index::VectorIndex::new(3);
        idx.insert("cat.emb", vec![0.5, 0.0, 0.0]);
        idx.insert("dog.emb", vec![0.49, 0.01, 0.0]);
        idx.insert("car.emb", vec![0.0, 0.0, 0.8]);

        let index_bytes = idx.serialize().unwrap();
        reader.load_semantic_embeddings(&index_bytes, 3).unwrap();

        // Ordinary read_file must not silently return zeros for a missing file.
        let missing = reader.read_file("puppy.emb");
        assert!(missing.is_err());

        // Opt-in holographic API remains callable.
        let fallback_zero =
            crate::self_healing::get_holographic_fallback("puppy.emb", &reader).unwrap();
        assert_eq!(fallback_zero.len(), 1024);

        let fallback_cat =
            crate::self_healing::get_holographic_fallback("cat.emb", &reader).unwrap();
        assert_eq!(fallback_cat, b"Dog embedding data simulation content...");
        Ok(())
    }

    #[test]
    fn mutated_block_read_file_is_err_not_zeros_or_neighbor()
    -> Result<(), Box<dyn std::error::Error>> {
        let temp_dir = tempfile::tempdir().unwrap();
        let archive_path = temp_dir.path().join("mutated.nra");

        let mut writer = BetaWriter::new();
        writer.add_file("alpha.bin", b"ALPHA-PAYLOAD-UNIQUE")?;
        writer.add_file("beta.bin", b"BETA-PAYLOAD-NEIGHBOR")?;
        writer.save(&archive_path).unwrap();

        let reader = BetaReader::open(&archive_path).unwrap();
        let alpha = reader
            .manifest()
            .files
            .iter()
            .find(|f| f.id == "alpha.bin")
            .unwrap();
        let chunk = reader
            .manifest()
            .chunk_table
            .iter()
            .find(|c| c.hash == alpha.chunks[0])
            .unwrap();
        let block_offset = chunk.offset;
        drop(reader);

        {
            use std::io::{Seek, SeekFrom, Write};
            let mut raw = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&archive_path)
                .unwrap();
            raw.seek(SeekFrom::Start(block_offset)).unwrap();
            raw.write_all(b"CORRUPT-BLOCK!!!!").unwrap();
        }

        let reader = BetaReader::open(&archive_path).unwrap();
        let result = reader.read_file("alpha.bin");
        assert!(
            result.is_err(),
            "ordinary read_file must fail on mutated block"
        );
        if let Ok(bytes) = result {
            assert_ne!(bytes, vec![0u8; bytes.len()], "must not return zeros");
            assert_ne!(
                bytes, b"BETA-PAYLOAD-NEIGHBOR",
                "must not return neighbor bytes"
            );
            panic!("read_file unexpectedly succeeded");
        }

        let holographic = crate::self_healing::get_holographic_fallback("alpha.bin", &reader);
        assert!(holographic.is_ok());
        Ok(())
    }

    #[test]
    fn new_encrypted_archive_sets_crypto_version_1() -> Result<(), Box<dyn std::error::Error>> {
        let temp_dir = tempfile::tempdir().unwrap();
        let archive_path = temp_dir.path().join("crypto_v1.nra");
        let key = [0x11u8; 32];
        let mut writer = BetaWriter::new();
        writer.set_encryption_key(key);
        writer.add_file("secret.txt", b"aad-v1")?;
        writer.save(&archive_path).unwrap();

        let reader = BetaReader::open(&archive_path).unwrap();
        assert!(reader.manifest().summary.encrypted);
        assert_eq!(
            reader.manifest().summary.crypto_version,
            crypto::CRYPTO_VERSION_AAD_V1
        );
        if let Some(r) = reader.lookup_file_record("secret.txt") {
            assert_ne!(r.flags & crypto::FLAG_AAD_V1, 0);
        }
        reader.set_decryption_key(key);
        assert_eq!(reader.read_file("secret.txt").unwrap(), b"aad-v1");
        Ok(())
    }

    #[test]
    fn open_rejects_1gib_manifest_size() {
        let temp_dir = tempfile::tempdir().unwrap();
        let path = temp_dir.path().join("huge.nra");
        let mut header = crate::format::NraHeader::new(1_073_741_824, 32);
        header.manifest_size = 1_073_741_824;
        let mut bytes = header.to_bytes().to_vec();
        bytes.resize(64, 0);
        std::fs::write(&path, bytes).unwrap();
        let err = match BetaReader::open(&path) {
            Ok(_) => panic!("expected InvalidData for oversized manifest"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("manifest_size"));
    }
}
