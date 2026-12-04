use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Compression {
    None = 0,
    Zstd = 1,
    Lz4 = 2,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingSpace {
    pub id: String,
    pub model_uri: String,
    pub dimension: u16,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct FileVector {
    pub space_id: String,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRecord {
    pub id: String,
    pub offset: u64,
    pub inner_offset: u64, // Used for Chunked Solid Compression. 0 for Speed mode.
    pub compressed_size: u64,
    pub original_size: u64,
    pub crc32: u32,
    pub compression: Compression,
    pub vectors: Vec<FileVector>,
}

impl Serialize for FileRecord {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        (
            &self.id,
            self.offset,
            self.inner_offset,
            self.compressed_size,
            self.original_size,
            self.crc32,
            self.compression,
            &self.vectors,
        )
            .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for FileRecord {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct FileRecordVisitor;

        impl<'de> serde::de::Visitor<'de> for FileRecordVisitor {
            type Value = FileRecord;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("struct FileRecord as sequence or map")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let id = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let offset = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                let inner_offset = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(2, &self))?;
                let compressed_size = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(3, &self))?;
                let original_size = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(4, &self))?;
                let crc32 = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(5, &self))?;
                let compression = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(6, &self))?;
                let vectors = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(7, &self))?;

                Ok(FileRecord {
                    id,
                    offset,
                    inner_offset,
                    compressed_size,
                    original_size,
                    crc32,
                    compression,
                    vectors,
                })
            }

            fn visit_map<A>(self, map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                #[derive(Deserialize)]
                struct Helper {
                    id: String,
                    offset: u64,
                    #[serde(default)]
                    inner_offset: u64,
                    compressed_size: u64,
                    original_size: u64,
                    crc32: u32,
                    compression: Compression,
                    #[serde(default)]
                    vectors: Vec<FileVector>,
                }
                let helper =
                    Helper::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(FileRecord {
                    id: helper.id,
                    offset: helper.offset,
                    inner_offset: helper.inner_offset,
                    compressed_size: helper.compressed_size,
                    original_size: helper.original_size,
                    crc32: helper.crc32,
                    compression: helper.compression,
                    vectors: helper.vectors,
                })
            }
        }

        deserializer.deserialize_any(FileRecordVisitor)
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SummaryHeader {
    pub name: String,
    pub total_files: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct Manifest {
    pub version: String,
    pub summary: SummaryHeader,
    pub spaces: Vec<EmbeddingSpace>,
    pub files: Vec<FileRecord>,
}

impl Default for Manifest {
    fn default() -> Self {
        Self::new()
    }
}

/// Magic bytes for manifest format detection:
/// - `NRA\x01` = Raw MsgPack (v4.5+, uncompressed)
/// - `NRA\x02` = Zstd-compressed MsgPack (v1.5+, default)
/// - `{`        = Legacy JSON (v1-v4.0, auto-detected)
const MANIFEST_MAGIC_V1: &[u8; 4] = b"NRA\x01";
const MANIFEST_MAGIC_V2: &[u8; 4] = b"NRA\x02";

/// Macro implementing MessagePack serialization with Zstd compression and auto-detection.
///
/// ## On-disk format (v1.5+, `NRA\x02`):
/// ```text
/// [4 bytes: "NRA\x02"] [N bytes: zstd(msgpack(manifest))]
/// ```
///
/// ## Backward compatibility:
/// - **Write:** Always produces `NRA\x02` (Zstd-compressed MsgPack).
/// - **Read:** Auto-detects `NRA\x02` (Zstd), `NRA\x01` (raw MsgPack), or `{` (JSON).
/// - `serialize_uncompressed()` is available for tooling that needs `NRA\x01` output.
///
/// ## Offset Stabilization:
/// `serialize_for_stabilization()` returns the **raw MsgPack size** (without Zstd).
/// This size is deterministic for the same manifest data, enabling offset convergence.
/// Once converged, the final `serialize()` compresses the result with Zstd.
macro_rules! impl_manifest_serde {
    ($type:ty) => {
        impl $type {
            /// Serialize manifest to Zstd-compressed MsgPack with `NRA\x02` magic.
            ///
            /// This is the default format since v1.5. Typical compression ratio
            /// on real-world manifests (10k+ files) is 3-5x vs raw MsgPack.
            pub fn serialize(&self) -> Result<Vec<u8>, std::io::Error> {
                // 1. Serialize to MsgPack (without magic bytes)
                let msgpack_bytes = rmp_serde::to_vec(self)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

                // 2. Compress with Zstd (level 3 — good balance of speed/ratio)
                let compressed = zstd::encode_all(msgpack_bytes.as_slice(), 3)?;

                // 3. Prepend magic bytes
                let mut buf = Vec::with_capacity(4 + compressed.len());
                buf.extend_from_slice(MANIFEST_MAGIC_V2);
                buf.extend_from_slice(&compressed);
                Ok(buf)
            }

            /// Serialize to raw MsgPack with `NRA\x01` magic for offset stabilization.
            ///
            /// Unlike `serialize()`, this is **deterministic**: the same manifest
            /// data always produces the same byte output. This is critical for
            /// the iterative offset convergence algorithm in writers, because
            /// Zstd output size can oscillate when input changes slightly.
            ///
            /// The writer should call this during stabilization, then call
            /// `compress_finalized()` on the converged result.
            pub fn serialize_for_stabilization(&self) -> Result<Vec<u8>, std::io::Error> {
                let mut buf = Vec::new();
                buf.extend_from_slice(MANIFEST_MAGIC_V1);
                rmp_serde::encode::write(&mut buf, self)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
                Ok(buf)
            }

            /// Compress a previously-stabilized raw MsgPack manifest with Zstd.
            ///
            /// Takes raw bytes from `serialize_for_stabilization()` (NRA\x01 prefix)
            /// and produces NRA\x02 compressed output. The on-disk size will differ
            /// from the stabilization size, but that's OK because the header stores
            /// the actual manifest byte count.
            pub fn compress_finalized(raw_bytes: &[u8]) -> Result<Vec<u8>, std::io::Error> {
                debug_assert!(
                    raw_bytes.starts_with(MANIFEST_MAGIC_V1),
                    "compress_finalized expects NRA\\x01 input"
                );

                // Strip NRA\x01 header, compress the raw MsgPack
                let compressed = zstd::encode_all(&raw_bytes[4..], 3)?;

                let mut buf = Vec::with_capacity(4 + compressed.len());
                buf.extend_from_slice(MANIFEST_MAGIC_V2);
                buf.extend_from_slice(&compressed);
                Ok(buf)
            }

            /// Serialize manifest to uncompressed MsgPack with `NRA\x01` magic.
            ///
            /// Use this for backward compatibility testing or when Zstd
            /// overhead is undesirable (e.g., tiny manifests < 256 bytes).
            pub fn serialize_uncompressed(&self) -> Result<Vec<u8>, std::io::Error> {
                self.serialize_for_stabilization()
            }

            /// Deserialize manifest with auto-detection of format.
            ///
            /// Supported formats (checked in order):
            /// 1. `NRA\x02` — Zstd-compressed MsgPack (v1.5+)
            /// 2. `NRA\x01` — Raw MsgPack (v4.5-v1.4)
            /// 3. `{`       — Legacy JSON (v1-v4.0)
            pub fn deserialize(data: &[u8]) -> Result<Self, std::io::Error> {
                use std::io::Read;
                if data.starts_with(MANIFEST_MAGIC_V2) {
                    // v1.5+: Zstd-compressed MsgPack.
                    // Потоковая распаковка с жёстким лимитом: zstd-бомба в 32 КБ
                    // не должна разворачиваться в гигабайты до ошибки парсинга (F004).
                    use crate::limits::MAX_MANIFEST_DECOMPRESSED;
                    let decoder = zstd::stream::Decoder::new(&data[4..])?;
                    // +1 байт: чтобы отличить ровно-лимитный манифест от переполнения
                    let mut limited = decoder.take(MAX_MANIFEST_DECOMPRESSED + 1);
                    let mut decompressed = Vec::new();
                    limited
                        .read_to_end(&mut decompressed)
                        .map_err(|e| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                format!("Zstd manifest decompression failed: {}", e),
                            )
                        })?;
                    if decompressed.len() as u64 > MAX_MANIFEST_DECOMPRESSED {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!(
                                "decompressed manifest exceeds MAX_MANIFEST_DECOMPRESSED ({MAX_MANIFEST_DECOMPRESSED} bytes)"
                            ),
                        ));
                    }
                    rmp_serde::from_slice(&decompressed)
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
                } else if data.starts_with(MANIFEST_MAGIC_V1) {
                    // v4.5+: Raw MsgPack (uncompressed)
                    rmp_serde::from_slice(&data[4..])
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
                } else if data.first() == Some(&b'{') {
                    // Legacy JSON manifest (v1-v4.0)
                    serde_json::from_slice(data)
                        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
                } else {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "Unknown manifest format: expected NRA\\x01, NRA\\x02, or JSON",
                    ))
                }
            }
        }
    };
}

impl Manifest {
    pub fn new() -> Self {
        Self {
            version: "2.0.0".to_string(),
            summary: SummaryHeader {
                name: "NRA Dataset".to_string(),
                total_files: 0,
            },
            spaces: Vec::new(),
            files: Vec::new(),
        }
    }
}

impl_manifest_serde!(Manifest);

// ============================================================
// NRA BETA: Dedup-aware Manifest Structures
// ============================================================

/// A unique chunk stored in the archive's data section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BetaChunkRecord {
    /// BLAKE3 hash of the chunk
    pub hash: [u8; 32],
    /// Absolute byte offset of the compressed block in the archive
    pub offset: u64,
    /// Size of the compressed block data (shared by all chunks in the same block)
    pub compressed_size: u64,
    /// Size of the original (uncompressed) chunk data
    pub original_size: u64,
    /// Offset of this chunk within the decompressed block
    pub inner_offset: u64,
    /// CRC32 of the compressed block data (for integrity verification)
    pub crc32: u32,
}

impl Serialize for BetaChunkRecord {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        (
            &self.hash,
            self.offset,
            self.compressed_size,
            self.original_size,
            self.inner_offset,
            self.crc32,
        )
            .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for BetaChunkRecord {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct BetaChunkRecordVisitor;

        impl<'de> serde::de::Visitor<'de> for BetaChunkRecordVisitor {
            type Value = BetaChunkRecord;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("struct BetaChunkRecord as sequence or map")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let hash = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let offset = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                let compressed_size = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(2, &self))?;
                let original_size = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(3, &self))?;
                let inner_offset = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(4, &self))?;
                let crc32 = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(5, &self))?;

                Ok(BetaChunkRecord {
                    hash,
                    offset,
                    compressed_size,
                    original_size,
                    inner_offset,
                    crc32,
                })
            }

            fn visit_map<A>(self, map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                #[derive(Deserialize)]
                struct Helper {
                    hash: [u8; 32],
                    offset: u64,
                    compressed_size: u64,
                    original_size: u64,
                    #[serde(default)]
                    inner_offset: u64,
                    crc32: u32,
                }
                let helper =
                    Helper::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(BetaChunkRecord {
                    hash: helper.hash,
                    offset: helper.offset,
                    compressed_size: helper.compressed_size,
                    original_size: helper.original_size,
                    inner_offset: helper.inner_offset,
                    crc32: helper.crc32,
                })
            }
        }

        deserializer.deserialize_any(BetaChunkRecordVisitor)
    }
}

/// A file described as a "recipe" of chunk references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BetaFileRecord {
    /// File identifier (e.g., "sample_00001.png")
    pub id: String,
    /// Total original (uncompressed) size of the file
    pub original_size: u64,
    /// Ordered list of chunk hashes that compose this file
    pub chunks: Vec<[u8; 32]>,
}

impl Serialize for BetaFileRecord {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        (&self.id, self.original_size, &self.chunks).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for BetaFileRecord {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct BetaFileRecordVisitor;

        impl<'de> serde::de::Visitor<'de> for BetaFileRecordVisitor {
            type Value = BetaFileRecord;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("struct BetaFileRecord as sequence or map")
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let id = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let original_size = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                let chunks = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(2, &self))?;

                Ok(BetaFileRecord {
                    id,
                    original_size,
                    chunks,
                })
            }

            fn visit_map<A>(self, map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                #[derive(Deserialize)]
                struct Helper {
                    id: String,
                    original_size: u64,
                    chunks: Vec<[u8; 32]>,
                }
                let helper =
                    Helper::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(BetaFileRecord {
                    id: helper.id,
                    original_size: helper.original_size,
                    chunks: helper.chunks,
                })
            }
        }

        deserializer.deserialize_any(BetaFileRecordVisitor)
    }
}

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

pub fn generate_uuid() -> [u8; 16] {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut hasher = blake3::Hasher::new();
    hasher.update(&now.to_le_bytes());
    hasher.update(&count.to_le_bytes());
    let hash = hasher.finalize();
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&hash.as_bytes()[0..16]);
    uuid
}

fn generate_default_uuid() -> [u8; 16] {
    [0u8; 16]
}

/// BETA Manifest: stores chunk table + file recipes.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BetaManifest {
    pub version: String,
    pub summary: BetaSummary,
    pub chunk_table: Vec<BetaChunkRecord>,
    pub files: Vec<BetaFileRecord>,
    #[serde(default)]
    pub dictionary: Option<String>,
    #[serde(default = "generate_default_uuid")]
    pub uuid: [u8; 16],
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BetaSummary {
    pub name: String,
    pub total_files: u64,
    pub total_chunks: u64,
    pub dedup_ratio: f64,
    pub total_original_bytes: u64,
    pub total_stored_bytes: u64,
    #[serde(default)]
    pub encrypted: bool,
    /// 0 = legacy empty AAD; 1 = AAD v1 (`NRA1||uuid||offset`).
    #[serde(default)]
    pub crypto_version: u8,
}

impl Default for BetaManifest {
    fn default() -> Self {
        Self::new()
    }
}

impl BetaManifest {
    pub fn new() -> Self {
        Self {
            version: "3.0.0-beta".to_string(),
            summary: BetaSummary {
                name: "NRA BETA Dataset".to_string(),
                total_files: 0,
                total_chunks: 0,
                dedup_ratio: 1.0,
                total_original_bytes: 0,
                total_stored_bytes: 0,
                encrypted: false,
                crypto_version: 0,
            },
            chunk_table: Vec::new(),
            files: Vec::new(),
            dictionary: None,
            uuid: generate_uuid(),
        }
    }
}

impl_manifest_serde!(BetaManifest);

pub const MANIFEST_MAGIC_V3: &[u8; 4] = b"NRA\x03";
pub const MANIFEST_MAGIC_V4: &[u8; 4] = b"NRA\x04";
pub const MANIFEST_MAGIC_V5: &[u8; 4] = b"NRA\x05";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct FlatFileRecord {
    pub hash: [u8; 32],
    pub block_offset: u64,
    pub inner_offset: u32,
    pub original_size: u32,
    pub compressed_size: u32,
    pub crc32: u32,
    pub flags: u32,
    pub string_offset: u32,
}

// Compile-time static assertions to guarantee FlatFileRecord is exactly 64 bytes
const _: () = {
    let _ = [()];
    let _ = std::mem::size_of::<FlatFileRecord>() - 64;
    let _ = 64 - std::mem::size_of::<FlatFileRecord>();
};

#[derive(Debug, Clone)]
pub struct FlatManifest {
    pub total_files: u32,
    pub total_chunks: u32,
    pub total_original_bytes: u64,
    pub total_stored_bytes: u64,
    pub records: Vec<FlatFileRecord>,
    pub string_table: Vec<u8>,
    pub uuid: [u8; 16],
}

impl FlatManifest {
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        // 1. Magic (Default to V5 for new archives with Bloom filter)
        buf.extend_from_slice(MANIFEST_MAGIC_V5);
        // 2. Summary header
        buf.extend_from_slice(&self.total_files.to_le_bytes());
        buf.extend_from_slice(&self.total_chunks.to_le_bytes());
        buf.extend_from_slice(&self.total_original_bytes.to_le_bytes());
        buf.extend_from_slice(&self.total_stored_bytes.to_le_bytes());
        let records_size = (self.records.len() * 64) as u32;
        buf.extend_from_slice(&records_size.to_le_bytes());
        // 3. UUID (16 bytes)
        buf.extend_from_slice(&self.uuid);
        // 4. Padding for header to be exactly 64 bytes
        buf.extend_from_slice(&[0u8; 16]);

        // 5. Header Bloom Filter (8KB / 65536 bits)
        let mut bloom_filter = vec![0u8; 8192];
        for rec in &self.records {
            if let Some(name) = Self::get_string_from_table(&self.string_table, rec.string_offset) {
                let hash_val = blake3::hash(name.as_bytes());
                let bytes = hash_val.as_bytes();
                let h1 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
                let h2 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
                let idx1 = (h1 % 65536) as usize;
                let idx2 = (h2 % 65536) as usize;
                bloom_filter[idx1 / 8] |= 1 << (idx1 % 8);
                bloom_filter[idx2 / 8] |= 1 << (idx2 % 8);
            }
        }
        buf.extend_from_slice(&bloom_filter);

        // 6. Records (each is 64 bytes aligned)
        let records_bytes = unsafe {
            std::slice::from_raw_parts(self.records.as_ptr() as *const u8, self.records.len() * 64)
        };
        buf.extend_from_slice(records_bytes);

        // 7. String table
        buf.extend_from_slice(&self.string_table);

        buf
    }

    pub fn get_string_from_table(table: &[u8], offset: u32) -> Option<&str> {
        let start = offset as usize;
        if start >= table.len() {
            return None;
        }
        let mut end = start;
        while end < table.len() && table[end] != 0 {
            end += 1;
        }
        std::str::from_utf8(&table[start..end]).ok()
    }

    pub fn deserialize(buf: &[u8]) -> Result<Self, std::io::Error> {
        use crate::limits::{self, MAX_MANIFEST_BYTES, MAX_PATH};

        if buf.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Flat manifest exceeds MAX_MANIFEST_BYTES",
            ));
        }
        if buf.len() < 48 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Flat manifest too short",
            ));
        }
        let is_v5 = buf.starts_with(MANIFEST_MAGIC_V5);
        let is_v4 = buf.starts_with(MANIFEST_MAGIC_V4);
        let is_v3 = buf.starts_with(MANIFEST_MAGIC_V3);
        if !is_v3 && !is_v4 && !is_v5 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid flat manifest magic",
            ));
        }
        let header_offset: usize = if is_v5 {
            8256
        } else if is_v4 {
            64
        } else {
            48
        };
        let record_size = if is_v4 || is_v5 { 64 } else { 72 };

        let total_files = limits::read_u32_le(buf, 4)?;
        let total_chunks = limits::read_u32_le(buf, 8)?;
        let total_original_bytes = limits::read_u64_le(buf, 12)?;
        let total_stored_bytes = limits::read_u64_le(buf, 20)?;
        let records_size = limits::read_u32_le(buf, 28)? as usize;
        if records_size as u64 > MAX_MANIFEST_BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Flat manifest records_size exceeds MAX_MANIFEST_BYTES",
            ));
        }
        let uuid = limits::read_array::<16>(buf, 32)?;

        let records_end = header_offset.checked_add(records_size).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Flat manifest records overflow",
            )
        })?;
        if buf.len() < records_end {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Flat manifest truncated",
            ));
        }
        if record_size == 0 || !records_size.is_multiple_of(record_size) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Flat manifest records_size is not a multiple of record size",
            ));
        }

        let num_records = records_size / record_size;
        let mut records = Vec::new();
        records.try_reserve(num_records).map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Flat manifest record count too large to allocate",
            )
        })?;

        for i in 0..num_records {
            let offset = header_offset + i * record_size;
            let hash = limits::read_array::<32>(buf, offset)?;
            let block_offset = limits::read_u64_le(buf, offset + 32)?;
            let inner_offset = limits::read_u32_le(buf, offset + 40)?;
            let original_size = limits::read_u32_le(buf, offset + 44)?;
            let compressed_size = limits::read_u32_le(buf, offset + 48)?;
            let crc32 = limits::read_u32_le(buf, offset + 52)?;
            let flags = limits::read_u32_le(buf, offset + 56)?;
            let string_offset = limits::read_u32_le(buf, offset + 60)?;

            records.push(FlatFileRecord {
                hash,
                block_offset,
                inner_offset,
                original_size,
                compressed_size,
                crc32,
                flags,
                string_offset,
            });
        }

        let string_table = buf[records_end..].to_vec();
        if string_table.len() > MAX_MANIFEST_BYTES as usize {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Flat manifest string table exceeds MAX_MANIFEST_BYTES",
            ));
        }
        if string_table.iter().filter(|&&b| b == 0).count() > 0 {
            for name in string_table.split(|b| *b == 0) {
                if name.len() > MAX_PATH {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "Flat manifest path exceeds MAX_PATH",
                    ));
                }
            }
        }

        Ok(Self {
            total_files,
            total_chunks,
            total_original_bytes,
            total_stored_bytes,
            records,
            string_table,
            uuid,
        })
    }

    /// Zero-copy lookup of a file record by file ID in a raw manifest buffer.
    pub fn lookup_raw(buf: &[u8], file_id: &str) -> Option<FlatFileRecord> {
        if buf.len() < 48 {
            return None;
        }
        let is_v5 = buf.starts_with(MANIFEST_MAGIC_V5);
        let is_v4 = buf.starts_with(MANIFEST_MAGIC_V4);

        if is_v5 {
            if buf.len() < 8256 {
                return None;
            }
            let bloom_filter = &buf[64..8256];
            let hash_val = blake3::hash(file_id.as_bytes());
            let bytes = hash_val.as_bytes();
            let h1 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
            let h2 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
            let idx1 = (h1 % 65536) as usize;
            let idx2 = (h2 % 65536) as usize;
            if (bloom_filter[idx1 / 8] & (1 << (idx1 % 8))) == 0
                || (bloom_filter[idx2 / 8] & (1 << (idx2 % 8))) == 0
            {
                return None; // Guaranteed not present!
            }
        }

        let header_offset = if is_v5 {
            8256
        } else if is_v4 {
            64
        } else {
            48
        };
        let record_size = if is_v4 || is_v5 { 64 } else { 72 };

        let records_size = u32::from_le_bytes(buf[28..32].try_into().unwrap()) as usize;
        if buf.len() < header_offset + records_size {
            return None;
        }

        let num_records = records_size / record_size;

        let mut low = 0;
        let mut high = num_records;
        while low < high {
            let mid = (low + high) / 2;
            let record_offset = header_offset + mid * record_size;

            // Read string_offset to fetch the file ID
            let string_offset_bytes = buf[record_offset + 60..record_offset + 64]
                .try_into()
                .unwrap();
            let string_offset = u32::from_le_bytes(string_offset_bytes);

            if let Some(name) = Self::get_string_raw(buf, string_offset) {
                match name.cmp(file_id) {
                    std::cmp::Ordering::Equal => {
                        let hash: [u8; 32] =
                            buf[record_offset..record_offset + 32].try_into().unwrap();
                        let block_offset = u64::from_le_bytes(
                            buf[record_offset + 32..record_offset + 40]
                                .try_into()
                                .unwrap(),
                        );
                        let inner_offset = u32::from_le_bytes(
                            buf[record_offset + 40..record_offset + 44]
                                .try_into()
                                .unwrap(),
                        );
                        let original_size = u32::from_le_bytes(
                            buf[record_offset + 44..record_offset + 48]
                                .try_into()
                                .unwrap(),
                        );
                        let compressed_size = u32::from_le_bytes(
                            buf[record_offset + 48..record_offset + 52]
                                .try_into()
                                .unwrap(),
                        );
                        let crc32 = u32::from_le_bytes(
                            buf[record_offset + 52..record_offset + 56]
                                .try_into()
                                .unwrap(),
                        );
                        let flags = u32::from_le_bytes(
                            buf[record_offset + 56..record_offset + 60]
                                .try_into()
                                .unwrap(),
                        );

                        return Some(FlatFileRecord {
                            hash,
                            block_offset,
                            inner_offset,
                            original_size,
                            compressed_size,
                            crc32,
                            flags,
                            string_offset,
                        });
                    }
                    std::cmp::Ordering::Less => low = mid + 1,
                    std::cmp::Ordering::Greater => high = mid,
                }
            } else {
                return None;
            }
        }
        None
    }

    /// Extract a file ID string from the raw manifest buffer at a given string_offset.
    pub fn get_string_raw(buf: &[u8], string_offset: u32) -> Option<&str> {
        if buf.len() < 48 {
            return None;
        }
        let is_v5 = buf.starts_with(MANIFEST_MAGIC_V5);
        let is_v4 = buf.starts_with(MANIFEST_MAGIC_V4);
        let header_offset = if is_v5 {
            8256
        } else if is_v4 {
            64
        } else {
            48
        };

        let records_size = u32::from_le_bytes(buf[28..32].try_into().unwrap()) as usize;
        let string_table_start = header_offset + records_size;
        let offset = string_table_start + string_offset as usize;
        if offset >= buf.len() {
            return None;
        }
        let table_slice = &buf[offset..];
        let null_pos = table_slice.iter().position(|&b| b == 0)?;
        std::str::from_utf8(&table_slice[..null_pos]).ok()
    }

    pub fn to_beta_manifest(&self) -> BetaManifest {
        let mut manifest = BetaManifest::new();
        manifest.summary.total_files = self.total_files as u64;
        manifest.summary.total_chunks = self.total_chunks as u64;
        manifest.summary.total_original_bytes = self.total_original_bytes;
        manifest.summary.total_stored_bytes = self.total_stored_bytes;
        manifest.uuid = self.uuid;

        let mut chunks = HashMap::new();
        let serialized = self.serialize();
        let mut any_encrypted = false;
        let mut any_aad_v1 = false;

        for r in &self.records {
            if (r.flags & crate::crypto::FLAG_ENCRYPTED) != 0 {
                any_encrypted = true;
            }
            if (r.flags & crate::crypto::FLAG_AAD_V1) != 0 {
                any_aad_v1 = true;
            }
            let chunk = BetaChunkRecord {
                hash: r.hash,
                offset: r.block_offset,
                compressed_size: r.compressed_size as u64,
                original_size: r.original_size as u64,
                inner_offset: r.inner_offset as u64,
                crc32: r.crc32,
            };
            chunks.insert(r.hash, chunk);

            if let Some(file_id) = Self::get_string_raw(&serialized, r.string_offset) {
                manifest.files.push(BetaFileRecord {
                    id: file_id.to_string(),
                    original_size: r.original_size as u64,
                    chunks: vec![r.hash],
                });
            }
        }
        manifest.summary.encrypted = any_encrypted;
        manifest.summary.crypto_version = if any_aad_v1 {
            crate::crypto::CRYPTO_VERSION_AAD_V1
        } else {
            0
        };
        manifest.chunk_table = chunks.into_values().collect();
        manifest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_manifest_roundtrip() {
        let mut string_table = Vec::new();
        let s1 = "file_1.png\0";
        let s2 = "sub/file_2.jpg\0";
        let offset1 = string_table.len() as u32;
        string_table.extend_from_slice(s1.as_bytes());
        let offset2 = string_table.len() as u32;
        string_table.extend_from_slice(s2.as_bytes());

        let r1 = FlatFileRecord {
            hash: [1u8; 32],
            block_offset: 1024,
            inner_offset: 0,
            original_size: 50000,
            compressed_size: 25000,
            crc32: 12345,
            flags: 1, // Zstd
            string_offset: offset1,
        };

        let r2 = FlatFileRecord {
            hash: [2u8; 32],
            block_offset: 4096,
            inner_offset: 100,
            original_size: 80000,
            compressed_size: 30000,
            crc32: 67890,
            flags: 2, // Lz4
            string_offset: offset2,
        };

        let manifest = FlatManifest {
            total_files: 2,
            total_chunks: 2,
            total_original_bytes: 130000,
            total_stored_bytes: 55000,
            records: vec![r1, r2],
            string_table,
            uuid: [9u8; 16],
        };

        let serialized = manifest.serialize();
        assert_eq!(&serialized[..4], b"NRA\x05");

        let deserialized = FlatManifest::deserialize(&serialized).unwrap();
        assert_eq!(deserialized.total_files, 2);
        assert_eq!(deserialized.records[0].original_size, 50000);
        assert_eq!(deserialized.records[1].compressed_size, 30000);

        // Test zero-copy lookup
        let found1 = FlatManifest::lookup_raw(&serialized, "file_1.png").unwrap();
        assert_eq!(found1.block_offset, 1024);
        assert_eq!(found1.string_offset, offset1);

        let found2 = FlatManifest::lookup_raw(&serialized, "sub/file_2.jpg").unwrap();
        assert_eq!(found2.block_offset, 4096);
        assert_eq!(found2.string_offset, offset2);

        assert!(FlatManifest::lookup_raw(&serialized, "not_found.png").is_none());

        // Test string extraction
        let name1 = FlatManifest::get_string_raw(&serialized, found1.string_offset).unwrap();
        assert_eq!(name1, "file_1.png");

        let name2 = FlatManifest::get_string_raw(&serialized, found2.string_offset).unwrap();
        assert_eq!(name2, "sub/file_2.jpg");
    }

    #[test]
    fn flat_manifest_v3_backward_compat() {
        // Manually build a V3 serialized manifest buffer (72-byte records, 48-byte header offset)
        let mut buf = Vec::new();
        // 1. Magic
        buf.extend_from_slice(MANIFEST_MAGIC_V3);
        // 2. total_files (2), total_chunks (2)
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        // 3. original_bytes (130000), stored_bytes (55000)
        buf.extend_from_slice(&130000u64.to_le_bytes());
        buf.extend_from_slice(&55000u64.to_le_bytes());
        // 4. records_size (2 * 72 = 144)
        buf.extend_from_slice(&144u32.to_le_bytes());
        // 5. UUID (16 bytes)
        buf.extend_from_slice(&[9u8; 16]);

        assert_eq!(buf.len(), 48);

        // Record 1 (72 bytes)
        // hash: 32 bytes
        buf.extend_from_slice(&[1u8; 32]);
        // block_offset: 8 bytes
        buf.extend_from_slice(&1024u64.to_le_bytes());
        // inner_offset: 4 bytes
        buf.extend_from_slice(&0u32.to_le_bytes());
        // original_size: 4 bytes
        buf.extend_from_slice(&50000u32.to_le_bytes());
        // compressed_size: 4 bytes
        buf.extend_from_slice(&25000u32.to_le_bytes());
        // crc32: 4 bytes
        buf.extend_from_slice(&12345u32.to_le_bytes());
        // flags: 4 bytes
        buf.extend_from_slice(&1u32.to_le_bytes());
        // string_offset: 4 bytes (offset 0 in string table)
        buf.extend_from_slice(&0u32.to_le_bytes());
        // _padding: 4 bytes + compiler padding: 4 bytes = 8 bytes total trailing zeros
        buf.extend_from_slice(&[0u8; 8]);

        // Record 2 (72 bytes)
        // hash: 32 bytes
        buf.extend_from_slice(&[2u8; 32]);
        // block_offset: 8 bytes
        buf.extend_from_slice(&4096u64.to_le_bytes());
        // inner_offset: 4 bytes
        buf.extend_from_slice(&100u32.to_le_bytes());
        // original_size: 4 bytes
        buf.extend_from_slice(&80000u32.to_le_bytes());
        // compressed_size: 4 bytes
        buf.extend_from_slice(&30000u32.to_le_bytes());
        // crc32: 4 bytes
        buf.extend_from_slice(&67890u32.to_le_bytes());
        // flags: 4 bytes
        buf.extend_from_slice(&2u32.to_le_bytes());
        // string_offset: 4 bytes (offset 11 in string table)
        buf.extend_from_slice(&11u32.to_le_bytes());
        // _padding: 4 bytes + compiler padding: 4 bytes = 8 bytes total trailing zeros
        buf.extend_from_slice(&[0u8; 8]);

        // String Table
        buf.extend_from_slice(b"file_1.png\0sub/file_2.jpg\0");

        // Deserialize
        let deserialized = FlatManifest::deserialize(&buf).unwrap();
        assert_eq!(deserialized.total_files, 2);
        assert_eq!(deserialized.records.len(), 2);
        assert_eq!(deserialized.records[0].original_size, 50000);
        assert_eq!(deserialized.records[1].compressed_size, 30000);

        // Zero-copy lookup
        let found1 = FlatManifest::lookup_raw(&buf, "file_1.png").unwrap();
        assert_eq!(found1.block_offset, 1024);
        assert_eq!(found1.string_offset, 0);

        let found2 = FlatManifest::lookup_raw(&buf, "sub/file_2.jpg").unwrap();
        assert_eq!(found2.block_offset, 4096);
        assert_eq!(found2.string_offset, 11);

        assert!(FlatManifest::lookup_raw(&buf, "not_found.png").is_none());
    }

    // ==================== Manifest (v1/v2 format) ====================

    #[test]
    fn manifest_zstd_roundtrip() {
        let mut m = Manifest::new();
        m.summary.name = "Test Dataset".to_string();
        m.summary.total_files = 42;
        for i in 0..42 {
            m.files.push(FileRecord {
                id: format!("file_{:04}.bin", i),
                offset: 1000 + i * 4096,
                inner_offset: 0,
                compressed_size: 3500,
                original_size: 4096,
                crc32: 0xDEADBEEF,
                compression: Compression::Zstd,
                vectors: Vec::new(),
            });
        }

        let serialized = m.serialize().unwrap();
        // Must start with NRA\x02 (Zstd-compressed)
        assert_eq!(
            &serialized[..4],
            b"NRA\x02",
            "Default serialize must use NRA\\x02"
        );

        let deserialized = Manifest::deserialize(&serialized).unwrap();
        assert_eq!(deserialized.summary.name, "Test Dataset");
        assert_eq!(deserialized.summary.total_files, 42);
        assert_eq!(deserialized.files.len(), 42);
        assert_eq!(deserialized.files[0].id, "file_0000.bin");
        assert_eq!(deserialized.files[41].offset, 1000 + 41 * 4096);
    }

    #[test]
    fn manifest_uncompressed_roundtrip() {
        let mut m = Manifest::new();
        m.summary.total_files = 5;

        let serialized = m.serialize_uncompressed().unwrap();
        assert_eq!(
            &serialized[..4],
            b"NRA\x01",
            "Uncompressed must use NRA\\x01"
        );

        let deserialized = Manifest::deserialize(&serialized).unwrap();
        assert_eq!(deserialized.summary.total_files, 5);
    }

    #[test]
    fn manifest_backward_compat_v1() {
        // Simulate a v4.5 archive with NRA\x01 (raw MsgPack)
        let m = Manifest::new();
        let v1_bytes = m.serialize_uncompressed().unwrap();

        // Must be readable by the new deserializer
        let deserialized = Manifest::deserialize(&v1_bytes).unwrap();
        assert_eq!(deserialized.version, "2.0.0");
    }

    #[test]
    fn manifest_backward_compat_json() {
        let json = r#"{"version":"1.0.0","summary":{"name":"Legacy","total_files":3},"spaces":[],"files":[]}"#;
        let deserialized = Manifest::deserialize(json.as_bytes()).unwrap();
        assert_eq!(deserialized.version, "1.0.0");
        assert_eq!(deserialized.summary.name, "Legacy");
    }

    #[test]
    fn manifest_unknown_format_rejected() {
        let garbage = b"GARBAGE_DATA_NOT_NRA";
        let result = Manifest::deserialize(garbage);
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("Unknown manifest format"),
            "Error: {}",
            err_msg
        );
    }

    // ==================== BetaManifest ====================

    #[test]
    fn beta_manifest_zstd_roundtrip() {
        let mut m = BetaManifest::new();
        m.summary.total_files = 100;
        m.summary.total_chunks = 500;
        m.summary.dedup_ratio = 2.5;
        m.summary.total_original_bytes = 1_000_000;
        m.summary.total_stored_bytes = 400_000;

        for i in 0..500u64 {
            let mut hash = [0u8; 32];
            hash[24..32].copy_from_slice(&i.to_be_bytes());
            m.chunk_table.push(BetaChunkRecord {
                hash,
                offset: 32 + i * 4096,
                compressed_size: 3800,
                original_size: 4096,
                inner_offset: 0,
                crc32: 0xCAFEBABE,
            });
        }

        for i in 0..100u64 {
            m.files.push(BetaFileRecord {
                id: format!("sample_{:05}.png", i),
                original_size: 20480,
                chunks: (i * 5..(i + 1) * 5)
                    .map(|c| {
                        let mut hash = [0u8; 32];
                        hash[24..32].copy_from_slice(&c.to_be_bytes());
                        hash
                    })
                    .collect(),
            });
        }

        let serialized = m.serialize().unwrap();
        assert_eq!(&serialized[..4], b"NRA\x02");

        // Compression should actually shrink the manifest
        let uncompressed = m.serialize_uncompressed().unwrap();
        assert!(
            serialized.len() < uncompressed.len(),
            "Zstd must compress: {} vs {} bytes",
            serialized.len(),
            uncompressed.len()
        );

        let deserialized = BetaManifest::deserialize(&serialized).unwrap();
        assert_eq!(deserialized.summary.total_files, 100);
        assert_eq!(deserialized.chunk_table.len(), 500);
        assert_eq!(deserialized.files.len(), 100);
        let mut expected_hash = [0u8; 32];
        expected_hash[24..32].copy_from_slice(&0u64.to_be_bytes());
        assert_eq!(deserialized.chunk_table[0].hash, expected_hash);
        assert_eq!(deserialized.files[99].id, "sample_00099.png");
    }

    #[test]
    fn beta_manifest_backward_compat_v1() {
        let m = BetaManifest::new();
        let v1_bytes = m.serialize_uncompressed().unwrap();
        let deserialized = BetaManifest::deserialize(&v1_bytes).unwrap();
        assert_eq!(deserialized.version, "3.0.0-beta");
    }

    #[test]
    fn beta_manifest_with_dictionary() {
        let mut m = BetaManifest::new();
        m.dictionary = Some("base64_encoded_dict_placeholder".to_string());
        m.summary.total_files = 1;

        let serialized = m.serialize().unwrap();
        let deserialized = BetaManifest::deserialize(&serialized).unwrap();
        assert_eq!(
            deserialized.dictionary.as_deref(),
            Some("base64_encoded_dict_placeholder")
        );
    }

    // ==================== Stress Test: Giant Manifest ====================

    #[test]
    fn stress_test_giant_manifest_50k_files() {
        // Simulates a real-world dataset: 50,000 files, 25,000 unique chunks
        // This tests:
        // 1. Zstd compression ratio on large manifests
        // 2. Serialization/deserialization correctness at scale
        // 3. That offset values survive roundtrip without data loss

        let num_files = 50_000u64;
        let num_chunks = 25_000u64;

        let mut m = BetaManifest::new();
        m.summary.name = "ImageNet-1k-Subset".to_string();
        m.summary.total_files = num_files;
        m.summary.total_chunks = num_chunks;
        m.summary.dedup_ratio = 1.8;
        m.summary.total_original_bytes = num_files * 150_000; // ~150 KB avg
        m.summary.total_stored_bytes = num_chunks * 100_000; // ~100 KB avg compressed
        m.summary.encrypted = false;

        // Generate chunk table with realistic offsets
        let mut offset = 32u64 + 500_000; // after header + manifest
        for i in 0..num_chunks {
            let compressed_size = 50_000 + (i % 100) * 1000; // vary 50-150 KB
            let val = i.wrapping_mul(0x1234567890ABCDEFu64).wrapping_add(i);
            let mut hash = [0u8; 32];
            hash[0..8].copy_from_slice(&val.to_be_bytes());
            m.chunk_table.push(BetaChunkRecord {
                hash,
                offset,
                compressed_size,
                original_size: compressed_size * 2,
                inner_offset: (i % 5) * 10000,
                crc32: (i as u32).wrapping_mul(0x811C9DC5),
            });
            offset += compressed_size;
        }

        // Generate file records (2 chunks per file average)
        for i in 0..num_files {
            let num_file_chunks = 1 + (i % 3) as usize; // 1-3 chunks
            let chunks: Vec<[u8; 32]> = (0..num_file_chunks)
                .map(|c| {
                    let chunk_idx = (i * 2 + c as u64) % num_chunks;
                    let val = chunk_idx
                        .wrapping_mul(0x1234567890ABCDEFu64)
                        .wrapping_add(chunk_idx);
                    let mut hash = [0u8; 32];
                    hash[0..8].copy_from_slice(&val.to_be_bytes());
                    hash
                })
                .collect();
            m.files.push(BetaFileRecord {
                id: format!("train/class_{:04}/img_{:06}.jpg", i % 1000, i),
                original_size: 150_000 + (i % 50) * 1000,
                chunks,
            });
        }

        // Serialize (compressed)
        let compressed = m.serialize().unwrap();
        let uncompressed = m.serialize_uncompressed().unwrap();

        let ratio = uncompressed.len() as f64 / compressed.len() as f64;
        eprintln!(
            "Stress test: {} files, {} chunks | Uncompressed: {} bytes | Compressed: {} bytes | Ratio: {:.2}x",
            num_files,
            num_chunks,
            uncompressed.len(),
            compressed.len(),
            ratio
        );

        // Zstd should compress at least 2x on this highly structured data
        assert!(
            ratio > 2.0,
            "Expected compression ratio > 2x, got {:.2}x (compressed: {}, uncompressed: {})",
            ratio,
            compressed.len(),
            uncompressed.len()
        );

        // Roundtrip: deserialize and verify every field
        let deserialized = BetaManifest::deserialize(&compressed).unwrap();
        assert_eq!(deserialized.summary.name, "ImageNet-1k-Subset");
        assert_eq!(deserialized.summary.total_files, num_files);
        assert_eq!(deserialized.summary.total_chunks, num_chunks);
        assert_eq!(deserialized.chunk_table.len(), num_chunks as usize);
        assert_eq!(deserialized.files.len(), num_files as usize);

        // Verify first and last chunk offsets survived roundtrip
        assert_eq!(deserialized.chunk_table[0].offset, m.chunk_table[0].offset);
        assert_eq!(
            deserialized.chunk_table[num_chunks as usize - 1].offset,
            m.chunk_table[num_chunks as usize - 1].offset
        );

        // Verify last file record
        let last_file = &deserialized.files[num_files as usize - 1];
        assert_eq!(
            last_file.id,
            format!(
                "train/class_{:04}/img_{:06}.jpg",
                (num_files - 1) % 1000,
                num_files - 1
            )
        );

        // Verify CRC32 integrity on random samples
        for i in [0, 100, 5000, 12345, 24999] {
            assert_eq!(
                deserialized.chunk_table[i].crc32, m.chunk_table[i].crc32,
                "CRC32 mismatch at chunk {}",
                i
            );
            assert_eq!(
                deserialized.chunk_table[i].inner_offset, m.chunk_table[i].inner_offset,
                "inner_offset mismatch at chunk {}",
                i
            );
        }
    }

    // ==================== Stress Test: Offset Convergence ====================

    #[test]
    fn stress_test_offset_convergence() {
        // Tests that offset stabilization converges using raw MsgPack
        // (serialize_for_stabilization), matching the algorithm in
        // beta_writer::stabilize_beta_offsets.
        //
        // Raw MsgPack is deterministic: same data → same bytes, so offsets
        // converge in 2-3 iterations. After convergence, we verify that the
        // result can also be compressed to NRA\x02 and deserialized correctly.

        use crate::format::HEADER_SIZE;

        let num_chunks = 1000u64;
        let mut manifest = BetaManifest::new();
        manifest.summary.total_files = 500;
        manifest.summary.total_chunks = num_chunks;

        let block_sizes: Vec<u64> = (0..200).map(|i| 50_000 + i * 100).collect();
        let mut chunk_to_block = Vec::new();

        for i in 0..num_chunks {
            let mut hash = [0u8; 32];
            hash[0..8].copy_from_slice(&i.to_be_bytes());
            manifest.chunk_table.push(BetaChunkRecord {
                hash,
                offset: 0, // placeholder
                compressed_size: block_sizes[(i as usize) / 5],
                original_size: block_sizes[(i as usize) / 5] * 2,
                inner_offset: (i % 5) * 10000,
                crc32: i as u32,
            });
            chunk_to_block.push((i as usize) / 5);
        }

        for i in 0..500u64 {
            let mut hash1 = [0u8; 32];
            hash1[0..8].copy_from_slice(&(i * 2).to_be_bytes());
            let mut hash2 = [0u8; 32];
            hash2[0..8].copy_from_slice(&(i * 2 + 1).to_be_bytes());
            manifest.files.push(BetaFileRecord {
                id: format!("file_{:04}.txt", i),
                original_size: 50000,
                chunks: vec![hash1, hash2],
            });
        }

        // Run stabilization loop using deterministic raw MsgPack
        let max_iterations = 8;
        let mut converged = false;

        for iteration in 0..max_iterations {
            let trial = manifest.serialize_for_stabilization().unwrap();
            let manifest_size = trial.len() as u64;
            let data_start = HEADER_SIZE as u64 + manifest_size;

            let mut block_offsets = vec![0u64; block_sizes.len()];
            let mut offset = data_start;
            for (i, &size) in block_sizes.iter().enumerate() {
                block_offsets[i] = offset;
                offset += size;
            }

            let mut changed = false;
            for (ci, record) in manifest.chunk_table.iter_mut().enumerate() {
                let block_offset = block_offsets[chunk_to_block[ci]];
                if record.offset != block_offset {
                    record.offset = block_offset;
                    changed = true;
                }
            }

            if !changed {
                eprintln!(
                    "Offset convergence achieved in {} iteration(s), raw manifest size: {} bytes",
                    iteration + 1,
                    trial.len()
                );
                converged = true;

                // Verify raw MsgPack roundtrip
                let final_raw = manifest.serialize_for_stabilization().unwrap();
                assert_eq!(
                    final_raw.len(),
                    trial.len(),
                    "Size must remain stable after convergence"
                );

                let from_raw = BetaManifest::deserialize(&final_raw).unwrap();
                assert_eq!(from_raw.chunk_table.len(), num_chunks as usize);

                // Verify Zstd compressed roundtrip
                let compressed = manifest.serialize().unwrap();
                assert_eq!(&compressed[..4], b"NRA\x02");
                assert!(compressed.len() < final_raw.len(), "Zstd must compress");

                let from_compressed = BetaManifest::deserialize(&compressed).unwrap();
                assert_eq!(from_compressed.chunk_table.len(), num_chunks as usize);

                // All offsets must match in both formats
                for (i, record) in from_compressed.chunk_table.iter().enumerate() {
                    assert_eq!(
                        record.offset, manifest.chunk_table[i].offset,
                        "Offset mismatch at chunk {} after convergence",
                        i
                    );
                }

                eprintln!(
                    "Zstd compressed size: {} bytes (ratio: {:.2}x)",
                    compressed.len(),
                    final_raw.len() as f64 / compressed.len() as f64
                );
                break;
            }
        }

        assert!(
            converged,
            "Offset stabilization did NOT converge within {} iterations",
            max_iterations
        );
    }
}
