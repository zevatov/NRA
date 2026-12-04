//! Content-Defined Deduplication Engine for NRA BETA.
//!
//! Uses FastCDC (Content-Defined Chunking) to split files into variable-size
//! chunks and BLAKE3 to hash them. Identical chunks across files are stored
//! only once, achieving massive deduplication on real ML datasets.

use fastcdc::v2020::FastCDC;
use std::borrow::Cow;
use std::collections::HashMap;
use std::io;

/// A content-defined chunk with its hash and data.
#[derive(Debug, Clone)]
pub struct Chunk {
    pub hash: [u8; 32],
    pub data: Vec<u8>,
}

/// The "recipe" for reconstructing a file: an ordered list of chunk hashes.
#[derive(Debug, Clone)]
pub struct FileRecipe {
    pub file_id: String,
    pub original_size: u64,
    pub chunk_hashes: Vec<[u8; 32]>,
}

/// Global chunk store that deduplicates chunks across files.
pub struct ChunkStore {
    /// hash → compressed chunk data
    chunks: HashMap<[u8; 32], Vec<u8>>,
    /// Insertion order for deterministic output
    order: Vec<[u8; 32]>,
    /// hash → insertion index for O(1) lookup
    index_map: HashMap<[u8; 32], usize>,
    /// Total bytes before dedup
    pub total_input_bytes: u64,
    /// Total unique bytes after dedup
    pub total_unique_bytes: u64,
}

/// CDC tuning parameters.
/// min_size / avg_size / max_size control the chunk granularity.
/// Smaller chunks = better dedup ratio but more metadata overhead.
const CDC_MIN_SIZE: u32 = 2 * 1024; // 2 KB
const CDC_AVG_SIZE: u32 = 8 * 1024; // 8 KB
const CDC_MAX_SIZE: u32 = 64 * 1024; // 64 KB

impl Default for ChunkStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkStore {
    pub fn new() -> Self {
        Self {
            chunks: HashMap::new(),
            order: Vec::new(),
            index_map: HashMap::new(),
            total_input_bytes: 0,
            total_unique_bytes: 0,
        }
    }

    /// Ingest a file: split into CDC chunks, hash, and deduplicate.
    /// Returns a recipe (list of chunk hashes) for reconstructing the file.
    pub fn ingest(&mut self, file_id: &str, data: &[u8]) -> io::Result<FileRecipe> {
        let (recipe, chunks) = chunk_data(file_id, data)?;
        self.ingest_chunks(&recipe, chunks);
        Ok(recipe)
    }

    pub fn ingest_chunks(&mut self, recipe: &FileRecipe, chunks: Vec<Chunk>) {
        self.total_input_bytes += recipe.original_size;

        for chunk in chunks {
            if !self.chunks.contains_key(&chunk.hash) {
                self.total_unique_bytes += chunk.data.len() as u64;
                let idx = self.order.len();
                self.index_map.insert(chunk.hash, idx);
                self.chunks.insert(chunk.hash, chunk.data);
                self.order.push(chunk.hash);
            }
        }
    }
}

fn is_compressed_file(file_name: &str) -> bool {
    let lower = file_name.to_lowercase();
    lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".png")
        || lower.ends_with(".webp")
        || lower.ends_with(".mp4")
        || lower.ends_with(".zip")
        || lower.ends_with(".gz")
        || lower.ends_with(".tgz")
        || lower.ends_with(".tar.gz")
        || lower.ends_with(".flac")
        || lower.ends_with(".mp3")
        || lower.ends_with(".aac")
        || lower.ends_with(".heic")
        || lower.ends_with(".avif")
        || lower.ends_with(".zst")
        || lower.ends_with(".bz2")
        || lower.ends_with(".xz")
        || lower.ends_with(".lz4")
        || lower.ends_with(".br")
}

/// Каноническое представление содержимого для хэширования и чанкинга: writer
/// хранит embedding-файлы (.f32/.emb/.embeddings) в транспонированном виде, и
/// verify обязан применять ту же функцию, иначе сверка разъезжается (QA-B1).
/// Повреждённый embedding (непустой, длина не кратна 4) — fallible-ошибка,
/// а не тихий откат к сырым байтам.
pub fn canonical_bytes<'a>(file_id: &str, data: &'a [u8]) -> io::Result<Cow<'a, [u8]>> {
    if !crate::bit_slicer::is_embedding_id(file_id) || data.is_empty() {
        return Ok(Cow::Borrowed(data));
    }
    if !data.len().is_multiple_of(4) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "embedding file {file_id:?}: length {} is not a multiple of 4",
                data.len()
            ),
        ));
    }
    match crate::bit_slicer::transpose_bytes_if_embedding(file_id, data) {
        Some(t) => Ok(Cow::Owned(t)),
        None => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("embedding file {file_id:?}: transposition failed"),
        )),
    }
}

pub fn chunk_data_raw(file_id: &str, data: &[u8]) -> io::Result<(FileRecipe, Vec<Chunk>)> {
    let data_to_use = canonical_bytes(file_id, data)?;
    let hash: [u8; 32] = blake3::hash(&data_to_use).into();
    let recipe = FileRecipe {
        file_id: file_id.to_string(),
        original_size: data.len() as u64,
        chunk_hashes: vec![hash],
    };
    let chunks = vec![Chunk {
        hash,
        data: data_to_use.to_vec(),
    }];
    Ok((recipe, chunks))
}

pub fn chunk_data(file_id: &str, data: &[u8]) -> io::Result<(FileRecipe, Vec<Chunk>)> {
    let data_to_use = canonical_bytes(file_id, data)?;

    let mut chunk_hashes = Vec::new();
    let mut chunks = Vec::new();

    if data_to_use.is_empty() {
        return Ok((
            FileRecipe {
                file_id: file_id.to_string(),
                original_size: 0,
                chunk_hashes,
            },
            chunks,
        ));
    }

    let bypass_enabled = std::env::var("NRA_CDC_BYPASS")
        .ok()
        .map(|v| v.to_lowercase() == "true")
        .unwrap_or(true);

    if bypass_enabled && is_compressed_file(file_id) {
        let hash: [u8; 32] = blake3::hash(&data_to_use).into();
        chunk_hashes.push(hash);
        chunks.push(Chunk {
            hash,
            data: data_to_use.to_vec(),
        });
        Ok((
            FileRecipe {
                file_id: file_id.to_string(),
                original_size: data.len() as u64,
                chunk_hashes,
            },
            chunks,
        ))
    } else {
        let min_size = std::env::var("NRA_CDC_MIN")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(CDC_MIN_SIZE);
        let avg_size = std::env::var("NRA_CDC_AVG")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(CDC_AVG_SIZE);
        let max_size = std::env::var("NRA_CDC_MAX")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(CDC_MAX_SIZE);

        let chunker = FastCDC::new(&data_to_use, min_size, avg_size, max_size);

        for chunk_entry in chunker {
            let chunk_data =
                &data_to_use[chunk_entry.offset..chunk_entry.offset + chunk_entry.length];
            let hash: [u8; 32] = blake3::hash(chunk_data).into();

            chunk_hashes.push(hash);
            chunks.push(Chunk {
                hash,
                data: chunk_data.to_vec(),
            });
        }

        Ok((
            FileRecipe {
                file_id: file_id.to_string(),
                original_size: data.len() as u64,
                chunk_hashes,
            },
            chunks,
        ))
    }
}

impl ChunkStore {
    /// Get a chunk by hash.
    pub fn get(&self, hash: &[u8; 32]) -> Option<&[u8]> {
        self.chunks.get(hash).map(|v| v.as_slice())
    }

    /// Iterate over all unique chunks in insertion order.
    pub fn iter_ordered(&self) -> impl Iterator<Item = (&[u8; 32], &[u8])> {
        self.order
            .iter()
            .map(move |h| (h, self.chunks[h].as_slice()))
    }

    /// Total number of unique chunks stored.
    pub fn unique_chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Deduplication ratio (e.g., 3.0 means 3x compression from dedup alone).
    pub fn dedup_ratio(&self) -> f64 {
        if self.total_unique_bytes == 0 {
            return 1.0;
        }
        self.total_input_bytes as f64 / self.total_unique_bytes as f64
    }

    /// Get chunk data by hash (returns None if chunk was already seen = dedup hit).
    /// This is used by StreamBetaWriter to only write truly new chunks.
    pub fn get_chunk_data(&self, hash: &[u8; 32]) -> Option<&[u8]> {
        self.chunks.get(hash).map(|v| v.as_slice())
    }

    /// Get the global insertion index of a chunk (position in `order` vec). O(1) via HashMap.
    pub fn chunk_global_index(&self, hash: &[u8; 32]) -> Option<usize> {
        self.index_map.get(hash).copied()
    }
}

/// Reconstruct a file from its recipe and a chunk lookup function.
pub fn reconstruct_file<F>(recipe: &FileRecipe, chunk_getter: F) -> Result<Vec<u8>, String>
where
    F: Fn(&[u8; 32]) -> Option<Vec<u8>>,
{
    let mut result = Vec::with_capacity(recipe.original_size as usize);

    for hash in &recipe.chunk_hashes {
        let chunk_data =
            chunk_getter(hash).ok_or_else(|| format!("Missing chunk: {}", hash_to_hex(hash)))?;
        result.extend_from_slice(&chunk_data);
    }

    if result.len() != recipe.original_size as usize {
        return Err(format!(
            "Size mismatch: expected {}, got {}",
            recipe.original_size,
            result.len()
        ));
    }

    Ok(result)
}

/// Convert a 32-byte hash to a hex string (for serialization).
/// Uses a lookup table instead of format! to avoid 32 intermediate allocations per call.
pub fn hash_to_hex(hash: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in hash {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

/// Parse a hex string back to a 32-byte hash.
pub fn hex_to_hash(hex: &str) -> Result<[u8; 32], String> {
    if hex.len() != 64 {
        return Err(format!("Invalid hash length: {}", hex.len()));
    }
    let mut hash = [0u8; 32];
    for i in 0..32 {
        hash[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)
            .map_err(|e| format!("Invalid hex: {}", e))?;
    }
    Ok(hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_dedup() {
        let mut store = ChunkStore::new();

        // Two identical files should produce 100% dedup
        let data = vec![0x42u8; 16384]; // 16 KB of identical bytes
        let r1 = store.ingest("file1.bin", &data).unwrap();
        let r2 = store.ingest("file2.bin", &data).unwrap();

        assert_eq!(r1.chunk_hashes, r2.chunk_hashes);
        assert!(store.dedup_ratio() >= 1.9); // Should be ~2.0x
    }

    #[test]
    fn partial_dedup() {
        let mut store = ChunkStore::new();

        // 256 KB of pseudo-random varied data — large enough for CDC to produce multiple chunks
        let data1: Vec<u8> = (0..262144u32)
            .map(|i| ((i.wrapping_mul(2654435761)) % 256) as u8)
            .collect();
        let mut data2 = data1.clone();
        // Modify the last 64KB — CDC should still share the first ~192KB of chunks
        for item in data2[196608..262144].iter_mut() {
            *item = item.wrapping_add(1);
        }

        let r1 = store.ingest("file1.bin", &data1).unwrap();
        let r2 = store.ingest("file2.bin", &data2).unwrap();

        // The files should produce multiple chunks, sharing most of them
        assert!(
            r1.chunk_hashes.len() > 1,
            "Need multiple chunks, got {}",
            r1.chunk_hashes.len()
        );
        let common: usize = r1
            .chunk_hashes
            .iter()
            .filter(|h| r2.chunk_hashes.contains(h))
            .count();
        assert!(
            common > 0,
            "Should share at least some chunks (shared {} of {})",
            common,
            r1.chunk_hashes.len()
        );
        assert!(store.dedup_ratio() > 1.0, "Should have some dedup");
    }

    #[test]
    fn reconstruct_roundtrip() {
        let mut store = ChunkStore::new();
        let data = b"Hello, NRA BETA! This is a test of content-defined deduplication. \
                      We need enough data to trigger at least one chunk boundary.";
        let data_repeated = data.repeat(100); // ~6.7 KB

        let recipe = store.ingest("test.txt", &data_repeated).unwrap();

        let reconstructed =
            reconstruct_file(&recipe, |hash| store.get(hash).map(|s| s.to_vec())).unwrap();

        assert_eq!(reconstructed, data_repeated);
    }

    #[test]
    fn hex_roundtrip() {
        let hash: [u8; 32] = blake3::hash(b"test data").into();
        let hex = hash_to_hex(&hash);
        let parsed = hex_to_hash(&hex).unwrap();
        assert_eq!(hash, parsed);
    }

    /// Обычный (не embedding) файл: каноническое представление = сырые байты.
    #[test]
    fn canonical_bytes_passthrough_non_embedding() {
        let data = vec![7u8; 1000];
        let canonical = canonical_bytes("model.bin", &data).unwrap();
        assert_eq!(&canonical, &&data[..]);
    }

    /// Валидный embedding: каноническое представление = транспонированные байты,
    /// и hash-контракт writer'а (chunk_data_raw) строится именно на нём.
    #[test]
    fn canonical_bytes_transposes_valid_embedding() {
        let floats: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 + 0.5).collect();
        let raw: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();

        let canonical = canonical_bytes("vec.emb", &raw).unwrap();
        assert_ne!(&canonical, &&raw[..], "embedding must be transposed");

        let (recipe, chunks) = chunk_data_raw("vec.emb", &raw).unwrap();
        assert_eq!(recipe.chunk_hashes.len(), 1);
        assert_eq!(recipe.chunk_hashes[0], chunks[0].hash);
        assert_eq!(&chunks[0].data, &canonical[..]);
        let expected: [u8; 32] = blake3::hash(&canonical).into();
        assert_eq!(
            recipe.chunk_hashes[0], expected,
            "writer hash must be BLAKE3 of the canonical representation"
        );
    }

    /// Повреждённый embedding (длина не кратна 4) — fallible-ошибка, не тихий
    /// откат к сырым байтам (QA-B1: запрет unwrap_or на повреждённых данных).
    #[test]
    fn canonical_bytes_rejects_misaligned_embedding() {
        let bad = vec![1u8; 7]; // len % 4 != 0
        let err = canonical_bytes("broken.f32", &bad).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

        let err2 = chunk_data_raw("broken.embeddings", &bad).unwrap_err();
        assert_eq!(err2.kind(), std::io::ErrorKind::InvalidData);
    }

    /// Пустой embedding-файл легален (нет данных — нет транспонирования).
    #[test]
    fn canonical_bytes_allows_empty_embedding() {
        let canonical = canonical_bytes("empty.emb", &[]).unwrap();
        assert!(canonical.is_empty());
    }
}
