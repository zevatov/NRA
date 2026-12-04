//! Delta Packer: append new files to an existing .nra archive without full rebuild.
//!
//! Strategy:
//! 1. Read the existing archive's manifest.
//! 2. Build a set of known chunk hashes (already stored).
//! 3. CDC-chunk the new files, skip chunks that already exist.
//! 4. Compress only truly new chunks into new blocks.
//! 5. Append new blocks after the old data.
//! 6. Write a merged manifest (old files + new files, old chunks + new chunks).
//! 7. Overwrite the header to point to the new manifest.
//!
//! This is an O(new_data) operation, not O(total_archive).

use crate::beta_reader::BetaReader;
use crate::checksum::calc_crc32;
use crate::codec;
use crate::dedup::{self, ChunkStore};
use crate::format::{HEADER_SIZE, NraHeader};
use crate::manifest::{BetaChunkRecord, BetaFileRecord};
use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Default target size for solid blocks.
const DEFAULT_SOLID_BLOCK_SIZE: usize = 4 * 1024 * 1024;

/// Append new files to an existing NRA BETA archive.
///
/// # Arguments
/// * `archive_path` - Path to the existing .nra file (modified in-place).
/// * `new_files` - Slice of (file_id, file_data) pairs to add.
///
/// # Returns
/// Number of new unique chunks added (0 if everything was deduplicated).
pub fn delta_pack(archive_path: &Path, new_files: &[(&str, &[u8])]) -> io::Result<usize> {
    delta_pack_with_block_size(archive_path, new_files, DEFAULT_SOLID_BLOCK_SIZE)
}

/// Append new files to an existing NRA BETA archive with a custom solid block size.
///
/// # Arguments
/// * `archive_path` - Path to the existing .nra file (modified in-place).
/// * `new_files` - Slice of (file_id, file_data) pairs to add.
/// * `block_size` - Target size for solid blocks before compression.
///
/// # Returns
/// Number of new unique chunks added (0 if everything was deduplicated).
pub fn delta_pack_with_block_size(
    archive_path: &Path,
    new_files: &[(&str, &[u8])],
    block_size: usize,
) -> io::Result<usize> {
    // Phase 1: Read existing manifest
    let reader = BetaReader::open(archive_path)?;
    let old_manifest = reader.manifest().clone();

    // Дубликаты id против архива и внутри партии отклоняем до любых мутаций (F095)
    {
        use std::collections::HashSet;
        let existing: HashSet<&str> = old_manifest.files.iter().map(|f| f.id.as_str()).collect();
        let mut seen = HashSet::new();
        for (id, _) in new_files {
            if existing.contains(id) {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("file id '{id}' already exists in archive"),
                ));
            }
            if !seen.insert(*id) {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    format!("duplicate file id '{id}' in append batch"),
                ));
            }
            crate::limits::safe_relative_path(id)?;
        }
    }

    let mut encrypted = old_manifest.summary.encrypted;
    if !encrypted {
        for file_id in reader.file_ids() {
            if let Some(r) = reader.lookup_file_record(file_id)
                && (r.flags & crate::crypto::FLAG_ENCRYPTED) != 0
            {
                encrypted = true;
                break;
            }
        }
    }
    drop(reader);
    if encrypted {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "encrypted delta append is not supported",
        ));
    }

    // Build set of known chunk hashes
    let known_hashes: HashSet<[u8; 32]> = old_manifest.chunk_table.iter().map(|c| c.hash).collect();

    // Phase 2: Ingest new files, identify truly new chunks
    use rayon::prelude::*;

    // We can't share a single ChunkStore mutably across threads easily,
    // so we will chunk the files in parallel and then insert them into a single ChunkStore.
    let prechunked: Vec<_> = new_files
        .par_iter()
        .map(|&(id, data)| dedup::chunk_data(id, data))
        .collect::<io::Result<Vec<_>>>()?;

    let mut store = ChunkStore::new();
    let mut recipes = Vec::new();

    // Now ingest the prechunked results sequentially into the store
    // This allows us to find unique chunks without duplicate work.
    for (recipe, chunks) in prechunked {
        store.ingest_chunks(&recipe, chunks);
        recipes.push(recipe);
    }

    // Filter to only chunks not already in the archive
    let mut new_chunks: Vec<([u8; 32], Vec<u8>)> = Vec::new();
    for (hash, data) in store.iter_ordered() {
        if !known_hashes.contains(hash) {
            new_chunks.push((*hash, data.to_vec()));
        }
    }

    let new_chunk_count = new_chunks.len();

    // Phase 3: Group new chunks into solid blocks and compress
    struct CompressedBlock {
        data: Vec<u8>,
        crc32: u32,
        entries: Vec<([u8; 32], u64, u64)>, // (hash, inner_offset, original_size)
    }

    let mut new_blocks: Vec<CompressedBlock> = Vec::new();
    let mut raw_buffer = Vec::new();
    let mut entries = Vec::new();

    for (hash, chunk_data) in &new_chunks {
        let inner_offset = raw_buffer.len() as u64;
        raw_buffer.extend_from_slice(chunk_data);
        entries.push((*hash, inner_offset, chunk_data.len() as u64));

        if raw_buffer.len() >= block_size {
            let compressed = codec::compress(&raw_buffer, codec::Codec::Zstd, 3, None)?;
            let crc32 = calc_crc32(&compressed);
            new_blocks.push(CompressedBlock {
                data: compressed,
                crc32,
                entries: std::mem::take(&mut entries),
            });
            raw_buffer.clear();
        }
    }
    if !raw_buffer.is_empty() {
        let compressed = codec::compress(&raw_buffer, codec::Codec::Zstd, 3, None)?;
        let crc32 = calc_crc32(&compressed);
        new_blocks.push(CompressedBlock {
            data: compressed,
            crc32,
            entries,
        });
    }

    // Phase 4: Open archive for appending
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(archive_path)?;

    // Find the end of existing data blocks (= old manifest offset, since manifest is after data)
    let mut header_buf = [0u8; HEADER_SIZE];
    file.read_exact(&mut header_buf)?;
    let old_header = NraHeader::from_bytes(&header_buf)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    // Detect format of the original manifest
    file.seek(SeekFrom::Start(old_header.manifest_offset))?;
    let mut magic_buf = [0u8; 4];
    file.read_exact(&mut magic_buf)?;
    let was_flat = magic_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V3)
        || magic_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V4)
        || magic_buf.starts_with(crate::manifest::MANIFEST_MAGIC_V5)
        || magic_buf.starts_with(crate::varint_manifest::MANIFEST_MAGIC_V6);
    let was_varint = magic_buf.starts_with(crate::varint_manifest::MANIFEST_MAGIC_V6);

    // Append position: after existing data, before old manifest
    let file_len = file.seek(SeekFrom::End(0))?;
    let append_offset = file_len;

    // Phase 5: Append new blocks
    file.seek(SeekFrom::Start(append_offset))?;
    let mut writer = BufWriter::new(&mut file);

    let mut block_offsets: Vec<u64> = Vec::new();
    let mut current_offset = append_offset;

    for block in &new_blocks {
        writer.write_all(&block.data)?;
        block_offsets.push(current_offset);
        current_offset += block.data.len() as u64;
    }

    // Phase 6: Build merged manifest
    let mut merged_manifest = old_manifest;

    // Add new chunk records
    for (bi, block) in new_blocks.iter().enumerate() {
        for (hash, inner_offset, original_size) in &block.entries {
            merged_manifest.chunk_table.push(BetaChunkRecord {
                hash: *hash,
                offset: block_offsets[bi],
                compressed_size: block.data.len() as u64,
                original_size: *original_size,
                inner_offset: *inner_offset,
                crc32: block.crc32,
            });
        }
    }

    // Add new file records
    for recipe in &recipes {
        merged_manifest.files.push(BetaFileRecord {
            id: recipe.file_id.clone(),
            original_size: recipe.original_size,
            chunks: recipe.chunk_hashes.clone(),
        });
    }

    merged_manifest.summary.total_files = merged_manifest.files.len() as u64;
    merged_manifest.summary.total_chunks = merged_manifest.chunk_table.len() as u64;

    // Recalculate summary stats that delta invalidated
    merged_manifest.summary.total_original_bytes =
        merged_manifest.files.iter().map(|f| f.original_size).sum();
    merged_manifest.summary.total_stored_bytes = {
        // Sum of unique compressed block sizes (deduplicate by offset to avoid double-counting)
        let mut seen_offsets = std::collections::HashSet::new();
        let mut total = 0u64;
        for chunk in &merged_manifest.chunk_table {
            if seen_offsets.insert(chunk.offset) {
                total += chunk.compressed_size;
            }
        }
        total
    };
    merged_manifest.summary.dedup_ratio = if merged_manifest.summary.total_stored_bytes > 0 {
        merged_manifest.summary.total_original_bytes as f64
            / merged_manifest.summary.total_stored_bytes as f64
    } else {
        1.0
    };

    // Serialize new manifest after the new data blocks
    let manifest_bytes = if was_flat
        && merged_manifest.files.iter().all(|f| f.chunks.len() == 1)
        && merged_manifest.dictionary.is_none()
    {
        // Sort recipes lexically for fast flat / varint lookups
        merged_manifest.files.sort_by(|a, b| a.id.cmp(&b.id));

        let mut string_table = Vec::new();
        let mut string_offsets = Vec::new();
        for f in &merged_manifest.files {
            let offset = string_table.len() as u32;
            string_offsets.push(offset);
            string_table.extend_from_slice(f.id.as_bytes());
            string_table.push(0);
        }

        let mut chunk_lookup = std::collections::HashMap::new();
        for c in &merged_manifest.chunk_table {
            chunk_lookup.insert(c.hash, c.clone());
        }

        let mut records = Vec::new();
        for (idx, f) in merged_manifest.files.iter().enumerate() {
            let chunk_hash = f.chunks[0];
            let c = chunk_lookup.get(&chunk_hash).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Missing chunk record for file recipe",
                )
            })?;

            let flags = if merged_manifest.summary.encrypted {
                crate::crypto::FLAG_ENCRYPTED
            } else {
                0
            };

            fn u32_of(v: u64, what: &str) -> io::Result<u32> {
                u32::try_from(v).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("{what} {v} does not fit u32"),
                    )
                })
            }
            records.push(crate::manifest::FlatFileRecord {
                hash: chunk_hash,
                block_offset: c.offset,
                inner_offset: u32_of(c.inner_offset, "inner_offset")?,
                original_size: u32_of(f.original_size, "original_size")?,
                compressed_size: u32_of(c.compressed_size, "compressed_size")?,
                crc32: c.crc32,
                flags,
                string_offset: string_offsets[idx],
            });
        }

        let flat_manifest = crate::manifest::FlatManifest {
            total_files: merged_manifest.files.len() as u32,
            total_chunks: merged_manifest.summary.total_chunks as u32,
            total_original_bytes: merged_manifest.summary.total_original_bytes,
            total_stored_bytes: merged_manifest.summary.total_stored_bytes,
            records,
            string_table,
            uuid: merged_manifest.uuid,
        };

        if was_varint {
            let varint_man =
                crate::varint_manifest::VarintManifest::from_flat_manifest(&flat_manifest);
            varint_man.serialize()
        } else {
            flat_manifest.serialize()
        }
    } else {
        merged_manifest.serialize()?
    };

    let new_manifest_offset = current_offset;
    let new_manifest_size = manifest_bytes.len() as u64;
    writer.write_all(&manifest_bytes)?;
    writer.flush()?;

    // Phase 7: Overwrite header
    drop(writer);
    file.seek(SeekFrom::Start(0))?;
    let mut new_header_bytes = [0u8; HEADER_SIZE];
    new_header_bytes[0..4].copy_from_slice(&crate::format::MAGIC_BYTES);
    new_header_bytes[4..6].copy_from_slice(&crate::format::FORMAT_VERSION.to_le_bytes());
    new_header_bytes[6..8].copy_from_slice(&0u16.to_le_bytes()); // flags
    new_header_bytes[8..16].copy_from_slice(&new_manifest_offset.to_le_bytes());
    new_header_bytes[16..24].copy_from_slice(&new_manifest_size.to_le_bytes());
    new_header_bytes[24..32].copy_from_slice(&old_header.data_section_offset.to_le_bytes());
    file.write_all(&new_header_bytes)?;
    file.flush()?;

    Ok(new_chunk_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::beta_reader::BetaReader;
    use crate::beta_writer::BetaWriter;
    use std::fs::File;

    #[test]
    fn delta_pack_adds_files() -> Result<(), Box<dyn std::error::Error>> {
        let path = std::env::temp_dir().join("nra_delta_test.nra");

        // Create initial archive with 2 files
        let mut writer = BetaWriter::new();
        writer.add_file("original_1.txt", b"This is the first file.")?;
        writer.add_file("original_2.txt", b"This is the second file.")?;
        writer.save(&path).unwrap();

        // Verify initial state
        let reader = BetaReader::open(&path).unwrap();
        assert_eq!(reader.file_ids().len(), 2);

        // Delta-pack 2 more files
        let new_files: Vec<(&str, &[u8])> = vec![
            ("delta_3.txt", b"Third file added via delta!"),
            ("delta_4.txt", b"Fourth file, also new."),
        ];
        let new_chunks = delta_pack(&path, &new_files).unwrap();
        eprintln!("Delta added {} new chunks", new_chunks);

        // Verify merged state
        let reader = BetaReader::open(&path).unwrap();
        assert_eq!(reader.file_ids().len(), 4);

        // All files readable
        let f1 = reader.read_file("original_1.txt").unwrap();
        assert_eq!(&f1, b"This is the first file.");

        let f3 = reader.read_file("delta_3.txt").unwrap();
        assert_eq!(&f3, b"Third file added via delta!");

        let f4 = reader.read_file("delta_4.txt").unwrap();
        assert_eq!(&f4, b"Fourth file, also new.");

        std::fs::remove_file(&path).ok();
        Ok(())
    }

    #[test]
    fn delta_pack_dedup_existing_chunks() -> Result<(), Box<dyn std::error::Error>> {
        let path = std::env::temp_dir().join("nra_delta_dedup.nra");
        let shared = vec![0xABu8; 32768]; // 32KB

        // Create initial archive
        let mut writer = BetaWriter::new();
        writer.add_file("v1.bin", &shared)?;
        writer.save(&path).unwrap();

        let size_before = std::fs::metadata(&path).unwrap().len();

        // Delta-pack the same data under a different name
        let new_files: Vec<(&str, &[u8])> = vec![("v2.bin", &shared)];
        let new_chunks = delta_pack(&path, &new_files).unwrap();

        let size_after = std::fs::metadata(&path).unwrap().len();
        eprintln!(
            "Delta dedup: before={} after={} new_chunks={}",
            size_before, size_after, new_chunks
        );

        // Should have 0 new chunks (all deduplicated)
        assert_eq!(new_chunks, 0, "Identical data should be fully deduplicated");

        // But the file should still be readable
        let reader = BetaReader::open(&path).unwrap();
        assert_eq!(reader.file_ids().len(), 2);
        let v2 = reader.read_file("v2.bin").unwrap();
        assert_eq!(v2, shared);

        std::fs::remove_file(&path).ok();
        Ok(())
    }

    #[test]
    fn test_delta_pack_flat_manifest_preserves_format() -> Result<(), Box<dyn std::error::Error>> {
        let path = std::env::temp_dir().join("nra_delta_flat.nra");

        let mut writer = BetaWriter::new();
        writer.add_file("original_1.txt", b"First file flat!")?;
        writer.save(&path).unwrap();

        // Verify it was Flat
        {
            let mut file = File::open(&path).unwrap();
            let mut header_buf = [0u8; HEADER_SIZE];
            file.read_exact(&mut header_buf).unwrap();
            let header = NraHeader::from_bytes(&header_buf).unwrap();
            file.seek(SeekFrom::Start(header.manifest_offset)).unwrap();
            let mut magic = [0u8; 4];
            file.read_exact(&mut magic).unwrap();
            assert_eq!(&magic, crate::manifest::MANIFEST_MAGIC_V5);
        }

        let new_files: Vec<(&str, &[u8])> = vec![("delta_2.txt", b"Second file flat appended!")];
        delta_pack(&path, &new_files).unwrap();

        // Verify it preserved V5 magic
        {
            let mut file = File::open(&path).unwrap();
            let mut header_buf = [0u8; HEADER_SIZE];
            file.read_exact(&mut header_buf).unwrap();
            let header = NraHeader::from_bytes(&header_buf).unwrap();
            file.seek(SeekFrom::Start(header.manifest_offset)).unwrap();
            let mut magic = [0u8; 4];
            file.read_exact(&mut magic).unwrap();
            assert_eq!(&magic, crate::manifest::MANIFEST_MAGIC_V5);
        }

        let reader = BetaReader::open(&path).unwrap();
        assert_eq!(reader.file_ids().len(), 2);
        assert_eq!(
            reader.read_file("original_1.txt").unwrap(),
            b"First file flat!"
        );
        assert_eq!(
            reader.read_file("delta_2.txt").unwrap(),
            b"Second file flat appended!"
        );

        std::fs::remove_file(&path).ok();
        Ok(())
    }

    #[test]
    fn test_delta_pack_varint_manifest_preserves_format() -> Result<(), Box<dyn std::error::Error>>
    {
        let path = std::env::temp_dir().join("nra_delta_varint.nra");

        let mut writer = BetaWriter::new();
        writer.set_varint_manifest(true);
        writer.add_file("original_1.txt", b"First file varint!")?;
        writer.save(&path).unwrap();

        // Verify it was V6
        {
            let mut file = File::open(&path).unwrap();
            let mut header_buf = [0u8; HEADER_SIZE];
            file.read_exact(&mut header_buf).unwrap();
            let header = NraHeader::from_bytes(&header_buf).unwrap();
            file.seek(SeekFrom::Start(header.manifest_offset)).unwrap();
            let mut magic = [0u8; 4];
            file.read_exact(&mut magic).unwrap();
            assert_eq!(&magic, crate::varint_manifest::MANIFEST_MAGIC_V6);
        }

        let new_files: Vec<(&str, &[u8])> = vec![("delta_2.txt", b"Second file varint appended!")];
        delta_pack(&path, &new_files).unwrap();

        // Verify it preserved V6 magic
        {
            let mut file = File::open(&path).unwrap();
            let mut header_buf = [0u8; HEADER_SIZE];
            file.read_exact(&mut header_buf).unwrap();
            let header = NraHeader::from_bytes(&header_buf).unwrap();
            file.seek(SeekFrom::Start(header.manifest_offset)).unwrap();
            let mut magic = [0u8; 4];
            file.read_exact(&mut magic).unwrap();
            assert_eq!(&magic, crate::varint_manifest::MANIFEST_MAGIC_V6);
        }

        let reader = BetaReader::open(&path).unwrap();
        assert_eq!(reader.file_ids().len(), 2);
        assert_eq!(
            reader.read_file("original_1.txt").unwrap(),
            b"First file varint!"
        );
        assert_eq!(
            reader.read_file("delta_2.txt").unwrap(),
            b"Second file varint appended!"
        );

        std::fs::remove_file(&path).ok();
        Ok(())
    }

    #[test]
    fn encrypted_delta_pack_is_blocked_before_write() -> Result<(), Box<dyn std::error::Error>> {
        let path = std::env::temp_dir().join("nra_delta_encrypted_block.nra");
        let key = [0x44u8; 32];
        let mut writer = BetaWriter::new();
        writer.set_encryption_key(key);
        writer.add_file("secret.txt", b"do not append")?;
        writer.save(&path).unwrap();

        let before = std::fs::read(&path).unwrap();
        let meta_before = std::fs::metadata(&path).unwrap();
        let mtime_before = meta_before.modified().ok();

        let err = delta_pack(&path, &[("extra.txt", b"nope" as &[u8])]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(
            err.to_string()
                .contains("encrypted delta append is not supported")
        );

        let after = std::fs::read(&path).unwrap();
        assert_eq!(before, after, "archive bytes must be unchanged");
        if let (Some(before_t), Ok(after_meta)) = (mtime_before, std::fs::metadata(&path))
            && let Ok(after_t) = after_meta.modified()
        {
            assert_eq!(before_t, after_t, "mtime must be unchanged");
        }

        std::fs::remove_file(&path).ok();
        Ok(())
    }
}
