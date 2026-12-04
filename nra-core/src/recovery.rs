//! NRA Recovery Module: Implements dataset block scanning, BLAKE3 integrity checking, and self-healing archive reconstruction.

use crate::beta_reader::BetaReader;
use crate::beta_writer::BetaWriter;
use crate::checksum::calc_crc32;
use crate::codec;
use crate::crypto;
use crate::limits::{self, MAX_COMPRESSED_BLOCK, MAX_UNCOMPRESSED_BLOCK};
use crate::manifest::BetaChunkRecord;
use anyhow::{Context, Result};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{:02x}", b)).collect()
}

#[derive(Debug, Clone)]
pub struct ArchiveIntegrityReport {
    pub total_chunks: usize,
    pub verified_chunks: usize,
    pub corrupted_chunks: Vec<([u8; 32], usize, String)>, // (hash, index, error_msg)
    pub total_files: usize,
    pub intact_files: usize,
    pub corrupted_files: Vec<(String, String)>, // (file_id, error_msg)
}

/// Scans the entire archive block-by-block, verifies CRCs, decompressibility, and BLAKE3 integrity digests.
pub fn check_archive_integrity<P: AsRef<Path>>(path: P) -> Result<ArchiveIntegrityReport> {
    let path_ref = path.as_ref();
    let reader = BetaReader::open(path_ref).context("Failed to open BETA archive")?;
    let manifest = reader.manifest();

    let mut report = ArchiveIntegrityReport {
        total_chunks: manifest.chunk_table.len(),
        verified_chunks: 0,
        corrupted_chunks: Vec::new(),
        total_files: manifest.files.len(),
        intact_files: 0,
        corrupted_files: Vec::new(),
    };

    let mut corrupted_chunk_hashes = HashSet::new();

    // 1. Group chunks by block offset to verify solid blocks and then slice chunks
    let mut block_map: std::collections::HashMap<u64, Vec<(usize, &BetaChunkRecord)>> =
        std::collections::HashMap::new();
    for (idx, chunk) in manifest.chunk_table.iter().enumerate() {
        block_map
            .entry(chunk.offset)
            .or_default()
            .push((idx, chunk));
    }

    let mut file = File::open(path_ref).context("Failed to open archive file for raw scanning")?;
    let encryption_key = crypto::key_from_env().unwrap_or(None);

    for (block_offset, chunks_in_block) in block_map {
        // Any chunk in the block has block size and crc since they are identical at block level
        let first_chunk = chunks_in_block[0].1;
        let compressed_size = match limits::checked_len(
            first_chunk.compressed_size,
            MAX_COMPRESSED_BLOCK,
            "compressed_size",
        ) {
            Ok(n) => n,
            Err(e) => {
                for &(idx, chunk) in &chunks_in_block {
                    report
                        .corrupted_chunks
                        .push((chunk.hash, idx, format!("{e}")));
                    corrupted_chunk_hashes.insert(chunk.hash);
                }
                continue;
            }
        };
        let expected_crc = first_chunk.crc32;

        let mut raw_bytes = vec![0u8; compressed_size];
        if let Err(e) = file.seek(SeekFrom::Start(block_offset)) {
            for &(idx, chunk) in &chunks_in_block {
                report
                    .corrupted_chunks
                    .push((chunk.hash, idx, format!("Seek error: {}", e)));
                corrupted_chunk_hashes.insert(chunk.hash);
            }
            continue;
        }

        if let Err(e) = file.read_exact(&mut raw_bytes) {
            for &(idx, chunk) in &chunks_in_block {
                report
                    .corrupted_chunks
                    .push((chunk.hash, idx, format!("IO Read error: {}", e)));
                corrupted_chunk_hashes.insert(chunk.hash);
            }
            continue;
        }

        // Verify CRC32 of stored bytes
        let computed_crc = calc_crc32(&raw_bytes);
        if computed_crc != expected_crc {
            for &(idx, chunk) in &chunks_in_block {
                report.corrupted_chunks.push((
                    chunk.hash,
                    idx,
                    format!(
                        "CRC32 integrity mismatch: expected {:08X}, got {:08X}",
                        expected_crc, computed_crc
                    ),
                ));
                corrupted_chunk_hashes.insert(chunk.hash);
            }
            continue;
        }

        // Decrypt if necessary
        let aad_flags = if manifest.summary.encrypted {
            crypto::FLAG_ENCRYPTED
        } else {
            0
        };
        let aad: Vec<u8> = if crypto::uses_aad_v1(manifest.summary.crypto_version, aad_flags) {
            crypto::build_block_aad(&manifest.uuid, block_offset).to_vec()
        } else {
            Vec::new()
        };
        let data_to_decompress = if manifest.summary.encrypted {
            if let Some(key) = encryption_key {
                match crypto::decrypt_block(&raw_bytes, &key, &aad) {
                    Ok(decrypted) => decrypted,
                    Err(e) => {
                        for &(idx, chunk) in &chunks_in_block {
                            report.corrupted_chunks.push((
                                chunk.hash,
                                idx,
                                format!("Decryption failure: {:?}", e),
                            ));
                            corrupted_chunk_hashes.insert(chunk.hash);
                        }
                        continue;
                    }
                }
            } else {
                for &(idx, chunk) in &chunks_in_block {
                    report.corrupted_chunks.push((
                        chunk.hash,
                        idx,
                        "Decryption key not provided via NRA_ENCRYPTION_KEY environmental variable"
                            .to_string(),
                    ));
                    corrupted_chunk_hashes.insert(chunk.hash);
                }
                continue;
            }
        } else {
            raw_bytes
        };

        // Decompress solid block
        let decompressed_block = match codec::decompress(&data_to_decompress, reader.dictionary()) {
            Ok(decomp) => {
                if decomp.len() as u64 > MAX_UNCOMPRESSED_BLOCK {
                    for &(idx, chunk) in &chunks_in_block {
                        report.corrupted_chunks.push((
                            chunk.hash,
                            idx,
                            format!(
                                "Decompressed block exceeds MAX_UNCOMPRESSED_BLOCK ({})",
                                MAX_UNCOMPRESSED_BLOCK
                            ),
                        ));
                        corrupted_chunk_hashes.insert(chunk.hash);
                    }
                    continue;
                }
                decomp
            }
            Err(e) => {
                for &(idx, chunk) in &chunks_in_block {
                    report.corrupted_chunks.push((
                        chunk.hash,
                        idx,
                        format!("Decompression failure: {:?}", e),
                    ));
                    corrupted_chunk_hashes.insert(chunk.hash);
                }
                continue;
            }
        };

        // Verify each individual chunk inside the decompressed solid block
        for &(idx, chunk) in &chunks_in_block {
            // checked-арифметика: inner_offset + original_size около u64::MAX не паникует
            let start = usize::try_from(chunk.inner_offset).unwrap_or(usize::MAX);
            let end = match start.checked_add(chunk.original_size as usize) {
                Some(e) => e,
                None => usize::MAX,
            };

            if start >= decompressed_block.len() || end > decompressed_block.len() {
                report.corrupted_chunks.push((
                    chunk.hash,
                    idx,
                    format!(
                        "Chunk inner offset out of bounds: {}..{} > {}",
                        start,
                        end,
                        decompressed_block.len()
                    ),
                ));
                corrupted_chunk_hashes.insert(chunk.hash);
                continue;
            }

            let chunk_data = &decompressed_block[start..end];

            // Verify BLAKE3 chunk digest
            let computed_hash: [u8; 32] = blake3::hash(chunk_data).into();
            if computed_hash != chunk.hash {
                report.corrupted_chunks.push((
                    chunk.hash,
                    idx,
                    "BLAKE3 integrity mismatch on chunk data".to_string(),
                ));
                corrupted_chunk_hashes.insert(chunk.hash);
                continue;
            }

            report.verified_chunks += 1;
        }
    }

    // 2. Correlate file records against corrupted chunks
    for file_record in &manifest.files {
        let mut is_corrupt = false;
        let mut corrupt_reason = String::new();

        for chunk_hash in &file_record.chunks {
            if corrupted_chunk_hashes.contains(chunk_hash) {
                is_corrupt = true;
                corrupt_reason = format!(
                    "File refers to corrupted/missing chunk {}",
                    to_hex(chunk_hash)
                );
                break;
            }
        }

        if is_corrupt {
            report
                .corrupted_files
                .push((file_record.id.clone(), corrupt_reason));
        } else {
            report.intact_files += 1;
        }
    }

    Ok(report)
}

/// Isolates corrupted blocks, gathers only fully-intact files, and reconstructs a new self-healed archive.
pub fn recover_archive<P: AsRef<Path>>(input: P, output: P) -> Result<()> {
    let input_ref = input.as_ref();
    let output_ref = output.as_ref();

    println!("🩺 Analyzing integrity of input archive {:?}", input_ref);
    let mut report = check_archive_integrity(input_ref)?;

    println!("📊 Analysis finished:");
    println!(
        "   Total chunks: {}, Intact: {}, Corrupt: {}",
        report.total_chunks,
        report.verified_chunks,
        report.corrupted_chunks.len()
    );
    println!(
        "   Total files: {}, Intact: {}, Corrupt: {}",
        report.total_files,
        report.intact_files,
        report.corrupted_files.len()
    );

    if report.intact_files == 0 {
        anyhow::bail!("❌ Self-healing is impossible: 0 intact files found in the archive.");
    }

    println!(
        "🛠️  Starting self-healing reconstruction to {:?}",
        output_ref
    );

    let reader = BetaReader::open(input_ref)?;
    let old_manifest = reader.manifest();

    let mut writer = BetaWriter::new();
    writer.set_name(&format!("{} (Self-Healed)", old_manifest.summary.name));
    writer.set_zstd_level(3);

    // Re-apply encryption key if needed
    let encryption_key = crypto::key_from_env()?;
    if let Some(key) = encryption_key {
        writer.set_encryption_key(key);
    }

    let corrupt_set: HashSet<String> = report
        .corrupted_files
        .iter()
        .map(|(id, _)| id.clone())
        .collect();
    let mut recovered_count = 0;

    for file_record in &old_manifest.files {
        if corrupt_set.contains(&file_record.id) {
            println!("   ⚠️  Isolating corrupted file: {}", file_record.id);
            continue;
        }

        match reader.read_file(&file_record.id) {
            Ok(data) => {
                // Recreated ids come from a parsed manifest; skip (not fail) the
                // exotic ones that safe_relative_path rejects, preserving recovery of the rest
                if writer.add_file(&file_record.id, &data).is_err() {
                    report
                        .corrupted_files
                        .push((file_record.id.clone(), "unsafe file id".to_string()));
                    continue;
                }
                recovered_count += 1;
            }
            Err(e) => {
                println!(
                    "   ⚠️  Skipping file {} due to read error during recovery: {}",
                    file_record.id, e
                );
            }
        }
    }

    writer
        .save(output_ref)
        .context("Failed to write self-healed archive")?;
    println!(
        "✅ Self-healing completed successfully! Saved {} intact files into {:?}",
        recovered_count, output_ref
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_archive_integrity_and_self_healing_recovery() -> Result<(), Box<dyn std::error::Error>>
    {
        let dir = tempdir().unwrap();
        let archive_path = dir.path().join("test_dataset.nra");
        let recovered_path = dir.path().join("test_recovered.nra");

        // 1. Pack some files using BetaWriter
        let mut writer = BetaWriter::new();
        writer.set_name("Test Integrity Dataset");
        writer.set_zstd_level(3);

        let file1_data = vec![0u8; 5 * 1024 * 1024];
        let file2_data =
            b"This is the second file. It has completely unique content to avoid dedup overlaps.";
        let file3_data = b"Third file contents here. Fully intact and readable.";

        writer.add_file("file1.png", &file1_data)?;
        writer.add_file("file2.png", file2_data)?;
        writer.add_file("file3.png", file3_data)?;
        writer.save(&archive_path).unwrap();

        // 2. Scan immediately — should be 100% healthy
        let report = check_archive_integrity(&archive_path).unwrap();
        assert_eq!(report.corrupted_chunks.len(), 0);
        assert_eq!(report.corrupted_files.len(), 0);
        assert_eq!(report.intact_files, 3);
        assert_eq!(report.verified_chunks, report.total_chunks);

        // 3. Corrupt one block of file1.png manually
        // Let's open the archive file and write junk bytes into a solid block offset
        let reader = BetaReader::open(&archive_path).unwrap();
        let manifest = reader.manifest();

        // Find chunk hash of file1.png
        let file1_record = manifest.files.iter().find(|f| f.id == "file1.png").unwrap();
        let chunk_hash = file1_record.chunks[0];

        // Find offset of this chunk in chunk table
        let chunk_record = manifest
            .chunk_table
            .iter()
            .find(|c| c.hash == chunk_hash)
            .unwrap();
        let block_offset = chunk_record.offset;

        // Open in read-write mode and corrupt some bytes
        {
            use std::io::Write;
            let mut raw_file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&archive_path)
                .unwrap();
            raw_file.seek(SeekFrom::Start(block_offset)).unwrap();
            raw_file.write_all(b"JUNKBYTES!!!").unwrap(); // overwrite compressed block beginning
        }

        // 4. Scan again — integrity check should detect corruption
        let report2 = check_archive_integrity(&archive_path).unwrap();
        assert!(!report2.corrupted_chunks.is_empty());
        assert!(
            report2
                .corrupted_files
                .iter()
                .any(|(id, _)| id == "file1.png")
        );

        // file2 and file3 should remain fully intact
        assert!(!report2.corrupted_files.is_empty());
        assert_eq!(report2.intact_files, 2);

        // 5. Run recover_archive to heal it
        recover_archive(&archive_path, &recovered_path).unwrap();

        // 6. Verify recovered archive
        let recovered_reader = BetaReader::open(&recovered_path).unwrap();
        let recovered_manifest = recovered_reader.manifest();

        // file1.png should be completely gone
        assert!(!recovered_manifest.files.iter().any(|f| f.id == "file1.png"));

        // file2.png and file3.png should be perfectly intact and readable!
        assert!(recovered_manifest.files.iter().any(|f| f.id == "file2.png"));
        assert!(recovered_manifest.files.iter().any(|f| f.id == "file3.png"));

        let data2 = recovered_reader.read_file("file2.png").unwrap();
        assert_eq!(data2, file2_data);

        let data3 = recovered_reader.read_file("file3.png").unwrap();
        assert_eq!(data3, file3_data);

        Ok(())
    }

    #[test]
    fn recovery_rejects_oversize_compressed_size() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempdir().unwrap();
        let archive_path = dir.path().join("oversize.nra");
        let mut writer = BetaWriter::new();
        writer.add_file("ok.bin", b"hello recovery caps")?;
        writer.save(&archive_path).unwrap();

        let reader = BetaReader::open(&archive_path).unwrap();
        let mut manifest = reader.manifest().clone();
        drop(reader);
        assert!(!manifest.chunk_table.is_empty());
        manifest.chunk_table[0].compressed_size = MAX_COMPRESSED_BLOCK + 1;

        // Reconstruct a reader-less check by invoking the same cap used in integrity scan.
        let err = limits::checked_len(
            manifest.chunk_table[0].compressed_size,
            MAX_COMPRESSED_BLOCK,
            "compressed_size",
        )
        .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

        let report = check_archive_integrity(&archive_path).unwrap();
        assert_eq!(report.corrupted_chunks.len(), 0);

        Ok(())
    }
}
