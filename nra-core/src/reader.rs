use crate::checksum::calc_crc32;
use crate::compression::decompress_zstd;
use crate::format::{HEADER_SIZE, NraHeader};
use crate::limits::{self, MAX_COMPRESSED_BLOCK, MAX_FILE_ORIGINAL, MAX_MANIFEST_BYTES};
use crate::manifest::{Compression, FileRecord, Manifest};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

pub struct NraReader {
    file: File,
    #[allow(dead_code)] // Retained for future footer verification and version checks
    header: NraHeader,
    manifest: Manifest,
}

impl NraReader {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let mut file = File::open(path)?;

        // Read and validate 32-byte header
        let mut header_buf = [0u8; HEADER_SIZE];
        file.read_exact(&mut header_buf)?;
        let header = NraHeader::from_bytes(&header_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let manifest_len =
            limits::checked_len(header.manifest_size, MAX_MANIFEST_BYTES, "manifest_size")?;

        // Read manifest
        let mut manifest_buf = vec![0u8; manifest_len];
        file.seek(SeekFrom::Start(header.manifest_offset))?;
        file.read_exact(&mut manifest_buf)?;

        let manifest = Manifest::deserialize(&manifest_buf)?;

        Ok(Self {
            file,
            header,
            manifest,
        })
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn file_ids(&self) -> Vec<&str> {
        self.manifest.files.iter().map(|f| f.id.as_str()).collect()
    }

    pub fn get_file_record(&self, file_id: &str) -> Option<&FileRecord> {
        self.manifest.files.iter().find(|f| f.id == file_id)
    }

    pub fn read_file(&mut self, file_id: &str) -> io::Result<Vec<u8>> {
        let record = self
            .get_file_record(file_id)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "File not found in manifest"))?;

        // Copy fields to release the immutable borrow on self before mutating self.file
        let offset = record.offset;
        let inner_offset = record.inner_offset;
        let compressed_size = record.compressed_size as usize;
        let original_size = record.original_size;
        let expected_crc = record.crc32;
        let compression = record.compression;

        let original_len = limits::checked_len(original_size, MAX_FILE_ORIGINAL, "original_size")?;
        let compressed_len = limits::checked_len(
            compressed_size as u64,
            MAX_COMPRESSED_BLOCK,
            "compressed_size",
        )?;

        let mut buf = vec![0u8; compressed_len];
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.read_exact(&mut buf)?;

        // Verify CRC32 BEFORE decompression (protects against corrupted input)
        let computed_crc = calc_crc32(&buf);
        if computed_crc != expected_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "CRC32 mismatch for '{}': expected 0x{:08X}, got 0x{:08X}",
                    file_id, expected_crc, computed_crc
                ),
            ));
        }

        // Decompress based on per-file compression field
        let decompressed = match compression {
            Compression::Zstd => decompress_zstd(&buf)?,
            Compression::None => buf,
            Compression::Lz4 => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "LZ4 decompression not implemented yet",
                ));
            }
        };

        // Extract the specific file from the chunk using inner_offset
        let start = inner_offset as usize;
        let end = start
            .checked_add(original_len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Inner offset overflow"))?;

        if end > decompressed.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Inner offset out of bounds",
            ));
        }

        Ok(decompressed[start..end].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::NraHeader;

    #[test]
    fn open_rejects_1gib_manifest_size() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("huge_manifest.nra");
        let mut header = NraHeader::new(1_073_741_824, 32);
        header.manifest_size = 1_073_741_824;
        let mut bytes = header.to_bytes().to_vec();
        bytes.resize(64, 0);
        std::fs::write(&path, &bytes).unwrap();
        let err = match NraReader::open(&path) {
            Ok(_) => panic!("expected InvalidData for oversized manifest"),
            Err(e) => e,
        };
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("manifest_size"));
    }
}
