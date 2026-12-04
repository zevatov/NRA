//! Landmarked Varint Manifest Indexing (LEB128)
//!
//! Compresses file record indexes (block offsets, inner offsets, compressed size, original size)
//! using space-efficient variable-length integer encoding (LEB128), while keeping lookup
//! performance at O(1) via 64-byte cache-line aligned physical seek landmarks every K=128 records.

use crate::manifest::{FlatFileRecord, FlatManifest};
use std::io;

/// Serialized magic for Landmarked Varint Manifest: b"NRA\x06"
pub const MANIFEST_MAGIC_V6: &[u8; 4] = b"NRA\x06";

/// Struct representing a compressed Varint Landmarked Manifest.
#[derive(Debug, Clone)]
pub struct VarintManifest {
    pub total_files: u32,
    pub total_chunks: u32,
    pub total_original_bytes: u64,
    pub total_stored_bytes: u64,
    pub uuid: [u8; 16],
    /// Byte offsets within `varint_data` where every 128th record begins
    pub landmarks: Vec<u64>,
    /// Compact serialized varint records
    pub varint_data: Vec<u8>,
    /// Shared file name string table
    pub string_table: Vec<u8>,
}

/// Helper to encode a u64 integer into a LEB128 byte stream.
pub fn encode_varint_u64(mut val: u64, buf: &mut Vec<u8>) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Helper to decode a u64 integer from a LEB128 byte stream at a given position.
pub fn decode_varint_u64(buf: &[u8], pos: &mut usize) -> io::Result<u64> {
    let mut val = 0u64;
    let mut shift = 0;
    loop {
        if *pos >= buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Varint truncated",
            ));
        }
        let byte = buf[*pos];
        *pos += 1;
        val |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            break;
        }
        shift += 7;
        if shift >= 64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Varint overflow",
            ));
        }
    }
    Ok(val)
}

/// Helper to encode a u32 integer into a LEB128 byte stream.
pub fn encode_varint_u32(val: u32, buf: &mut Vec<u8>) {
    encode_varint_u64(val as u64, buf);
}

/// Helper to decode a u32 integer from a LEB128 byte stream.
pub fn decode_varint_u32(buf: &[u8], pos: &mut usize) -> io::Result<u32> {
    let val = decode_varint_u64(buf, pos)?;
    if val > u32::MAX as u64 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Varint u32 overflow",
        ));
    }
    Ok(val as u32)
}

/// Serialize a single file record using LEB128 compact varints.
pub fn serialize_record(rec: &FlatFileRecord, buf: &mut Vec<u8>) {
    // 1. Hash (always 32 bytes)
    buf.extend_from_slice(&rec.hash);
    // 2. Block offset (varint)
    encode_varint_u64(rec.block_offset, buf);
    // 3. Inner offset (varint)
    encode_varint_u32(rec.inner_offset, buf);
    // 4. Original size (varint)
    encode_varint_u32(rec.original_size, buf);
    // 5. Compressed size (varint)
    encode_varint_u32(rec.compressed_size, buf);
    // 6. CRC32 (varint)
    encode_varint_u32(rec.crc32, buf);
    // 7. Flags (varint)
    encode_varint_u32(rec.flags, buf);
    // 8. String offset (varint)
    encode_varint_u32(rec.string_offset, buf);
}

/// Deserialize a single file record from LEB128 compact varints.
pub fn deserialize_record(buf: &[u8], pos: &mut usize) -> io::Result<FlatFileRecord> {
    if *pos + 32 > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Hash field truncated in varint parser",
        ));
    }
    let mut hash = [0u8; 32];
    hash.copy_from_slice(&buf[*pos..*pos + 32]);
    *pos += 32;

    let block_offset = decode_varint_u64(buf, pos)?;
    let inner_offset = decode_varint_u32(buf, pos)?;
    let original_size = decode_varint_u32(buf, pos)?;
    let compressed_size = decode_varint_u32(buf, pos)?;
    let crc32 = decode_varint_u32(buf, pos)?;
    let flags = decode_varint_u32(buf, pos)?;
    let string_offset = decode_varint_u32(buf, pos)?;

    Ok(FlatFileRecord {
        hash,
        block_offset,
        inner_offset,
        original_size,
        compressed_size,
        crc32,
        flags,
        string_offset,
    })
}

impl VarintManifest {
    /// Build a VarintManifest from a conventional FlatManifest by compressing its records.
    pub fn from_flat_manifest(flat: &FlatManifest) -> Self {
        let mut landmarks = Vec::new();
        let mut varint_data = Vec::new();

        for (i, rec) in flat.records.iter().enumerate() {
            if i % 128 == 0 {
                // Record the byte position of the landmark
                landmarks.push(varint_data.len() as u64);
            }
            serialize_record(rec, &mut varint_data);
        }

        Self {
            total_files: flat.total_files,
            total_chunks: flat.total_chunks,
            total_original_bytes: flat.total_original_bytes,
            total_stored_bytes: flat.total_stored_bytes,
            uuid: flat.uuid,
            landmarks,
            varint_data,
            string_table: flat.string_table.clone(),
        }
    }

    /// Convert the compact VarintManifest back to a conventional FlatManifest.
    ///
    /// Fallible and bounded: `total_files` из заголовка не определяет аллокацию,
    /// capacity ограничена фактическим размером varint-данных (F002).
    pub fn to_flat_manifest(&self) -> io::Result<FlatManifest> {
        // Верхняя граница числа записей: каждая запись ≥ 32 байт хэша,
        // поэтому записей не больше, чем varint_data.len() / 32 + запас varint-полей.
        let max_records = self.total_files.min((self.varint_data.len() / 32) as u32) as usize;
        let mut records = Vec::new();
        records.try_reserve(max_records).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "varint record count too large to allocate",
            )
        })?;
        let mut pos = 0;

        for _ in 0..max_records {
            match deserialize_record(&self.varint_data, &mut pos) {
                Ok(rec) => records.push(rec),
                // Усечённый или битый varint — InvalidData вместо тихой обрезки
                Err(e) => return Err(e),
            }
        }

        if (records.len() as u32) != self.total_files && self.total_files != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "varint manifest claims {} files, decoded {}",
                    self.total_files,
                    records.len()
                ),
            ));
        }

        Ok(FlatManifest {
            total_files: self.total_files,
            total_chunks: self.total_chunks,
            total_original_bytes: self.total_original_bytes,
            total_stored_bytes: self.total_stored_bytes,
            records,
            string_table: self.string_table.clone(),
            uuid: self.uuid,
        })
    }

    /// Serialize the entire VarintManifest into a single contiguous byte slice.
    pub fn serialize(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        // 1. Magic
        buf.extend_from_slice(MANIFEST_MAGIC_V6);
        // 2. Summary header
        buf.extend_from_slice(&self.total_files.to_le_bytes());
        buf.extend_from_slice(&self.total_chunks.to_le_bytes());
        buf.extend_from_slice(&self.total_original_bytes.to_le_bytes());
        buf.extend_from_slice(&self.total_stored_bytes.to_le_bytes());
        // 3. UUID (16 bytes)
        buf.extend_from_slice(&self.uuid);
        // 4. Landmarks size
        let landmarks_count = self.landmarks.len() as u32;
        buf.extend_from_slice(&landmarks_count.to_le_bytes());

        // Align landmarks array to 64-byte boundary to avoid false sharing / misaligned access
        let current_len = buf.len();
        let padding = (64 - (current_len % 64)) % 64;
        buf.extend_from_slice(&vec![0u8; padding]);

        for &landmark in &self.landmarks {
            buf.extend_from_slice(&landmark.to_le_bytes());
        }

        // 5. Varint data size and Varint data
        let varint_data_size = self.varint_data.len() as u32;
        buf.extend_from_slice(&varint_data_size.to_le_bytes());
        buf.extend_from_slice(&self.varint_data);

        // 6. String table
        buf.extend_from_slice(&self.string_table);

        buf
    }

    /// Deserialize a VarintManifest from a contiguous byte slice.
    pub fn deserialize(buf: &[u8]) -> io::Result<Self> {
        use crate::limits::{
            self, MAX_MANIFEST_BYTES, MAX_PATH, MAX_VARINT_DATA, MAX_VARINT_LANDMARKS,
        };

        if buf.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Varint manifest exceeds MAX_MANIFEST_BYTES",
            ));
        }
        if buf.len() < 52 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Varint manifest truncated",
            ));
        }
        if !buf.starts_with(MANIFEST_MAGIC_V6) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid varint manifest magic",
            ));
        }

        let total_files = limits::read_u32_le(buf, 4)?;
        let total_chunks = limits::read_u32_le(buf, 8)?;
        let total_original_bytes = limits::read_u64_le(buf, 12)?;
        let total_stored_bytes = limits::read_u64_le(buf, 20)?;
        let uuid = limits::read_array::<16>(buf, 28)?;
        let landmarks_count = limits::read_u32_le(buf, 44)? as usize;
        if landmarks_count > MAX_VARINT_LANDMARKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Varint landmarks_count exceeds MAX_VARINT_LANDMARKS",
            ));
        }

        // Locate landmarks aligned start
        let landmarks_start: usize = 48_usize.div_ceil(64) * 64;
        let landmarks_bytes = landmarks_count.checked_mul(8).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Varint landmarks overflow")
        })?;
        let landmarks_end = landmarks_start
            .checked_add(landmarks_bytes)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Varint landmarks overflow")
            })?;

        if buf.len() < landmarks_end.saturating_add(4) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Varint manifest truncated before varint data size",
            ));
        }

        let mut landmarks = Vec::new();
        landmarks.try_reserve(landmarks_count).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Varint landmarks_count too large to allocate",
            )
        })?;
        for i in 0..landmarks_count {
            let offset = landmarks_start + i * 8;
            landmarks.push(limits::read_u64_le(buf, offset)?);
        }

        let varint_data_size = limits::read_u32_le(buf, landmarks_end)? as usize;
        if varint_data_size > MAX_VARINT_DATA {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "varint_data_size exceeds MAX_VARINT_DATA",
            ));
        }
        let varint_data_start = landmarks_end + 4;
        let varint_data_end = varint_data_start
            .checked_add(varint_data_size)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Varint data size overflow")
            })?;

        if buf.len() < varint_data_end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Varint manifest truncated in varint data section",
            ));
        }

        let varint_data = buf[varint_data_start..varint_data_end].to_vec();
        let string_table = buf[varint_data_end..].to_vec();
        for name in string_table.split(|b| *b == 0) {
            if name.len() > MAX_PATH {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Varint manifest path exceeds MAX_PATH",
                ));
            }
        }

        Ok(Self {
            total_files,
            total_chunks,
            total_original_bytes,
            total_stored_bytes,
            uuid,
            landmarks,
            varint_data,
            string_table,
        })
    }

    /// Fast O(1) + O(K) local look-ahead record seek by index on raw bytes.
    pub fn lookup_raw(buf: &[u8], index: usize) -> io::Result<FlatFileRecord> {
        use crate::limits::{self, MAX_VARINT_LANDMARKS};

        if buf.len() < 52 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Manifest too short",
            ));
        }
        if !buf.starts_with(MANIFEST_MAGIC_V6) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid manifest magic",
            ));
        }

        let landmarks_count = limits::read_u32_le(buf, 44)? as usize;
        if landmarks_count > MAX_VARINT_LANDMARKS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Varint landmarks_count exceeds MAX_VARINT_LANDMARKS",
            ));
        }
        let landmarks_start: usize = 48_usize.div_ceil(64) * 64;
        let landmarks_bytes = landmarks_count.checked_mul(8).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Varint landmarks overflow")
        })?;
        let landmarks_end = landmarks_start
            .checked_add(landmarks_bytes)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Varint landmarks overflow")
            })?;

        let landmark_idx = index / 128;
        let local_idx = index % 128;

        if landmark_idx >= landmarks_count {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Index out of bounds",
            ));
        }

        let landmark_offset = landmarks_start + landmark_idx * 8;
        let absolute_varint_offset = limits::read_u64_le(buf, landmark_offset)? as usize;

        let varint_data_start = landmarks_end + 4;
        let mut pos = varint_data_start
            .checked_add(absolute_varint_offset)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Varint landmark offset overflow",
                )
            })?;

        let mut rec = deserialize_record(buf, &mut pos)?;
        for _ in 0..local_idx {
            rec = deserialize_record(buf, &mut pos)?;
        }

        Ok(rec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_varint_manifest_roundtrip() {
        let mut string_table = Vec::new();
        string_table.extend_from_slice(b"sample_0.png\0sample_1.bin\0");

        let rec0 = FlatFileRecord {
            hash: [7u8; 32],
            block_offset: 4096,
            inner_offset: 0,
            original_size: 16384,
            compressed_size: 8192,
            crc32: 999999,
            flags: 1,
            string_offset: 0,
        };

        let rec1 = FlatFileRecord {
            hash: [9u8; 32],
            block_offset: 12288,
            inner_offset: 40,
            original_size: 44444,
            compressed_size: 12121,
            crc32: 888888,
            flags: 0,
            string_offset: 13,
        };

        let flat = FlatManifest {
            total_files: 2,
            total_chunks: 2,
            total_original_bytes: 60828,
            total_stored_bytes: 20313,
            records: vec![rec0, rec1],
            string_table,
            uuid: [5u8; 16],
        };

        let varint_man = VarintManifest::from_flat_manifest(&flat);
        assert_eq!(varint_man.landmarks.len(), 1);
        assert_eq!(varint_man.landmarks[0], 0);

        let serialized = varint_man.serialize();
        assert!(serialized.starts_with(MANIFEST_MAGIC_V6));

        let deserialized = VarintManifest::deserialize(&serialized).unwrap();
        assert_eq!(deserialized.total_files, 2);
        assert_eq!(deserialized.uuid, [5u8; 16]);

        let lookup_rec0 = VarintManifest::lookup_raw(&serialized, 0).unwrap();
        assert_eq!(lookup_rec0.block_offset, 4096);
        assert_eq!(lookup_rec0.crc32, 999999);
        assert_eq!(lookup_rec0.original_size, 16384);

        let lookup_rec1 = VarintManifest::lookup_raw(&serialized, 1).unwrap();
        assert_eq!(lookup_rec1.block_offset, 12288);
        assert_eq!(lookup_rec1.compressed_size, 12121);
        assert_eq!(lookup_rec1.string_offset, 13);
    }

    #[test]
    fn malformed_huge_landmarks_count_errors_without_alloc() {
        let mut buf = vec![0u8; 64];
        buf[0..4].copy_from_slice(MANIFEST_MAGIC_V6);
        buf[44..48].copy_from_slice(&u32::MAX.to_le_bytes());
        let err = VarintManifest::deserialize(&buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("MAX_VARINT_LANDMARKS"));
    }

    #[test]
    fn malformed_truncated_varint_errors() {
        let mut buf = vec![0u8; 52];
        buf[0..4].copy_from_slice(MANIFEST_MAGIC_V6);
        buf[44..48].copy_from_slice(&1u32.to_le_bytes());
        let err = VarintManifest::deserialize(&buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn malformed_oversize_varint_data_errors() {
        let mut buf = vec![0u8; 128];
        buf[0..4].copy_from_slice(MANIFEST_MAGIC_V6);
        buf[44..48].copy_from_slice(&0u32.to_le_bytes());
        let landmarks_end = 64;
        buf[landmarks_end..landmarks_end + 4].copy_from_slice(
            &((crate::limits::MAX_VARINT_DATA as u32).saturating_add(1)).to_le_bytes(),
        );
        let err = VarintManifest::deserialize(&buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("MAX_VARINT_DATA"));
    }
}
