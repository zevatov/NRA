//! Landmarked Varint Manifest Indexing (LEB128)
//!
//! Compresses file record indexes (block offsets, inner offsets, compressed size, original size)
//! using space-efficient variable-length integer encoding (LEB128), while keeping lookup
//! performance at O(1) via 64-byte cache-line aligned physical seek landmarks every K=128 records.

use std::io;
use crate::manifest::{FlatFileRecord, FlatManifest};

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
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Varint truncated"));
        }
        let byte = buf[*pos];
        *pos += 1;
        val |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            break;
        }
        shift += 7;
        if shift >= 64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Varint overflow"));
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
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Varint u32 overflow"));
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
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Hash field truncated in varint parser"));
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
    pub fn to_flat_manifest(&self) -> FlatManifest {
        let mut records = Vec::with_capacity(self.total_files as usize);
        let mut pos = 0;
        
        for _ in 0..self.total_files {
            if let Ok(rec) = deserialize_record(&self.varint_data, &mut pos) {
                records.push(rec);
            } else {
                break;
            }
        }

        FlatManifest {
            total_files: self.total_files,
            total_chunks: self.total_chunks,
            total_original_bytes: self.total_original_bytes,
            total_stored_bytes: self.total_stored_bytes,
            records,
            string_table: self.string_table.clone(),
            uuid: self.uuid,
        }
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
        if buf.len() < 52 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Varint manifest truncated"));
        }
        if !buf.starts_with(MANIFEST_MAGIC_V6) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid varint manifest magic"));
        }

        let total_files = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let total_chunks = u32::from_le_bytes(buf[8..12].try_into().unwrap());
        let total_original_bytes = u64::from_le_bytes(buf[12..20].try_into().unwrap());
        let total_stored_bytes = u64::from_le_bytes(buf[20..28].try_into().unwrap());
        
        let mut uuid = [0u8; 16];
        uuid.copy_from_slice(&buf[28..44]);
        
        let landmarks_count = u32::from_le_bytes(buf[44..48].try_into().unwrap()) as usize;
        
        // Locate landmarks aligned start
        let landmarks_start = (48 + 64 - 1) / 64 * 64;
        let landmarks_end = landmarks_start + landmarks_count * 8;
        
        if buf.len() < landmarks_end + 4 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Varint manifest truncated before varint data size"));
        }

        let mut landmarks = Vec::with_capacity(landmarks_count);
        for i in 0..landmarks_count {
            let offset = landmarks_start + i * 8;
            landmarks.push(u64::from_le_bytes(buf[offset..offset + 8].try_into().unwrap()));
        }

        let varint_data_size = u32::from_le_bytes(buf[landmarks_end..landmarks_end + 4].try_into().unwrap()) as usize;
        let varint_data_start = landmarks_end + 4;
        let varint_data_end = varint_data_start + varint_data_size;

        if buf.len() < varint_data_end {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Varint manifest truncated in varint data section"));
        }

        let varint_data = buf[varint_data_start..varint_data_end].to_vec();
        let string_table = buf[varint_data_end..].to_vec();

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
        if buf.len() < 52 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Manifest too short"));
        }
        if !buf.starts_with(MANIFEST_MAGIC_V6) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid manifest magic"));
        }

        let landmarks_count = u32::from_le_bytes(buf[44..48].try_into().unwrap()) as usize;
        let landmarks_start = (48 + 64 - 1) / 64 * 64;
        let landmarks_end = landmarks_start + landmarks_count * 8;

        let landmark_idx = index / 128;
        let local_idx = index % 128;

        if landmark_idx >= landmarks_count {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Index out of bounds"));
        }

        let landmark_offset = landmarks_start + landmark_idx * 8;
        let absolute_varint_offset = u64::from_le_bytes(buf[landmark_offset..landmark_offset + 8].try_into().unwrap()) as usize;

        let varint_data_start = landmarks_end + 4;
        let mut pos = varint_data_start + absolute_varint_offset;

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
}
