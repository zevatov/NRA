pub const MAGIC_BYTES: [u8; 4] = [0x4E, 0x52, 0x41, 0x00]; // "NRA\0"
pub const FORMAT_VERSION: u16 = 3;
pub const HEADER_SIZE: usize = 32;

/// NRA Binary Header Layout (32 bytes, Little-Endian):
///
/// ```text
/// Offset  Size  Field
/// 0x00    4     Magic bytes ("NRA\0")
/// 0x04    2     Format version (u16)
/// 0x06    2     Flags (bitfield, reserved)
/// 0x08    8     Manifest offset (u64) — always 32 for v1
/// 0x10    8     Manifest size in bytes (u64)
/// 0x18    8     Data section offset (u64)
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NraHeader {
    pub version: u16,
    pub flags: u16,
    pub manifest_offset: u64,
    pub manifest_size: u64,
    pub data_section_offset: u64,
}

impl NraHeader {
    pub fn new(manifest_size: u64, data_section_offset: u64) -> Self {
        Self::new_with_block_size(manifest_size, data_section_offset, 4 * 1024 * 1024)
    }

    pub fn new_with_block_size(
        manifest_size: u64,
        data_section_offset: u64,
        block_size: usize,
    ) -> Self {
        Self {
            version: FORMAT_VERSION,
            flags: block_size.div_ceil(1024) as u16, // block size in KB
            manifest_offset: HEADER_SIZE as u64,
            manifest_size,
            data_section_offset,
        }
    }

    pub fn block_size(&self) -> usize {
        if self.flags == 0 {
            4 * 1024 * 1024
        } else {
            self.flags as usize * 1024
        }
    }

    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..4].copy_from_slice(&MAGIC_BYTES);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.flags.to_le_bytes());
        buf[8..16].copy_from_slice(&self.manifest_offset.to_le_bytes());
        buf[16..24].copy_from_slice(&self.manifest_size.to_le_bytes());
        buf[24..32].copy_from_slice(&self.data_section_offset.to_le_bytes());
        buf
    }

    pub fn from_bytes(buf: &[u8; HEADER_SIZE]) -> Result<Self, &'static str> {
        if buf[0..4] != MAGIC_BYTES {
            return Err("Invalid NRA magic bytes");
        }
        let version = u16::from_le_bytes([buf[4], buf[5]]);
        if version == 0 || version > FORMAT_VERSION {
            return Err("Unsupported NRA format version");
        }
        let flags = u16::from_le_bytes([buf[6], buf[7]]);
        let mut manifest_offset_bytes = [0u8; 8];
        manifest_offset_bytes.copy_from_slice(&buf[8..16]);
        let manifest_offset = u64::from_le_bytes(manifest_offset_bytes);
        let mut manifest_size_bytes = [0u8; 8];
        manifest_size_bytes.copy_from_slice(&buf[16..24]);
        let manifest_size = u64::from_le_bytes(manifest_size_bytes);
        let mut data_section_offset_bytes = [0u8; 8];
        data_section_offset_bytes.copy_from_slice(&buf[24..32]);
        let data_section_offset = u64::from_le_bytes(data_section_offset_bytes);

        if manifest_offset < HEADER_SIZE as u64 {
            return Err("Manifest offset is inside the header region");
        }

        Ok(Self {
            version,
            flags,
            manifest_offset,
            manifest_size,
            data_section_offset,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_roundtrip() {
        let header = NraHeader::new(512, 544);
        let bytes = header.to_bytes();
        let parsed = NraHeader::from_bytes(&bytes).unwrap();
        assert_eq!(header, parsed);
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = [0u8; HEADER_SIZE];
        bytes[0..4].copy_from_slice(b"ZIP\0");
        assert!(NraHeader::from_bytes(&bytes).is_err());
    }

    #[test]
    fn rejects_future_version() {
        let mut header = NraHeader::new(0, 32);
        header.version = 99;
        let bytes = header.to_bytes();
        assert!(NraHeader::from_bytes(&bytes).is_err());
    }

    #[test]
    fn header_size_is_32_bytes() {
        assert_eq!(HEADER_SIZE, 32);
        let header = NraHeader::new(512, 544);
        assert_eq!(header.to_bytes().len(), 32);
    }
}
