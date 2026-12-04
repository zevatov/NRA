//! Codec abstraction: Zstd (best ratio) or LZ4 (fastest decompression).
//!
//! Each compressed block stores a 1-byte codec tag before the payload:
//!   0x01 = Zstd
//!   0x02 = LZ4
//!
//! On read, the tag is auto-detected so old and new archives coexist.

use std::io;

/// Compression codec selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Codec {
    /// None: No compression. High-speed raw access.
    None = 0x00,
    /// Zstd: Best compression ratio. Default for archival workloads.
    Zstd = 0x01,
    /// LZ4: ~3x faster decompression. Use for real-time inference pipelines.
    Lz4 = 0x02,
    /// Dynamic: Automatically select codec per block based on entropy.
    Dynamic = 0xFF,
}

impl Codec {
    pub fn from_tag(tag: u8) -> io::Result<Self> {
        match tag {
            0x00 => Ok(Codec::None),
            0x01 => Ok(Codec::Zstd),
            0x02 => Ok(Codec::Lz4),
            0xFF => Ok(Codec::Dynamic),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unknown codec tag: 0x{:02X}", tag),
            )),
        }
    }

    pub fn tag(self) -> u8 {
        self as u8
    }
}

/// Calculate Shannon entropy of a slice of bytes.
pub fn calculate_entropy(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let len = data.len() as f64;
    let mut entropy = 0.0;
    for &count in &counts {
        if count > 0 {
            let p = count as f64 / len;
            entropy -= p * p.log2();
        }
    }
    entropy
}

/// Compress data with the specified codec. Prepends a 1-byte codec tag.
/// Compress data with the specified codec. Prepends a 1-byte codec tag.
pub fn compress(
    data: &[u8],
    codec: Codec,
    zstd_level: i32,
    dictionary: Option<&[u8]>,
) -> io::Result<Vec<u8>> {
    let compressed = match codec {
        Codec::None => data.to_vec(),
        Codec::Zstd => {
            const SUB_FRAME_SIZE: usize = 256 * 1024; // 256 KB
            if data.len() > SUB_FRAME_SIZE {
                let mut out_bytes = Vec::new();
                for chunk in data.chunks(SUB_FRAME_SIZE) {
                    let compressed_chunk = if let Some(dict) = dictionary {
                        let mut encoder =
                            zstd::stream::Encoder::with_dictionary(Vec::new(), zstd_level, dict)?;
                        std::io::Write::write_all(&mut encoder, chunk)?;
                        encoder.finish()?
                    } else {
                        zstd::encode_all(chunk, zstd_level)?
                    };
                    out_bytes.extend_from_slice(&compressed_chunk);
                }
                out_bytes
            } else {
                if let Some(dict) = dictionary {
                    let mut encoder =
                        zstd::stream::Encoder::with_dictionary(Vec::new(), zstd_level, dict)?;
                    std::io::Write::write_all(&mut encoder, data)?;
                    encoder.finish()?
                } else {
                    zstd::encode_all(data, zstd_level)?
                }
            }
        }
        Codec::Lz4 => lz4_flex::compress_prepend_size(data).to_vec(),
        Codec::Dynamic => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Codec::Dynamic must be resolved to a specific codec before calling compress",
            ));
        }
    };
    let mut out = Vec::with_capacity(1 + compressed.len());
    out.push(codec.tag());
    out.extend_from_slice(&compressed);
    Ok(out)
}

/// Decompress data. Auto-detects codec from the 1-byte tag prefix.
/// Falls back to raw Zstd if the first byte is not a valid tag
/// (backwards compatibility with pre-codec archives).
pub fn decompress(data: &[u8], dictionary: Option<&[u8]>) -> io::Result<Vec<u8>> {
    if data.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Empty block"));
    }

    match Codec::from_tag(data[0]) {
        Ok(Codec::None) => Ok(data[1..].to_vec()),
        Ok(Codec::Zstd) => decompress_zstd_safe(&data[1..], dictionary),
        Ok(Codec::Lz4) => decompress_lz4_safe(&data[1..]),
        _ => decompress_zstd_safe(data, dictionary),
    }
}

/// Decompress a specific slice from a compressed block, avoiding full decompression if possible.
pub fn decompress_slice(
    data: &[u8],
    offset: usize,
    size: usize,
    dictionary: Option<&[u8]>,
) -> io::Result<Vec<u8>> {
    if data.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Empty block"));
    }

    match Codec::from_tag(data[0]) {
        Ok(Codec::None) => {
            let start = 1 + offset;
            let end = start + size;
            if end > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Slice out of bounds",
                ));
            }
            Ok(data[start..end].to_vec())
        }
        Ok(Codec::Zstd) => {
            const SUB_FRAME_SIZE: usize = 256 * 1024;
            let payload = &data[1..];

            // Scan Zstd frame boundaries
            let mut frame_offsets = Vec::new();
            let mut curr = 0;
            while curr < payload.len() {
                frame_offsets.push(curr);
                // Safe query to find the current frame's compressed size
                if let Ok(frame_size) = zstd_safe::find_frame_compressed_size(&payload[curr..]) {
                    if frame_size == 0 || curr + frame_size > payload.len() {
                        break;
                    }
                    curr += frame_size;
                } else {
                    break;
                }
            }

            if frame_offsets.len() > 1 {
                let start_frame = offset / SUB_FRAME_SIZE;
                let end_frame = (offset + size - 1) / SUB_FRAME_SIZE;

                if start_frame < frame_offsets.len() && end_frame < frame_offsets.len() {
                    let mut decompressed_payload = Vec::new();
                    for f in start_frame..=end_frame {
                        let f_start = frame_offsets[f];
                        let f_end = if f + 1 < frame_offsets.len() {
                            frame_offsets[f + 1]
                        } else {
                            payload.len()
                        };
                        let frame_compressed = &payload[f_start..f_end];
                        let frame_decompressed =
                            decompress_zstd_safe(frame_compressed, dictionary)?;
                        decompressed_payload.extend_from_slice(&frame_decompressed);
                    }

                    let slice_start = offset - (start_frame * SUB_FRAME_SIZE);
                    let slice_end = slice_start + size;
                    if slice_end <= decompressed_payload.len() {
                        return Ok(decompressed_payload[slice_start..slice_end].to_vec());
                    }
                }
            }

            let full = decompress_zstd_safe(payload, dictionary)?;
            let end = offset + size;
            if end <= full.len() {
                Ok(full[offset..end].to_vec())
            } else {
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Slice out of bounds in fallback",
                ))
            }
        }
        Ok(Codec::Lz4) => {
            let full = decompress_lz4_safe(&data[1..])?;
            let end = offset + size;
            if end <= full.len() {
                Ok(full[offset..end].to_vec())
            } else {
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Slice out of bounds in LZ4 fallback",
                ))
            }
        }
        _ => {
            let full = decompress_zstd_safe(data, dictionary)?;
            let end = offset + size;
            if end <= full.len() {
                Ok(full[offset..end].to_vec())
            } else {
                Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Slice out of bounds in legacy fallback",
                ))
            }
        }
    }
}

fn decompress_zstd_safe(data: &[u8], dictionary: Option<&[u8]>) -> io::Result<Vec<u8>> {
    use std::io::Read;
    // Единый источник лимитов: limits::MAX_UNCOMPRESSED_BLOCK (F013)
    let max_out = crate::limits::MAX_UNCOMPRESSED_BLOCK as usize;

    let decoder = io::Cursor::new(data);
    let mut output = Vec::new();

    // We cannot easily use the same type variable for Decoder because lifetimes differ,
    // so we just branch the entire read loop.
    if let Some(dict) = dictionary {
        let mut zstd_reader = zstd::stream::Decoder::with_dictionary(decoder, dict)?;
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = zstd_reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            if output.len() + n > max_out {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Decompressed output exceeds {} MiB safety limit",
                        max_out / (1024 * 1024)
                    ),
                ));
            }
            output.extend_from_slice(&buf[..n]);
        }
    } else {
        let mut zstd_reader = zstd::stream::Decoder::new(decoder)?;
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = zstd_reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            if output.len() + n > max_out {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Decompressed output exceeds {} MiB safety limit",
                        max_out / (1024 * 1024)
                    ),
                ));
            }
            output.extend_from_slice(&buf[..n]);
        }
    }

    Ok(output)
}

fn decompress_lz4_safe(data: &[u8]) -> io::Result<Vec<u8>> {
    // Проверяем size-префикс ДО аллокации: LZ4-бомба с префиксом 0xFFFFFFFF
    // не должна резервировать гигабайты (F003/F013)
    let max_out = crate::limits::MAX_UNCOMPRESSED_BLOCK as usize;
    if data.len() < 4 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "LZ4 block shorter than size prefix",
        ));
    }
    let declared = u32::from_le_bytes([data[0], data[1], data[2], data[3]]) as usize;
    if declared > max_out {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("LZ4 declared size {declared} exceeds safety limit {max_out}"),
        ));
    }

    // decompress_size_prepended аллоцирует ровно по уже проверенному префиксу:
    // злонамеренно большой размер отвергнут выше, до любой аллокации
    lz4_flex::decompress_size_prepended(data).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("LZ4 decompression failed: {}", e),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zstd_roundtrip() {
        let original = b"Hello NRA! ".repeat(1000);
        let compressed = compress(&original, Codec::Zstd, 3, None).unwrap();
        assert_eq!(compressed[0], 0x01);
        let decompressed = decompress(&compressed, None).unwrap();
        assert_eq!(decompressed, original);
    }

    #[test]
    fn lz4_roundtrip() {
        let original = b"Fast LZ4 path! ".repeat(1000);
        let compressed = compress(&original, Codec::Lz4, 0, None).unwrap();
        assert_eq!(compressed[0], 0x02);
        let decompressed = decompress(&compressed, None).unwrap();
        assert_eq!(decompressed, original);
    }

    #[test]
    fn legacy_zstd_compat() {
        // Simulate a legacy block (no tag, raw Zstd)
        let original = b"Legacy data".to_vec();
        let raw_zstd = zstd::encode_all(original.as_slice(), 3).unwrap();
        // Legacy blocks don't have a tag, decompress should still work
        let decompressed = decompress(&raw_zstd, None).unwrap();
        assert_eq!(decompressed, original);
    }

    #[test]
    fn none_roundtrip() {
        let original = b"Uncompressed data path! ".repeat(100);
        let compressed = compress(&original, Codec::None, 0, None).unwrap();
        assert_eq!(compressed[0], 0x00);
        let decompressed = decompress(&compressed, None).unwrap();
        assert_eq!(decompressed, original);
    }

    #[test]
    fn test_entropy() {
        let low_entropy = vec![0u8; 100];
        let high_entropy: Vec<u8> = (0..256).map(|i| i as u8).collect();

        assert_eq!(calculate_entropy(&low_entropy), 0.0);
        assert!((calculate_entropy(&high_entropy) - 8.0).abs() < 1e-9);
    }
}
