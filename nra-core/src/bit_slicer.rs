//! NRA Bit-Slicer Module: Implements bit-level and byte-level transposition for floating point embeddings,
//! significantly improving lossless compression ratios under Zstd/LZ4.

use std::slice;

/// Losslessly transposes an array of f32 embeddings into 4 contiguous byte streams.
/// Transposes from N x 4 layout to 4 x N layout (Byte 0, Byte 1, Byte 2, Byte 3 separated).
pub fn transpose_f32(floats: &[f32]) -> Vec<u8> {
    let n = floats.len();
    if n == 0 {
        return Vec::new();
    }

    let mut transposed = vec![0u8; n * 4];

    // Safe cast f32 slice to u8 slice to avoid allocations
    let raw_bytes = unsafe { slice::from_raw_parts(floats.as_ptr() as *const u8, n * 4) };

    // Group bytes: Byte 0, Byte 1, Byte 2, Byte 3 of each f32 respectively
    // This physically separates mantissas, exponents, and signs into continuous arrays
    let (s0, rest) = transposed.split_at_mut(n);
    let (s1, rest2) = rest.split_at_mut(n);
    let (s2, s3) = rest2.split_at_mut(n);

    // Optimized loop (compiles to auto-vectorized SIMD instructions under release mode)
    for i in 0..n {
        let base = i * 4;
        s0[i] = raw_bytes[base];
        s1[i] = raw_bytes[base + 1];
        s2[i] = raw_bytes[base + 2];
        s3[i] = raw_bytes[base + 3];
    }

    transposed
}

/// Reconstructs the original f32 embeddings array from the transposed contiguous byte streams.
pub fn untranspose_f32(transposed: &[u8]) -> Result<Vec<f32>, &'static str> {
    let len = transposed.len();
    if len == 0 {
        return Ok(Vec::new());
    }
    if !len.is_multiple_of(4) {
        return Err("Transposed buffer size must be a multiple of 4 bytes");
    }

    let n = len / 4;
    let mut floats = vec![0.0f32; n];

    // Safe cast f32 destination buffer to u8 slice for direct zero-copy write
    let raw_dest = unsafe { slice::from_raw_parts_mut(floats.as_mut_ptr() as *mut u8, len) };

    let s0 = &transposed[0..n];
    let s1 = &transposed[n..n * 2];
    let s2 = &transposed[n * 2..n * 3];
    let s3 = &transposed[n * 3..len];

    // Reconstruct interleaved float bytes
    for i in 0..n {
        let base = i * 4;
        raw_dest[base] = s0[i];
        raw_dest[base + 1] = s1[i];
        raw_dest[base + 2] = s2[i];
        raw_dest[base + 3] = s3[i];
    }

    Ok(floats)
}

/// Reconstructs the original f32 embeddings array directly into a destination byte slice without heap allocation.
pub fn untranspose_f32_into(transposed: &[u8], out: &mut [u8]) -> Result<(), &'static str> {
    let len = transposed.len();
    if len == 0 {
        return Ok(());
    }
    if !len.is_multiple_of(4) {
        return Err("Transposed buffer size must be a multiple of 4 bytes");
    }
    if out.len() < len {
        return Err("Output buffer too small for untransposed bytes");
    }

    let n = len / 4;
    let s0 = &transposed[0..n];
    let s1 = &transposed[n..n * 2];
    let s2 = &transposed[n * 2..n * 3];
    let s3 = &transposed[n * 3..len];

    for i in 0..n {
        let base = i * 4;
        out[base] = s0[i];
        out[base + 1] = s1[i];
        out[base + 2] = s2[i];
        out[base + 3] = s3[i];
    }

    Ok(())
}

/// Расширения float-embedding-файлов: writer хэширует/чанкует их транспонированное
/// представление, reader возвращает сырые f32-байты.
pub fn is_embedding_id(id: &str) -> bool {
    id.ends_with(".f32") || id.ends_with(".emb") || id.ends_with(".embeddings")
}

/// Transposes raw bytes representing f32 embeddings if the ID ends with float embedding extensions.
pub fn transpose_bytes_if_embedding(id: &str, data: &[u8]) -> Option<Vec<u8>> {
    if is_embedding_id(id) && data.len().is_multiple_of(4) && !data.is_empty() {
        let alignment = (data.as_ptr() as usize) % std::mem::align_of::<f32>();
        let floats = if alignment == 0 {
            unsafe { slice::from_raw_parts(data.as_ptr() as *const f32, data.len() / 4) }
        } else {
            let mut aligned = vec![0.0f32; data.len() / 4];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    aligned.as_mut_ptr() as *mut u8,
                    data.len(),
                );
            }
            return Some(transpose_f32(&aligned));
        };
        Some(transpose_f32(floats))
    } else {
        None
    }
}

/// Untransposes raw bytes representing f32 embeddings if the ID ends with float embedding extensions.
pub fn untranspose_bytes_if_embedding(id: &str, data: &[u8]) -> Option<Vec<u8>> {
    if is_embedding_id(id)
        && data.len().is_multiple_of(4)
        && !data.is_empty()
        && let Ok(floats) = untranspose_f32(data)
    {
        let raw_bytes =
            unsafe { slice::from_raw_parts(floats.as_ptr() as *const u8, floats.len() * 4) };
        return Some(raw_bytes.to_vec());
    }
    None
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop)]
    use super::*;

    #[test]
    fn test_float_transposition_lossless_roundtrip() {
        // Generate a synthetic dense float embedding vector (dimension 512)
        // Magnitudes are similar, which is typical for normalized embeddings
        let mut original_floats = vec![0.0f32; 1024];
        for i in 0..original_floats.len() {
            // Normalized values around 0.1 to 0.9
            original_floats[i] = ((i % 17) as f32 / 17.0) * 0.8 + 0.1;
        }

        // 1. Transpose
        let transposed_bytes = transpose_f32(&original_floats);
        assert_eq!(transposed_bytes.len(), original_floats.len() * 4);

        // 2. Untranspose
        let recovered_floats = untranspose_f32(&transposed_bytes).unwrap();
        assert_eq!(recovered_floats.len(), original_floats.len());

        // 3. Lossless check: verify float values are identical down to the last bit
        for i in 0..original_floats.len() {
            assert_eq!(original_floats[i].to_bits(), recovered_floats[i].to_bits());
        }
    }

    #[test]
    fn test_float_transposition_compression_gain() {
        // Generate f32 values with high exponent redundancy (similar magnitudes)
        let mut floats = vec![0.0f32; 8192];
        for i in 0..floats.len() {
            floats[i] = 0.12345f32 + (i as f32 * 0.00001f32);
        }

        // Raw bytes
        let raw_bytes =
            unsafe { slice::from_raw_parts(floats.as_ptr() as *const u8, floats.len() * 4) };

        // Transposed bytes
        let transposed = transpose_f32(&floats);

        // Compress both with Zstd level 3
        let compressed_raw = zstd::encode_all(raw_bytes, 3).unwrap();
        let compressed_transposed = zstd::encode_all(transposed.as_slice(), 3).unwrap();

        let raw_size = compressed_raw.len();
        let transposed_size = compressed_transposed.len();

        println!("📊 Float Embedding Compression Benchmark:");
        println!("   Original size:    {} bytes", floats.len() * 4);
        println!("   Zstd Raw size:    {} bytes", raw_size);
        println!("   Zstd Transposed:  {} bytes", transposed_size);

        let savings = (1.0 - transposed_size as f64 / raw_size as f64) * 100.0;
        println!("   Storage savings:  {:.2}%", savings);

        // Verify that transposed compression is significantly smaller
        assert!(
            transposed_size < raw_size,
            "Transposed block should be smaller than raw block"
        );
    }

    #[test]
    fn test_float_transposition_writer_reader_integration() -> Result<(), Box<dyn std::error::Error>>
    {
        use crate::beta_reader::BetaReader;
        use crate::beta_writer::BetaWriter;

        let rand_val: u32 = rand::random();
        let archive_path =
            std::env::temp_dir().join(format!("nra_transposition_integration_{}.nra", rand_val));

        // Generate synthetic float embeddings (dimension 512, highly redundant like normalized embeddings)
        let mut original_floats = vec![0.0f32; 1024];
        for i in 0..original_floats.len() {
            original_floats[i] = 0.5f32 + ((i % 31) as f32 / 31.0f32) * 0.1f32;
        }

        let raw_bytes = unsafe {
            std::slice::from_raw_parts(
                original_floats.as_ptr() as *const u8,
                original_floats.len() * 4,
            )
        };

        // Write
        let mut writer = BetaWriter::new();
        writer.set_name("Transposed Embeddings Archive");
        writer.add_file("embeddings_1.emb", raw_bytes)?;
        writer.save(&archive_path).unwrap();

        // Read
        let reader = BetaReader::open(&archive_path).unwrap();
        let recovered_bytes = reader.read_file("embeddings_1.emb").unwrap();

        // Verify lossless roundtrip
        assert_eq!(recovered_bytes.len(), raw_bytes.len());
        let recovered_floats = unsafe {
            std::slice::from_raw_parts(
                recovered_bytes.as_ptr() as *const f32,
                recovered_bytes.len() / 4,
            )
        };
        for i in 0..original_floats.len() {
            assert_eq!(original_floats[i].to_bits(), recovered_floats[i].to_bits());
        }

        // Test read_file_into
        let mut out_buffer = vec![0u8; raw_bytes.len()];
        let bytes_copied = reader
            .read_file_into("embeddings_1.emb", &mut out_buffer)
            .unwrap();
        assert_eq!(bytes_copied, raw_bytes.len());
        assert_eq!(out_buffer, raw_bytes);

        std::fs::remove_file(&archive_path).ok();
        Ok(())
    }
}
