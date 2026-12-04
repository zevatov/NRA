//! Shared allocation and parser caps for untrusted archive input.
//!
//! Every length taken from headers, manifests or tar entries must be checked
//! against these constants **before** `vec![0; n]` / `Vec::with_capacity`.

use std::io;

/// Maximum on-disk manifest size accepted by readers.
pub const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum compressed solid-block size (ciphertext included).
pub const MAX_COMPRESSED_BLOCK: u64 = 32 * 1024 * 1024;
/// Maximum decompressed solid-block size.
pub const MAX_UNCOMPRESSED_BLOCK: u64 = 64 * 1024 * 1024;
/// Maximum reconstructed file size.
pub const MAX_FILE_ORIGINAL: u64 = 4 * 1024 * 1024 * 1024;
/// Maximum decompressed manifest size (raw MsgPack after zstd).
pub const MAX_MANIFEST_DECOMPRESSED: u64 = 64 * 1024 * 1024;
/// Maximum file-id / tar entry path length in bytes.
pub const MAX_PATH: usize = 4096;
/// LEB128 byte cap already enforced by [`crate::varint_manifest::decode_varint_u64`].
pub const MAX_VARINT_BYTES: usize = 10;
/// Maximum landmark entries in a varint manifest.
pub const MAX_VARINT_LANDMARKS: usize = (MAX_MANIFEST_BYTES as usize) / 8;
/// Maximum varint payload size.
pub const MAX_VARINT_DATA: usize = MAX_MANIFEST_BYTES as usize;

/// AES-GCM on-disk overhead: 12-byte nonce + 16-byte tag.
pub const ENCRYPTED_BLOCK_OVERHEAD: usize = 12 + 16;

/// Convert an untrusted length to `usize` after applying `max`.
pub fn checked_len(n: u64, max: u64, what: &str) -> io::Result<usize> {
    if n > max {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{what} {n} exceeds safety limit {max}"),
        ));
    }
    usize::try_from(n).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{what} {n} does not fit usize"),
        )
    })
}

/// Read a little-endian `u16` from `buf[off..off+2]`.
pub fn read_u16_le(buf: &[u8], off: usize) -> io::Result<u16> {
    let slice = buf
        .get(off..off + 2)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated u16 field"))?;
    let arr: [u8; 2] = slice
        .try_into()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "truncated u16 field"))?;
    Ok(u16::from_le_bytes(arr))
}

/// Read a little-endian `u32` from `buf[off..off+4]`.
pub fn read_u32_le(buf: &[u8], off: usize) -> io::Result<u32> {
    let slice = buf
        .get(off..off + 4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated u32 field"))?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "truncated u32 field"))?;
    Ok(u32::from_le_bytes(arr))
}

/// Read a little-endian `u64` from `buf[off..off+8]`.
pub fn read_u64_le(buf: &[u8], off: usize) -> io::Result<u64> {
    let slice = buf
        .get(off..off + 8)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "truncated u64 field"))?;
    let arr: [u8; 8] = slice
        .try_into()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "truncated u64 field"))?;
    Ok(u64::from_le_bytes(arr))
}

/// Copy `N` bytes at `off` into an array, returning `InvalidData` on short input.
pub fn read_array<const N: usize>(buf: &[u8], off: usize) -> io::Result<[u8; N]> {
    let slice = buf.get(off..off + N).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("truncated {N}-byte field"),
        )
    })?;
    let mut out = [0u8; N];
    out.copy_from_slice(slice);
    Ok(out)
}

/// Validate an untrusted archive file-id and map it to a safe relative path.
///
/// Only `Component::Normal` segments are allowed: absolute paths, Windows
/// drive/UNC prefixes, `..`, `.`, NUL and path separators inside segments
/// (`\` is a separator on Windows, so we reject it unconditionally)
/// are all rejected, as well as ids that exceed [`MAX_PATH`].
pub fn safe_relative_path(id: &str) -> io::Result<std::path::PathBuf> {
    use std::path::{Component, Path};

    if id.len() > MAX_PATH {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("path exceeds MAX_PATH ({MAX_PATH} bytes)"),
        ));
    }
    if id.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "path is empty"));
    }
    if id.bytes().any(|b| b == 0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "path contains NUL",
        ));
    }
    if id.contains('\\') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "path contains backslash separator",
        ));
    }

    // Windows drive-эмуляция на unix: `C:/...` разбирается как Normal("C:"),
    // поэтому отсекаем первый сегмент вида `X:` явно (F061-класс)
    if let Some(first) = id.split('/').next() {
        let bytes = first.as_bytes();
        if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "windows drive prefix in path",
            ));
        }
    }

    let path = Path::new(id);
    for comp in path.components() {
        match comp {
            Component::Normal(_) => {}
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unsafe path component in {id:?}: {other:?}"),
                ));
            }
        }
    }
    // `a//b` и `a/./b` нормализуются рust-парсером в Normal, но id, заканчивающийся
    // на разделитель (`dir/`), даёт пустой финальный сегмент — Path его теряет,
    // поэтому дополнительно запрещаем пустые сегменты в исходной строке.
    if id.split('/').any(|seg| seg.is_empty()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "path contains empty segment",
        ));
    }
    Ok(path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_len_rejects_oversize() {
        let err = checked_len(MAX_MANIFEST_BYTES + 1, MAX_MANIFEST_BYTES, "manifest").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn safe_relative_path_accepts_normal_ids() {
        for id in [
            "a.txt",
            "sub/b.txt",
            "deep/nested/dir/file.bin",
            "ñ-файл.dat",
        ] {
            assert!(safe_relative_path(id).is_ok(), "must accept {id:?}");
        }
    }

    #[test]
    fn safe_relative_path_rejects_traversal() {
        for id in [
            "../escape",
            "a/../../escape",
            "/abs/path",
            "C:\\win\\path",
            "C:/win/path",
            "\\\\?\\UNC\\share",
            "back\\slash.txt",
            "with\0nul",
            "dir/",
            "",
            "a//b",
            "./here",
            ".",
            "..",
        ] {
            let err = safe_relative_path(id).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "id={id:?}");
        }
    }

    #[test]
    fn safe_relative_path_rejects_oversize() {
        let long = "a".repeat(MAX_PATH + 1);
        assert_eq!(
            safe_relative_path(&long).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}

#[cfg(test)]
mod read_tests {
    use super::*;

    #[test]
    fn checked_len_accepts_limit() {
        assert_eq!(
            checked_len(MAX_MANIFEST_BYTES, MAX_MANIFEST_BYTES, "manifest").unwrap(),
            MAX_MANIFEST_BYTES as usize
        );
    }

    #[test]
    fn read_helpers_reject_truncated() {
        assert!(read_u16_le(&[0], 0).is_err());
        assert!(read_u32_le(&[0, 1, 2], 0).is_err());
        assert!(read_u64_le(&[0; 7], 0).is_err());
        assert!(read_array::<4>(&[1, 2, 3], 0).is_err());
    }
}
