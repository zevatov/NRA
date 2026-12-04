//! Block-level encryption using AES-256-GCM.
//!
//! Each block is encrypted with a unique 96-bit CSPRNG nonce.
//! On-disk framing (unchanged): `[nonce 12][ciphertext || tag 16]`.
//!
//! New writes (`crypto_version = 1`, flag `0x200`) authenticate
//! `AAD = b"NRA1" || uuid[16] || block_offset_le_u64`.
//! Legacy archives (`crypto_version = 0` and no `0x200`) decrypt with empty AAD.
//! Readers never dual-try AAD vs empty on the same block.
//!
//! Key derivation: the caller provides a 32-byte key via `NRA_ENCRYPTION_KEY`
//! or programmatically. The key is never stored inside the archive.

use aes_gcm::{
    Aes256Gcm, KeyInit, Nonce,
    aead::{Aead, AeadInPlace, Payload},
};
use rand::RngCore;
use rand::rngs::OsRng;
use std::io;

use crate::limits::ENCRYPTED_BLOCK_OVERHEAD;

/// Nonce size for AES-256-GCM (96 bits = 12 bytes).
pub const NONCE_SIZE: usize = 12;

/// Domain-separation prefix for AAD v1.
pub const AAD_DOMAIN: &[u8; 4] = b"NRA1";

/// Per-file / per-chunk flag: block is AES-GCM encrypted.
pub const FLAG_ENCRYPTED: u32 = 0x100;
/// Per-file / per-chunk flag: ciphertext was sealed with AAD v1.
pub const FLAG_AAD_V1: u32 = 0x200;

/// `BetaSummary.crypto_version` for AAD v1 writes.
pub const CRYPTO_VERSION_AAD_V1: u8 = 1;

/// AAD length: 4-byte domain + 16-byte UUID + 8-byte little-endian offset.
pub const AAD_V1_LEN: usize = 4 + 16 + 8;

/// Build AAD v1: `b"NRA1" || uuid[16] || block_offset_le_u64`.
#[must_use]
pub fn build_block_aad(uuid: &[u8; 16], block_offset: u64) -> [u8; AAD_V1_LEN] {
    let mut aad = [0u8; AAD_V1_LEN];
    aad[0..4].copy_from_slice(AAD_DOMAIN);
    aad[4..20].copy_from_slice(uuid);
    aad[20..28].copy_from_slice(&block_offset.to_le_bytes());
    aad
}

/// True when this block must be opened with AAD v1 (never dual-try empty AAD).
#[must_use]
pub fn uses_aad_v1(crypto_version: u8, flags: u32) -> bool {
    crypto_version >= CRYPTO_VERSION_AAD_V1 || (flags & FLAG_AAD_V1) != 0
}

/// On-disk size of an encrypted block given the compressed plaintext length.
#[must_use]
pub fn encrypted_stored_size(compressed_len: usize) -> usize {
    compressed_len.saturating_add(ENCRYPTED_BLOCK_OVERHEAD)
}

fn fill_csprng_nonce() -> io::Result<[u8; NONCE_SIZE]> {
    let mut nonce_bytes = [0u8; NONCE_SIZE];
    OsRng.fill_bytes(&mut nonce_bytes);
    Ok(nonce_bytes)
}

/// Encrypt a block with AES-256-GCM.
///
/// Returns: `[nonce (12 bytes)] ++ [ciphertext + auth tag (16 bytes)]`.
///
/// The 12-byte nonce is drawn from the OS CSPRNG on every call. `aad` is
/// authenticated but not encrypted; pass [`build_block_aad`] for new writes
/// or `&[]` only when producing a legacy empty-AAD fixture.
pub fn encrypt_block(data: &[u8], key: &[u8; 32], aad: &[u8]) -> io::Result<Vec<u8>> {
    let cipher = Aes256Gcm::new_from_slice(key)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("Invalid key: {e}")))?;

    let nonce_bytes = fill_csprng_nonce()?;
    let nonce = Nonce::from_slice(&nonce_bytes);

    let ciphertext = cipher
        .encrypt(nonce, Payload { msg: data, aad })
        .map_err(|e| io::Error::other(format!("Encryption failed: {e}")))?;

    let mut output = Vec::with_capacity(NONCE_SIZE + ciphertext.len());
    output.extend_from_slice(&nonce_bytes);
    output.extend_from_slice(&ciphertext);
    Ok(output)
}

/// Decrypt a block that was encrypted with [`encrypt_block`].
///
/// Expects input format: `[nonce (12 bytes)] ++ [ciphertext + auth tag]`.
/// `aad` must match the value used at encrypt time. Callers must choose
/// empty AAD vs AAD v1 from `crypto_version` / flag `0x200` — never both.
pub fn decrypt_block(data: &[u8], key: &[u8; 32], aad: &[u8]) -> io::Result<Vec<u8>> {
    if data.len() < NONCE_SIZE + 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Encrypted block too short (missing nonce or auth tag)",
        ));
    }

    let cipher = Aes256Gcm::new_from_slice(key)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("Invalid key: {e}")))?;

    let nonce = Nonce::from_slice(&data[..NONCE_SIZE]);
    let ciphertext = &data[NONCE_SIZE..];

    cipher
        .decrypt(
            nonce,
            Payload {
                msg: ciphertext,
                aad,
            },
        )
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Decryption failed: invalid key, AAD, or corrupted data (auth tag mismatch)",
            )
        })
}

/// Decrypt a block in-place using a pre-allocated vector to avoid heap churn.
pub fn decrypt_block_inplace(
    data: &[u8],
    key: &[u8; 32],
    aad: &[u8],
    buffer: &mut Vec<u8>,
) -> io::Result<()> {
    if data.len() < NONCE_SIZE + 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Encrypted block too short (missing nonce or auth tag)",
        ));
    }

    let cipher = Aes256Gcm::new_from_slice(key)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, format!("Invalid key: {e}")))?;

    let nonce = Nonce::from_slice(&data[..NONCE_SIZE]);
    let ciphertext = &data[NONCE_SIZE..];

    buffer.clear();
    buffer.extend_from_slice(ciphertext);

    cipher.decrypt_in_place(nonce, aad, buffer).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "Decryption failed: invalid key, AAD, or corrupted data (auth tag mismatch)",
        )
    })?;

    Ok(())
}

/// Load encryption key from environment variable `NRA_ENCRYPTION_KEY`.
/// Expects a 64-character hex string (32 bytes).
pub fn key_from_env() -> io::Result<Option<[u8; 32]>> {
    match std::env::var("NRA_ENCRYPTION_KEY") {
        Ok(hex_str) => {
            let hex_str = hex_str.trim();
            if hex_str.len() != 64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "NRA_ENCRYPTION_KEY must be 64 hex chars (32 bytes), got {}",
                        hex_str.len()
                    ),
                ));
            }
            let mut key = [0u8; 32];
            for i in 0..32 {
                key[i] = u8::from_str_radix(&hex_str[i * 2..i * 2 + 2], 16).map_err(|e| {
                    io::Error::new(io::ErrorKind::InvalidInput, format!("Invalid hex: {e}"))
                })?;
            }
            Ok(Some(key))
        }
        Err(_) => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypt_decrypt_roundtrip() {
        let key = [0x42u8; 32];
        let plaintext = b"Hello, encrypted NRA world! This is a secret block.";
        let uuid = [0x11u8; 16];
        let aad = build_block_aad(&uuid, 4096);

        let encrypted = encrypt_block(plaintext, &key, &aad).unwrap();
        assert_ne!(&encrypted[NONCE_SIZE..], plaintext);

        let decrypted = decrypt_block(&encrypted, &key, &aad).unwrap();
        assert_eq!(&decrypted, plaintext);

        let mut inplace = Vec::new();
        decrypt_block_inplace(&encrypted, &key, &aad, &mut inplace).unwrap();
        assert_eq!(&inplace, plaintext);
    }

    #[test]
    fn wrong_key_fails() {
        let key = [0x42u8; 32];
        let wrong_key = [0x00u8; 32];
        let plaintext = b"Secret data";
        let aad = build_block_aad(&[7u8; 16], 0);

        let encrypted = encrypt_block(plaintext, &key, &aad).unwrap();
        let result = decrypt_block(&encrypted, &wrong_key, &aad);
        assert!(result.is_err());
    }

    #[test]
    fn unique_nonces_without_shared_counter() {
        let key = [0xABu8; 32];
        let data = b"test";
        let aad = build_block_aad(&[0u8; 16], 32);
        let e1 = encrypt_block(data, &key, &aad).unwrap();
        let e2 = encrypt_block(data, &key, &aad).unwrap();
        assert_ne!(&e1[..NONCE_SIZE], &e2[..NONCE_SIZE]);
        assert_eq!(decrypt_block(&e1, &key, &aad).unwrap(), data);
        assert_eq!(decrypt_block(&e2, &key, &aad).unwrap(), data);
    }

    #[test]
    fn aad_mismatch_fails() {
        let key = [0x42u8; 32];
        let uuid = [0xAAu8; 16];
        let aad = build_block_aad(&uuid, 100);
        let other = build_block_aad(&uuid, 200);
        let encrypted = encrypt_block(b"payload", &key, &aad).unwrap();
        assert!(decrypt_block(&encrypted, &key, &other).is_err());
        assert!(decrypt_block(&encrypted, &key, &[]).is_err());
        let mut buf = Vec::new();
        assert!(decrypt_block_inplace(&encrypted, &key, &other, &mut buf).is_err());
    }

    #[test]
    fn block_offset_splice_fails() {
        let key = [0x99u8; 32];
        let uuid = [0x22u8; 16];
        let aad_src = build_block_aad(&uuid, 4096);
        let aad_dst = build_block_aad(&uuid, 8192);
        let encrypted = encrypt_block(b"solid-block", &key, &aad_src).unwrap();
        assert!(decrypt_block(&encrypted, &key, &aad_dst).is_err());
        let foreign_uuid = [0x33u8; 16];
        let aad_moved = build_block_aad(&foreign_uuid, 4096);
        assert!(decrypt_block(&encrypted, &key, &aad_moved).is_err());
    }

    #[test]
    fn legacy_empty_aad_still_decrypts() {
        let key = [0x10u8; 32];
        let plaintext = b"legacy empty AAD fixture";
        let encrypted = encrypt_block(plaintext, &key, &[]).unwrap();
        let decrypted = decrypt_block(&encrypted, &key, &[]).unwrap();
        assert_eq!(&decrypted, plaintext);
        assert!(decrypt_block(&encrypted, &key, &build_block_aad(&[0u8; 16], 0)).is_err());
        assert!(!uses_aad_v1(0, 0));
        assert!(!uses_aad_v1(0, FLAG_ENCRYPTED));
        assert!(uses_aad_v1(0, FLAG_ENCRYPTED | FLAG_AAD_V1));
        assert!(uses_aad_v1(CRYPTO_VERSION_AAD_V1, 0));
    }

    #[test]
    fn aad_layout_is_domain_uuid_offset() {
        let uuid = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let aad = build_block_aad(&uuid, 0x0102_0304_0506_0708);
        assert_eq!(&aad[0..4], b"NRA1");
        assert_eq!(&aad[4..20], &uuid);
        assert_eq!(&aad[20..28], &0x0102_0304_0506_0708u64.to_le_bytes());
    }
}
