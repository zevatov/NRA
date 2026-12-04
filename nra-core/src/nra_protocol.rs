//! NRA Decentralized Protocol (`nra://`) Client Implementation.
//!
//! Provides schema parsing, remote Bloom-manifest download & signature verification,
//! and solid block streaming via HTTP Range Requests.

use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use std::io;

/// Represents a parsed nra:// URL.
/// Schema format: nra://<host>/<dataset_hash>/<file_path>
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NraUrl {
    pub host: String,
    pub dataset_hash: String,
    pub file_path: String,
}

impl NraUrl {
    /// Parse an `nra://` string URL.
    pub fn parse(url: &str) -> Result<Self, String> {
        if !url.starts_with("nra://") {
            return Err("Invalid protocol scheme, must start with nra://".to_string());
        }
        let rest = &url["nra://".len()..];
        let parts: Vec<&str> = rest.splitn(3, '/').collect();
        if parts.len() < 3 {
            return Err(
                "Invalid URL format, expected nra://<host>/<dataset_hash>/<file_path>".to_string(),
            );
        }
        Ok(Self {
            host: parts[0].to_string(),
            dataset_hash: parts[1].to_string(),
            file_path: parts[2].to_string(),
        })
    }
}

/// A compact representation of a solid block landmark.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Landmark {
    pub offset: u64,
    pub compressed_size: usize,
    pub uncompressed_size: usize,
    pub crc32: u32,
}

/// Remote Bloom manifest containing Bloom filter filter, public key signature, and landmarks.
#[derive(Debug, Clone)]
pub struct BloomManifest {
    pub dataset_hash: String,
    pub signature: Vec<u8>,
    pub bloom_bits: Vec<u8>,
    pub num_hashes: usize,
    pub landmarks: Vec<Landmark>,
}

impl BloomManifest {
    /// Check if the manifest might contain the given file path using the Bloom filter.
    pub fn contains(&self, key: &str) -> bool {
        if self.bloom_bits.is_empty() {
            return true; // No filter data available, fallback to search landmarks
        }
        let bit_len = self.bloom_bits.len() * 8;
        for i in 0..self.num_hashes {
            let mut hasher = blake3::Hasher::new();
            hasher.update(key.as_bytes());
            hasher.update(&i.to_le_bytes());
            let hash_val = hasher.finalize();
            let hash_u64 = u64::from_le_bytes(hash_val.as_bytes()[..8].try_into().unwrap());
            let bit_idx = (hash_u64 % bit_len as u64) as usize;
            let byte_idx = bit_idx / 8;
            let bit_offset = bit_idx % 8;
            if (self.bloom_bits[byte_idx] & (1 << bit_offset)) == 0 {
                return false;
            }
        }
        true
    }

    /// Verifies the authenticity of the Bloom manifest using Ed25519 signature validation.
    pub fn verify_signature(&self, public_key_bytes: &[u8; 32]) -> bool {
        if let Ok(public_key) = VerifyingKey::from_bytes(public_key_bytes)
            && let Ok(sig) = Signature::from_slice(&self.signature)
        {
            let mut hasher = blake3::Hasher::new();
            hasher.update(self.dataset_hash.as_bytes());
            hasher.update(&self.bloom_bits);
            hasher.update(&self.num_hashes.to_le_bytes());
            for l in &self.landmarks {
                hasher.update(&l.offset.to_le_bytes());
                hasher.update(&l.compressed_size.to_le_bytes());
                hasher.update(&l.uncompressed_size.to_le_bytes());
                hasher.update(&l.crc32.to_le_bytes());
            }
            let msg = hasher.finalize();
            return public_key.verify(msg.as_bytes(), &sig).is_ok();
        }
        false
    }

    /// Parse the raw text manifest representation (.nra.txt).
    pub fn parse_text(text: &str) -> Result<Self, String> {
        let mut dataset_hash = String::new();
        let mut signature = Vec::new();
        let mut bloom_bits = Vec::new();
        let mut num_hashes = 3;
        let mut landmarks = Vec::new();

        let mut in_landmarks = false;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line == "LANDMARKS:" {
                in_landmarks = true;
                continue;
            }
            if in_landmarks {
                let parts: Vec<&str> = line.split(',').collect();
                if parts.len() == 4 {
                    let offset = parts[0].parse::<u64>().map_err(|e| e.to_string())?;
                    let comp_size = parts[1].parse::<usize>().map_err(|e| e.to_string())?;
                    let decomp_size = parts[2].parse::<usize>().map_err(|e| e.to_string())?;
                    let crc32 = parts[3].parse::<u32>().map_err(|e| e.to_string())?;
                    landmarks.push(Landmark {
                        offset,
                        compressed_size: comp_size,
                        uncompressed_size: decomp_size,
                        crc32,
                    });
                }
            } else {
                if let Some(pos) = line.find(':') {
                    let key = line[..pos].trim();
                    let val = line[pos + 1..].trim();
                    match key {
                        "HASH" => dataset_hash = val.to_string(),
                        "SIGNATURE" => {
                            signature = decode_hex(val)?;
                        }
                        "BLOOM_DATA" => {
                            use base64::{Engine as _, engine::general_purpose::STANDARD};
                            bloom_bits = STANDARD.decode(val).map_err(|e| e.to_string())?;
                        }
                        "BLOOM_HASHES" => {
                            num_hashes = val.parse::<usize>().unwrap_or(3);
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(Self {
            dataset_hash,
            signature,
            bloom_bits,
            num_hashes,
            landmarks,
        })
    }
}

fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let mut res = Vec::with_capacity(s.len() / 2);
    for i in (0..s.len()).step_by(2) {
        if i + 2 <= s.len() {
            let b = u8::from_str_radix(&s[i..i + 2], 16).map_err(|e| e.to_string())?;
            res.push(b);
        }
    }
    Ok(res)
}

/// HTTP network client for downloading Bloom-manifests and streaming blocks.
pub struct NraProtocolClient {
    client: reqwest::blocking::Client,
    pub_key: Option<[u8; 32]>,
}

impl NraProtocolClient {
    /// Create a new NraProtocolClient.
    pub fn new(pub_key: Option<[u8; 32]>) -> Self {
        Self {
            client: reqwest::blocking::Client::new(),
            pub_key,
        }
    }

    /// Fetch a signed remote Bloom-manifest.
    pub fn fetch_manifest(&self, host: &str, dataset_hash: &str) -> io::Result<BloomManifest> {
        let url = format!("http://{}/manifest/{}.nra.txt", host, dataset_hash);
        let resp = self
            .client
            .get(&url)
            .send()
            .map_err(|e| io::Error::new(io::ErrorKind::ConnectionAborted, e))?;

        if !resp.status().is_success() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Manifest not found at url: {}", url),
            ));
        }

        let text = resp
            .text()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let manifest = BloomManifest::parse_text(&text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        if let Some(key) = self.pub_key
            && !manifest.verify_signature(&key)
        {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "Signature verification failed for remote manifest",
            ));
        }

        Ok(manifest)
    }

    /// Fetch a specific block region from the remote registry using a HTTP Range Request.
    pub fn fetch_block(
        &self,
        host: &str,
        dataset_hash: &str,
        landmark: &Landmark,
    ) -> io::Result<Vec<u8>> {
        let url = format!("http://{}/data/{}.nra", host, dataset_hash);
        let range_header = format!(
            "bytes={}-{}",
            landmark.offset,
            landmark.offset + landmark.compressed_size as u64 - 1
        );

        let resp = self
            .client
            .get(&url)
            .header("Range", range_header)
            .send()
            .map_err(|e| io::Error::new(io::ErrorKind::ConnectionAborted, e))?;

        if !resp.status().is_success() && resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Failed to fetch block range for url: {}", url),
            ));
        }

        let bytes = resp
            .bytes()
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            .to_vec();

        if bytes.len() != landmark.compressed_size {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "Range request returned {} bytes instead of expected {}",
                    bytes.len(),
                    landmark.compressed_size
                ),
            ));
        }

        // Verify CRC32 checksum
        let computed_crc = crate::checksum::calc_crc32(&bytes);
        if computed_crc != landmark.crc32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "CRC32 mismatch: expected 0x{:08X}, got 0x{:08X}",
                    landmark.crc32, computed_crc
                ),
            ));
        }

        Ok(bytes)
    }
}
