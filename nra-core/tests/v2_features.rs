use nra_core::{EbpfPrefetcher, decompress_batch_gpu, NraUrl, BloomManifest, Landmark};
use ed25519_dalek::{SigningKey, Signer};

#[test]
fn test_ebpf_prefetcher_fallback() {
    let prefetcher = EbpfPrefetcher::new();
    let res = prefetcher.register_archive(999, 1024 * 1024);
    assert!(res.is_ok());

    let poll_res = prefetcher.start_polling(|fd, offset, len| {
        println!("Received event: fd={}, offset={}, len={}", fd, offset, len);
    });
    assert!(poll_res.is_ok());
}

#[test]
fn test_gpu_decompression_fallback() {
    let key = [0x55u8; 32];
    let data = b"This is a block of data that will be compressed and encrypted and then decompressed on GPU/CPU.";
    
    // Compress the block
    let compressed = nra_core::codec::compress(data, nra_core::Codec::Zstd, 3, None).unwrap();
    
    // Encrypt the compressed block
    let encrypted = nra_core::encrypt_block(&compressed, &key).unwrap();
    let compressed_sizes = vec![encrypted.len()];
    let compressed_ptrs = vec![encrypted.as_ptr()];

    let mut out_buffer = vec![0u8; data.len() * 2];
    let decompressed_ptrs = vec![out_buffer.as_mut_ptr()];
    let max_decompressed_sizes = vec![out_buffer.len()];

    let res = decompress_batch_gpu(
        0,
        &compressed_ptrs,
        &compressed_sizes,
        &decompressed_ptrs,
        &max_decompressed_sizes,
        Some(&key),
    );

    assert!(res.is_ok());
    let actual_sizes = res.unwrap();
    assert_eq!(actual_sizes.len(), 1);
    assert_eq!(actual_sizes[0], data.len());

    let decompressed_slice = &out_buffer[..actual_sizes[0]];
    assert_eq!(decompressed_slice, data);
}

#[test]
fn test_nra_url_parsing() {
    let url_str = "nra://registry.nra.io/my-dataset-hash-1234/images/cat.png";
    let url = NraUrl::parse(url_str).unwrap();
    assert_eq!(url.host, "registry.nra.io");
    assert_eq!(url.dataset_hash, "my-dataset-hash-1234");
    assert_eq!(url.file_path, "images/cat.png");

    let invalid = NraUrl::parse("http://google.com");
    assert!(invalid.is_err());
}

#[test]
fn test_bloom_manifest_and_signatures() {
    use rand::RngCore;
    let mut csprng = rand::rngs::OsRng;
    let mut secret = [0u8; 32];
    csprng.fill_bytes(&mut secret);
    let signing_key = SigningKey::from_bytes(&secret);
    let verifying_key = signing_key.verifying_key();
    let pub_key_bytes: [u8; 32] = verifying_key.to_bytes();

    let dataset_hash = "test-dataset-123456";
    let bloom_bits = vec![0xFFu8; 32]; // all bits set
    let num_hashes: usize = 3;
    
    let landmarks = vec![
        Landmark {
            offset: 100,
            compressed_size: 200,
            uncompressed_size: 400,
            crc32: 0x12345678,
        }
    ];

    let mut hasher = blake3::Hasher::new();
    hasher.update(dataset_hash.as_bytes());
    hasher.update(&bloom_bits);
    hasher.update(&num_hashes.to_le_bytes());
    for l in &landmarks {
        hasher.update(&l.offset.to_le_bytes());
        hasher.update(&l.compressed_size.to_le_bytes());
        hasher.update(&l.uncompressed_size.to_le_bytes());
        hasher.update(&l.crc32.to_le_bytes());
    }
    let msg = hasher.finalize();
    
    let sig = signing_key.sign(msg.as_bytes());
    let sig_bytes = sig.to_vec();

    let manifest = BloomManifest {
        dataset_hash: dataset_hash.to_string(),
        signature: sig_bytes,
        bloom_bits,
        num_hashes,
        landmarks,
    };

    assert!(manifest.verify_signature(&pub_key_bytes));
    assert!(manifest.contains("any-file-path"));
}
