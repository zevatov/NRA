//! NRA GPU-Side Decompression & Decryption Engine (Zero-Allocation VRAM).
//!
//! When compiling with `cuda` feature on Linux, this interacts directly with NVIDIA nvcomp
//! and custom decryption kernels in VRAM. On macOS/Apple Silicon, it falls back to a highly-parallel
//! CPU implementation utilizing the Rayon thread pool.

use std::io;

#[cfg(all(target_os = "linux", feature = "cuda"))]
extern "C" {
    fn nvcompBatchedZstdDecompressGetTempSize(
        batch_size: usize,
        max_decompressed_size: usize,
        temp_size: *mut usize,
    ) -> i32;

    fn nvcompBatchedZstdDecompressAsync(
        dev_compressed_ptrs: *const *const u8,
        dev_compressed_sizes: *const usize,
        dev_decompressed_sizes: *const usize,
        dev_actual_decompressed_sizes: *mut usize,
        batch_size: usize,
        temp_ptr: *mut u8,
        temp_size: usize,
        dev_decompressed_ptrs: *const *mut u8,
        statuses: *mut i32,
        stream: *mut libc::c_void,
    ) -> i32;

    fn run_aes_256_gcm_decrypt_kernel(
        dev_ptrs: *const *mut u8,
        sizes: *const usize,
        batch_size: usize,
        key: *const u8,
        nonces: *const u8,
        tags: *const u8,
    ) -> i32;
}

/// Perform batch decompression and decryption on GPU VRAM, falling back to parallel CPU implementation on other targets/configurations.
pub fn decompress_batch_gpu(
    _device_id: i32,
    compressed_ptrs: &[*const u8],
    compressed_sizes: &[usize],
    decompressed_ptrs: &[*mut u8],
    max_decompressed_sizes: &[usize],
    decryption_key: Option<&[u8; 32]>,
) -> io::Result<Vec<usize>> {
    let batch_size = compressed_ptrs.len();
    if batch_size == 0 {
        return Ok(Vec::new());
    }

    #[cfg(all(target_os = "linux", feature = "cuda"))]
    {
        println!("🚀 [GPU Decompress] Processing batch of {} blocks in GPU VRAM (device {})", batch_size, _device_id);
        
        // 1. If decryption is needed, run the custom CUDA decrypt kernel in-place on the compressed data in VRAM
        if let Some(key) = decryption_key {
            let mut nonces = Vec::with_capacity(batch_size * 12);
            let mut tags = Vec::with_capacity(batch_size * 16);
            for i in 0..batch_size {
                let block_ptr = compressed_ptrs[i];
                let block_size = compressed_sizes[i];
                if block_size < 28 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "Encrypted block size is too small"));
                }
                
                unsafe {
                    let mut nonce = [0u8; 12];
                    std::ptr::copy_nonoverlapping(block_ptr, nonce.as_mut_ptr(), 12);
                    nonces.extend_from_slice(&nonce);
                    
                    let mut tag = [0u8; 16];
                    std::ptr::copy_nonoverlapping(block_ptr.add(block_size - 16), tag.as_mut_ptr(), 16);
                    tags.extend_from_slice(&tag);
                }
            }

            unsafe {
                let res = run_aes_256_gcm_decrypt_kernel(
                    compressed_ptrs.as_ptr() as *const *mut u8,
                    compressed_sizes.as_ptr(),
                    batch_size,
                    key.as_ptr(),
                    nonces.as_ptr(),
                    tags.as_ptr(),
                );
                if res != 0 {
                    return Err(io::Error::new(io::ErrorKind::Other, "GPU AES decryption kernel failed"));
                }
            }
        }

        // 2. Perform nvcomp batch decompression
        let max_decomp_size = max_decompressed_sizes.iter().copied().max().unwrap_or(0);
        let mut temp_size: usize = 0;
        unsafe {
            let res = nvcompBatchedZstdDecompressGetTempSize(batch_size, max_decomp_size, &mut temp_size);
            if res != 0 {
                return Err(io::Error::new(io::ErrorKind::Other, "nvcompGetTempSize failed"));
            }
        }

        extern "C" {
            fn cudaMalloc(ptr: *mut *mut libc::c_void, size: usize) -> i32;
            fn cudaFree(ptr: *mut libc::c_void) -> i32;
        }

        let mut temp_gpu_ptr: *mut libc::c_void = std::ptr::null_mut();
        unsafe {
            let res = cudaMalloc(&mut temp_gpu_ptr, temp_size);
            if res != 0 {
                return Err(io::Error::new(io::ErrorKind::OutOfMemory, "Failed to allocate temporary GPU memory for nvcomp"));
            }
        }

        let mut actual_decompressed_sizes = vec![0usize; batch_size];
        let mut statuses = vec![0i32; batch_size];

        unsafe {
            let res = nvcompBatchedZstdDecompressAsync(
                compressed_ptrs.as_ptr(),
                compressed_sizes.as_ptr(),
                max_decompressed_sizes.as_ptr(),
                actual_decompressed_sizes.as_mut_ptr(),
                batch_size,
                temp_gpu_ptr as *mut u8,
                temp_size,
                decompressed_ptrs.as_ptr(),
                statuses.as_mut_ptr(),
                std::ptr::null_mut(),
            );

            cudaFree(temp_gpu_ptr);

            if res != 0 {
                return Err(io::Error::new(io::ErrorKind::Other, "nvcompBatchedZstdDecompressAsync failed"));
            }
        }

        Ok(actual_decompressed_sizes)
    }

    #[cfg(not(all(target_os = "linux", feature = "cuda")))]
    {
        // Thread-safe raw pointer wrappers for Rayon parallel iterator
        struct SafePtr(*const u8);
        unsafe impl Send for SafePtr {}
        unsafe impl Sync for SafePtr {}

        struct SafeMutPtr(*mut u8);
        unsafe impl Send for SafeMutPtr {}
        unsafe impl Sync for SafeMutPtr {}

        let comp_safe: Vec<SafePtr> = compressed_ptrs.iter().map(|&p| SafePtr(p)).collect();
        let decomp_safe: Vec<SafeMutPtr> = decompressed_ptrs.iter().map(|&p| SafeMutPtr(p)).collect();

        // Parallel CPU Fallback using Rayon
        use rayon::prelude::*;
        
        let actual_sizes: io::Result<Vec<usize>> = (0..batch_size)
            .into_par_iter()
            .map(|i| {
                let compressed_slice = unsafe {
                    std::slice::from_raw_parts(comp_safe[i].0, compressed_sizes[i])
                };
                
                let decompressed_data = if let Some(key) = decryption_key {
                    let mut decrypt_buf = Vec::new();
                    crate::crypto::decrypt_block_inplace(compressed_slice, key, &mut decrypt_buf)?;
                    crate::codec::decompress(&decrypt_buf, None)?
                } else {
                    crate::codec::decompress(compressed_slice, None)?
                };

                let actual_len = decompressed_data.len();
                if actual_len > max_decompressed_sizes[i] {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        format!("Decompressed block {} size {} exceeds maximum buffer limit {}", i, actual_len, max_decompressed_sizes[i])
                    ));
                }

                unsafe {
                    std::ptr::copy_nonoverlapping(decompressed_data.as_ptr(), decomp_safe[i].0, actual_len);
                }

                Ok(actual_len)
            })
            .collect();

        actual_sizes
    }
}
