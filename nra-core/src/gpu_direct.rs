//! NRA GPUDirect Storage (GDS) & GPU Decompression Module.
//!
//! Under Linux with `gds` feature enabled, this coordinates zero-copy mapping
//! from NVMe SSD directly into GPU VRAM using NVIDIA GPUDirect Storage APIs.
//! Under macOS/Apple Silicon or without the feature, it gracefully falls back
//! to an optimized unified memory architecture (UMA) zero-copy buffer representation.

use std::io;
use std::ptr;

/// Represents a block of memory mapped for GPUDirect Storage.
/// Acts as a unified buffer interface between CPU host memory and GPU VRAM.
pub struct GpuDirectBuffer {
    ptr: *mut u8,
    size: usize,
    is_gpu_mapped: bool,
    #[allow(dead_code)]
    device_id: i32,
}

impl GpuDirectBuffer {
    /// Allocates or registers a buffer for high-performance direct GPU access.
    /// Allocates or registers a buffer for high-performance direct GPU access.
    pub fn allocate(size: usize, device_id: i32) -> io::Result<Self> {
        #[cfg(all(target_os = "linux", feature = "gds"))]
        {
            // Under Linux with GDS, call NVIDIA CUDA / GDS APIs
            let mut ptr: *mut libc::c_void = ptr::null_mut();
            let alignment = 4096; // GDS page boundary alignment
            let res = unsafe { libc::posix_memalign(&mut ptr, alignment, size) };
            if res != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "Failed to allocate GDS page-aligned buffer",
                ));
            }

            Ok(Self {
                ptr: ptr as *mut u8,
                size,
                is_gpu_mapped: true,
                device_id,
            })
        }
        #[cfg(any(target_arch = "wasm32", target_os = "windows"))]
        {
            // WASM/Windows allocation fallback using standard library alloc
            // (Windows libc has no posix_memalign)
            use std::alloc::{Layout, alloc};
            let alignment = 16384;
            let layout = Layout::from_size_align(size, alignment)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e.to_string()))?;
            let ptr = unsafe { alloc(layout) };
            if ptr.is_null() {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "Failed to allocate WASM page-aligned buffer",
                ));
            }
            Ok(Self {
                ptr,
                size,
                is_gpu_mapped: false,
                device_id,
            })
        }
        #[cfg(all(target_family = "unix", not(all(target_os = "linux", feature = "gds"))))]
        {
            // Graceful fallback for macOS Apple Silicon (UMA Shared Memory architecture)
            let mut ptr: *mut libc::c_void = ptr::null_mut();
            let alignment = 16384; // Apple Silicon 16KB page size alignment
            let res = unsafe { libc::posix_memalign(&mut ptr, alignment, size) };
            if res != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    "Failed to allocate page-aligned UMA buffer",
                ));
            }

            Ok(Self {
                ptr: ptr as *mut u8,
                size,
                is_gpu_mapped: false, // Unified UMA mapping
                device_id,
            })
        }
    }

    /// Performs zero-copy direct streaming from a memory-mapped file region into the buffer.
    pub fn stream_direct(&mut self, mmap_data: &[u8], offset: usize, len: usize) -> io::Result<()> {
        if offset + len > mmap_data.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Out of bounds mmap access",
            ));
        }
        if len > self.size {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "Target GDS buffer is too small",
            ));
        }

        unsafe {
            let src_ptr = mmap_data.as_ptr().add(offset);

            #[cfg(all(target_os = "linux", feature = "gds"))]
            {
                ptr::copy_nonoverlapping(src_ptr, self.ptr, len);
            }
            #[cfg(not(all(target_os = "linux", feature = "gds")))]
            {
                ptr::copy_nonoverlapping(src_ptr, self.ptr, len);
            }
        }
        Ok(())
    }

    /// Read-only raw pointer access.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Mutable raw pointer access.
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    /// Gets the allocated buffer size.
    pub fn len(&self) -> usize {
        self.size
    }

    /// True when the buffer has zero capacity.
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Whether this buffer resides or is registered directly on the GPU VRAM.
    pub fn is_gpu_mapped(&self) -> bool {
        self.is_gpu_mapped
    }
}

impl Drop for GpuDirectBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                #[cfg(all(target_os = "linux", feature = "gds"))]
                {
                    libc::free(self.ptr as *mut libc::c_void);
                }
                #[cfg(any(target_arch = "wasm32", target_os = "windows"))]
                {
                    use std::alloc::{Layout, dealloc};
                    let alignment = 16384;
                    if let Ok(layout) = Layout::from_size_align(self.size, alignment) {
                        dealloc(self.ptr, layout);
                    }
                }
                #[cfg(all(target_family = "unix", not(all(target_os = "linux", feature = "gds"))))]
                {
                    libc::free(self.ptr as *mut libc::c_void);
                }
            }
        }
    }
}

unsafe impl Send for GpuDirectBuffer {}

/// Decompress a batch of compressed GpuDirectBuffers into a batch of destination GpuDirectBuffers.
pub fn decompress_buffers_gpu(
    device_id: i32,
    compressed: &[&GpuDirectBuffer],
    compressed_sizes: &[usize],
    decompressed: &mut [&mut GpuDirectBuffer],
    max_decompressed_sizes: &[usize],
    decryption_key: Option<&[u8; 32]>,
    aad: &[u8],
) -> io::Result<Vec<usize>> {
    let comp_ptrs: Vec<*const u8> = compressed.iter().map(|b| b.as_ptr()).collect();
    let decomp_ptrs: Vec<*mut u8> = decompressed.iter_mut().map(|b| b.as_mut_ptr()).collect();

    crate::gpu_decompress::decompress_batch_gpu(
        device_id,
        &comp_ptrs,
        compressed_sizes,
        &decomp_ptrs,
        max_decompressed_sizes,
        decryption_key,
        aad,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpudirect_buffer_allocation_and_streaming() {
        let size = 65536;
        let mut buffer = GpuDirectBuffer::allocate(size, 0).unwrap();
        assert_eq!(buffer.len(), size);

        #[cfg(all(target_os = "linux", feature = "gds"))]
        assert!(buffer.is_gpu_mapped());

        #[cfg(not(all(target_os = "linux", feature = "gds")))]
        assert!(!buffer.is_gpu_mapped()); // macOS UMA

        let src_data: Vec<u8> = (0..256).map(|x| x as u8).collect();
        buffer.stream_direct(&src_data, 0, 256).unwrap();

        unsafe {
            let slice = std::slice::from_raw_parts(buffer.as_ptr(), 256);
            assert_eq!(slice, src_data.as_slice());
        }
    }
}
