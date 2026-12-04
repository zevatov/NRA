//! NRA Tensor: Zero-Copy Loading and GPUDirect Storage Placeholder.
//!
//! Provides two tiers of GPU integration:
//! - **Local Maximum:** `MmapTensorReader` for zero-copy SafeTensors loading via `memmap2`.
//!   Works on all platforms (macOS, Linux, Windows).
//! - **Enterprise GPUDirect:** Placeholder for NVIDIA GDS / kvikio integration.
//!   Requires Linux + datacenter GPUs (A100/H100).

use memmap2::MmapOptions;
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

/// Information about a tensor parsed directly from the disk.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    /// (byte_offset_in_file, byte_length)
    pub data_offset: (usize, usize),
}

/// A zero-copy reader for SafeTensors that maps the file directly to memory.
/// This completely bypasses RAM allocation for the tensor data.
///
/// # Safety Contract (for callers)
///
/// - The file **MUST NOT** be truncated or deleted while this reader exists.
/// - On macOS, file deletion during active mmap causes **SIGBUS** (process abort).
///   On Linux, the data remains accessible until the last fd is closed.
/// - **Not recommended** for files on network filesystems (NFS, CIFS) due to
///   potential stale-data reads without notification.
/// - Memory alignment: SafeTensors format does not guarantee specific alignment
///   of tensor data. For GPU transfers, PyTorch handles re-alignment internally
///   when calling `.to("cuda")` or `.to("mps")`.
pub struct MmapTensorReader {
    mmap: memmap2::Mmap,
    /// Cached tensor metadata parsed once at open() time.
    /// Maps tensor name → (byte_offset_in_mmap, byte_length).
    tensor_offsets: HashMap<String, TensorInfo>,
    /// Keep file handle alive to prevent unlink-while-mapped on Linux.
    _file: File,
}

impl MmapTensorReader {
    /// Memory map a SafeTensors file from disk.
    ///
    /// # Safety
    ///
    /// Uses `unsafe` for memory mapping. The caller must ensure that:
    /// - The file is not modified, truncated, or deleted externally while
    ///   this `MmapTensorReader` is alive.
    /// - The file is on a local filesystem (not NFS/CIFS).
    pub fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        let file = File::open(path)?;
        // Safety: The file must not be modified externally while it's memory mapped.
        // We keep `_file` alive to hold the fd open, which on Linux prevents
        // actual data deletion even if the file is unlinked.
        let mmap = unsafe { MmapOptions::new().map(&file)? };

        // РЕКОМЕНДАЦИЯ-1 fix: parse header ONCE and cache all tensor metadata.
        let tensor_offsets = Self::parse_tensors(&mmap)?;

        Ok(Self {
            mmap,
            tensor_offsets,
            _file: file,
        })
    }

    /// Parse all tensor metadata from the SafeTensors header (done once).
    fn parse_tensors(mmap: &[u8]) -> std::io::Result<HashMap<String, TensorInfo>> {
        let st = SafeTensors::deserialize(mmap)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}", e)))?;

        let base_ptr = mmap.as_ptr() as usize;
        let mut map = HashMap::new();

        for name in st.names() {
            let tensor_view = st.tensor(name).map_err(|e| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}", e))
            })?;
            let offset = tensor_view.data().as_ptr() as usize - base_ptr;
            let length = tensor_view.data().len();
            map.insert(
                name.to_string(),
                TensorInfo {
                    name: name.to_string(),
                    shape: tensor_view.shape().to_vec(),
                    dtype: format!("{:?}", tensor_view.dtype()),
                    data_offset: (offset, length),
                },
            );
        }

        Ok(map)
    }

    /// Return cached metadata for all tensors. O(1) after open().
    pub fn inspect(&self) -> Vec<&TensorInfo> {
        self.tensor_offsets.values().collect()
    }

    /// Get the number of tensors in the file.
    pub fn len(&self) -> usize {
        self.tensor_offsets.len()
    }

    /// Check if the file contains no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensor_offsets.is_empty()
    }

    /// Get a raw byte slice for a specific tensor.
    /// This is an O(1) operation because offsets are cached at open() time.
    /// PyTorch can use this slice to send data directly to the GPU
    /// via `.to("cuda")` or `.to("mps")`.
    pub fn get_tensor_bytes(&self, name: &str) -> std::io::Result<&[u8]> {
        let info = self.tensor_offsets.get(name).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("Tensor '{}' not found", name),
            )
        })?;

        let (offset, length) = info.data_offset;
        Ok(&self.mmap[offset..offset + length])
    }
}

/// NVIDIA GPUDirect Storage (GDS) / kvik-rs integration.
///
/// On Linux: Uses the `kvik-rs` crate to perform GPUDirect DMA transfers from NVMe storage
/// directly into GPU VRAM (cuFile), bypassing the CPU Host memory.
///
/// On macOS and other platforms: Fallbacks transparently to `MmapTensorReader` (Unified Memory),
/// emulating the target device loading.
pub mod gpudirect {
    use super::{MmapTensorReader, TensorInfo};
    #[cfg(target_os = "linux")]
    use serde::Deserialize;
    use std::path::Path;

    #[derive(Deserialize, Debug)]
    #[cfg(target_os = "linux")]
    struct SafeTensorHeaderEntry {
        dtype: String,
        shape: Vec<usize>,
        data_offsets: (usize, usize),
    }

    #[cfg(target_os = "linux")]
    pub struct GdsReader {
        handle: kvik_rs::FileHandle,
        tensor_offsets: std::collections::HashMap<String, TensorInfo>,
    }

    #[cfg(target_os = "linux")]
    impl GdsReader {
        pub fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
            let handle =
                kvik_rs::FileHandle::open(path.as_ref(), "r", 0o644, kvik_rs::CompatMode::Auto)?;

            // 1. Read the first 8 bytes (header size)
            let mut size_buf = [0u8; 8];
            handle.read_host(&mut size_buf, 0)?;
            let header_size = u64::from_le_bytes(size_buf) as usize;

            // 2. Read the JSON header
            let mut header_buf = vec![0u8; header_size];
            handle.read_host(&mut header_buf, 8)?;

            // 3. Parse JSON
            let header_map: std::collections::HashMap<String, serde_json::Value> =
                serde_json::from_slice(&header_buf).map_err(|e| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("Failed to parse JSON: {}", e),
                    )
                })?;

            let mut tensor_offsets = std::collections::HashMap::new();
            let data_start_offset = 8 + header_size;

            for (name, val) in header_map {
                if name == "__metadata__" {
                    continue;
                }
                let entry: SafeTensorHeaderEntry = serde_json::from_value(val).map_err(|e| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("Failed to parse tensor entry: {}", e),
                    )
                })?;

                let offset = data_start_offset + entry.data_offsets.0;
                let length = entry.data_offsets.1 - entry.data_offsets.0;

                tensor_offsets.insert(
                    name.clone(),
                    TensorInfo {
                        name,
                        shape: entry.shape,
                        dtype: entry.dtype,
                        data_offset: (offset, length),
                    },
                );
            }

            Ok(Self {
                handle,
                tensor_offsets,
            })
        }

        pub fn inspect(&self) -> Vec<&TensorInfo> {
            self.tensor_offsets.values().collect()
        }

        pub fn len(&self) -> usize {
            self.tensor_offsets.len()
        }

        pub fn is_empty(&self) -> bool {
            self.tensor_offsets.is_empty()
        }

        /// Read tensor data directly from file into GPU memory (VRAM) using GPUDirect Storage.
        ///
        /// # Safety
        ///
        /// `gpu_ptr` must point to a valid GPU device memory buffer of at least the tensor's size in bytes.
        pub unsafe fn read_tensor_to_device(
            &self,
            name: &str,
            gpu_ptr: *mut std::ffi::c_void,
            dev_offset: u64,
        ) -> std::io::Result<usize> {
            let info = self.tensor_offsets.get(name).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("Tensor '{}' not found", name),
                )
            })?;

            let (file_offset, length) = info.data_offset;

            // Cast raw pointer to generic mutable reference to satisfy kvik-rs signature
            let dev_ref = unsafe { &mut *(gpu_ptr as *mut u8) };
            self.handle
                .read(dev_ref, length, file_offset as u64, dev_offset)?;

            Ok(length)
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub struct GdsReader {
        mmap_reader: MmapTensorReader,
    }

    #[cfg(not(target_os = "linux"))]
    impl GdsReader {
        pub fn open<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
            let mmap_reader = MmapTensorReader::open(path)?;
            Ok(Self { mmap_reader })
        }

        pub fn inspect(&self) -> Vec<&TensorInfo> {
            self.mmap_reader.inspect()
        }

        pub fn len(&self) -> usize {
            self.mmap_reader.len()
        }

        pub fn is_empty(&self) -> bool {
            self.mmap_reader.is_empty()
        }

        /// Emulate direct DMA to device by copying file bytes into target memory pointer.
        ///
        /// # Safety
        ///
        /// `gpu_ptr` must point to a memory buffer (e.g. host allocation in tests) of at least the tensor's size in bytes.
        pub unsafe fn read_tensor_to_device(
            &self,
            name: &str,
            gpu_ptr: *mut std::ffi::c_void,
            dev_offset: u64,
        ) -> std::io::Result<usize> {
            let bytes = self.mmap_reader.get_tensor_bytes(name)?;
            let len = bytes.len();

            let dest = unsafe { (gpu_ptr as *mut u8).add(dev_offset as usize) };
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dest, len);
            }

            Ok(len)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::gpudirect::GdsReader;
    use std::collections::HashMap;

    #[test]
    fn test_gds_reader_fallback() {
        let dir = std::env::temp_dir().join("nra_tensor_gds_test.safetensors");

        // 1. Create a dummy SafeTensors file
        let data1 = vec![1u8, 2, 3, 4];
        let data2 = vec![5u8, 6, 7, 8, 9, 10, 11, 12];

        let mut tensors = HashMap::new();
        tensors.insert(
            "tensor_a".to_string(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![4], &data1).unwrap(),
        );
        tensors.insert(
            "tensor_b".to_string(),
            safetensors::tensor::TensorView::new(safetensors::Dtype::U8, vec![8], &data2).unwrap(),
        );

        let serialized = safetensors::tensor::serialize(&tensors, &None).unwrap();
        std::fs::write(&dir, serialized).unwrap();

        // 2. Open via GdsReader
        let reader = GdsReader::open(&dir).unwrap();
        assert_eq!(reader.len(), 2);

        // 3. Inspect metadata
        let infos = reader.inspect();
        assert_eq!(infos.len(), 2);

        // Verify shape
        let info_a = infos.iter().find(|i| i.name == "tensor_a").unwrap();
        assert_eq!(info_a.shape, vec![4]);

        // 4. Emulate reading to "device" using a CPU buffer acting as GPU pointer
        let mut dest_buffer = vec![0u8; 8];
        unsafe {
            let gpu_ptr = dest_buffer.as_mut_ptr() as *mut std::ffi::c_void;
            let read_bytes = reader
                .read_tensor_to_device("tensor_a", gpu_ptr, 0)
                .unwrap();
            assert_eq!(read_bytes, 4);
            assert_eq!(&dest_buffer[0..4], &[1u8, 2, 3, 4]);

            let read_bytes_b = reader
                .read_tensor_to_device("tensor_b", gpu_ptr, 0)
                .unwrap();
            assert_eq!(read_bytes_b, 8);
            assert_eq!(&dest_buffer, &[5u8, 6, 7, 8, 9, 10, 11, 12]);
        }

        std::fs::remove_file(&dir).ok();
    }
}
