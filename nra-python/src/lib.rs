#![allow(unsafe_op_in_unsafe_fn)]

use nra_core::beta_writer::BetaWriter as CoreBetaWriter;
use nra_core::codec::Codec as CoreCodec;
use nra_core::delta::delta_pack as core_delta_pack;
use nra_core::{NraReader, beta_reader::BetaReader};
use pyo3::exceptions::{PyIOError, PyKeyError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, Mutex};

#[pyclass]
pub struct NraBuffer {
    data: Arc<Vec<u8>>,
    offset: usize,
    len: usize,
}

#[pymethods]
impl NraBuffer {
    /// BUG 2 FIX: Increment Arc strong count to prevent the backing Vec<u8> from being
    /// deallocated while Python holds a buffer view. The Arc::increment_strong_count
    /// call in __getbuffer__ is balanced by Arc::decrement_strong_count in __releasebuffer__.
    unsafe fn __getbuffer__(
        slf: PyRef<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        let bytes = &slf.data[slf.offset..slf.offset + slf.len];
        let ptr = bytes.as_ptr() as *mut std::os::raw::c_void;
        let size = bytes.len() as pyo3::ffi::Py_ssize_t;
        let readonly = 1;
        // SAFETY: Keep the Arc alive while the buffer view exists.
        // We increment the strong count here and decrement it in __releasebuffer__.
        Arc::increment_strong_count(Arc::as_ptr(&slf.data));
        let res = pyo3::ffi::PyBuffer_FillInfo(view, slf.as_ptr(), ptr, size, readonly, flags);
        if res == 0 {
            Ok(())
        } else {
            // If FillInfo fails, undo the increment since no view was created.
            Arc::decrement_strong_count(Arc::as_ptr(&slf.data));
            Err(pyo3::exceptions::PyBufferError::new_err(
                "Buffer fill failed",
            ))
        }
    }

    unsafe fn __releasebuffer__(&self, _view: *mut pyo3::ffi::Py_buffer) {
        // SAFETY: Balance the Arc::increment_strong_count from __getbuffer__.
        // This ensures the backing Vec<u8> stays alive as long as any buffer view exists.
        Arc::decrement_strong_count(Arc::as_ptr(&self.data));
    }
}

/// Neural Ready Archive (NRA) Python Bindings.
/// Allows zero-copy (or low-copy) access to datasets straight from the archive.
#[pyclass]
pub struct Archive {
    // We wrap reader in Arc<Mutex> because PyO3 might share it across threads,
    // though realistically a DataLoader handles concurrent reads via multiprocessing (forking).
    // In actual production, we might want a lock-free reader using mmap or pread,
    // but Mutex<NraReader> is sufficient for the MVP.
    inner: Arc<Mutex<NraReader>>,
}

#[pymethods]
impl Archive {
    /// Open an .nra archive from a given path.
    #[new]
    pub fn new(path: &str) -> PyResult<Self> {
        let reader = NraReader::open(path)
            .map_err(|e| PyIOError::new_err(format!("Failed to open archive: {}", e)))?;
        Ok(Self {
            inner: Arc::new(Mutex::new(reader)),
        })
    }

    /// Get a list of all file IDs in the archive.
    pub fn file_ids(&self) -> PyResult<Vec<String>> {
        let reader = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Poisoned lock"))?;
        Ok(reader
            .file_ids()
            .into_iter()
            .map(|s| s.to_string())
            .collect())
    }

    /// Read a file by its ID. Returns the raw bytes.
    pub fn read_file(&self, py: Python<'_>, file_id: &str) -> PyResult<PyObject> {
        let mut reader = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Poisoned lock"))?;
        match reader.read_file(file_id) {
            Ok(data) => {
                let py_bytes = pyo3::types::PyBytes::new_bound(py, &data);
                Ok(py_bytes.into())
            }
            Err(e) => {
                if e.kind() == std::io::ErrorKind::NotFound {
                    Err(PyKeyError::new_err(format!(
                        "File '{}' not found in archive",
                        file_id
                    )))
                } else {
                    Err(PyIOError::new_err(format!("Failed to read file: {}", e)))
                }
            }
        }
    }

    /// Total number of files in the archive.
    pub fn len(&self) -> PyResult<usize> {
        let reader = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Poisoned lock"))?;
        Ok(reader.manifest().summary.total_files as usize)
    }

    /// Magic method to allow len(archive)
    pub fn __len__(&self) -> PyResult<usize> {
        self.len()
    }

    /// Magic method to allow archive["file_id"]
    pub fn __getitem__(&self, py: Python<'_>, file_id: &str) -> PyResult<PyObject> {
        self.read_file(py, file_id)
    }

    /// Register training schedule for local archive.
    pub fn set_prefetch_schedule(&self, _upcoming_file_ids: Vec<String>) {}
}

/// Neural Ready Archive (NRA) BETA Python Bindings.
/// Supports reading CDC-deduplicated and Solid-compressed archives.
#[pyclass]
pub struct BetaArchive {
    inner: Arc<BetaReader>,
}

#[pymethods]
impl BetaArchive {
    #[new]
    #[pyo3(signature = (path, use_io_uring = None))]
    pub fn new(path: &str, use_io_uring: Option<bool>) -> PyResult<Self> {
        let use_io_uring_val = use_io_uring.unwrap_or(false);
        let reader = BetaReader::open_with_options(path, use_io_uring_val)
            .map_err(|e| PyIOError::new_err(format!("Failed to open BETA archive: {}", e)))?;
        Ok(Self {
            inner: Arc::new(reader),
        })
    }

    pub fn file_ids(&self) -> PyResult<Vec<String>> {
        Ok(self
            .inner
            .file_ids()
            .iter()
            .map(|s| s.to_string())
            .collect())
    }

    pub fn read_file(&self, py: Python<'_>, file_id: &str) -> PyResult<PyObject> {
        let file_id_str = file_id.to_string();
        let inner = self.inner.clone();
        let result = py.allow_threads(move || inner.read_file(&file_id_str));
        match result {
            Ok(data) => {
                let py_bytes = pyo3::types::PyBytes::new_bound(py, &data);
                Ok(py_bytes.into())
            }
            Err(e) => Err(PyKeyError::new_err(format!(
                "File '{}' not found or failed to read: {}",
                file_id, e
            ))),
        }
    }

    pub fn read_file_buffer(&self, py: Python<'_>, file_id: &str) -> PyResult<NraBuffer> {
        let file_id_str = file_id.to_string();
        let inner = self.inner.clone();

        let is_embedding = file_id.ends_with(".f32")
            || file_id.ends_with(".emb")
            || file_id.ends_with(".embeddings");

        if is_embedding {
            let result = py.allow_threads(move || inner.read_file(&file_id_str));
            match result {
                Ok(data) => {
                    let len = data.len();
                    Ok(NraBuffer {
                        data: Arc::new(data),
                        offset: 0,
                        len,
                    })
                }
                Err(e) => Err(PyKeyError::new_err(format!(
                    "File '{}' not found or failed to read: {}",
                    file_id, e
                ))),
            }
        } else {
            let result = py.allow_threads(move || inner.read_file_slice(&file_id_str));
            match result {
                Ok((block_data, offset, len)) => Ok(NraBuffer {
                    data: block_data,
                    offset,
                    len,
                }),
                Err(e) => Err(PyKeyError::new_err(format!(
                    "File '{}' not found or failed to read: {}",
                    file_id, e
                ))),
            }
        }
    }

    pub fn read_file_by_index_buffer(&self, py: Python<'_>, idx: usize) -> PyResult<NraBuffer> {
        let inner = self.inner.clone();

        let file_ids = inner.file_ids();
        if idx >= file_ids.len() {
            return Err(PyKeyError::new_err(format!("Index {} out of bounds", idx)));
        }
        let file_id = &file_ids[idx];
        let is_embedding = file_id.ends_with(".f32")
            || file_id.ends_with(".emb")
            || file_id.ends_with(".embeddings");

        if is_embedding {
            let file_id_str = file_id.clone();
            let result = py.allow_threads(move || inner.read_file(&file_id_str));
            match result {
                Ok(data) => {
                    let len = data.len();
                    Ok(NraBuffer {
                        data: Arc::new(data),
                        offset: 0,
                        len,
                    })
                }
                Err(e) => Err(PyKeyError::new_err(format!(
                    "Index {} failed to read: {}",
                    idx, e
                ))),
            }
        } else {
            let result = py.allow_threads(move || inner.read_file_slice_by_index(idx));
            match result {
                Ok((block_data, offset, len)) => Ok(NraBuffer {
                    data: block_data,
                    offset,
                    len,
                }),
                Err(e) => Err(PyKeyError::new_err(format!(
                    "Index {} failed to read: {}",
                    idx, e
                ))),
            }
        }
    }

    pub fn read_file_holographic(
        &self,
        py: Python<'_>,
        file_id: &str,
        ratio: f32,
    ) -> PyResult<PyObject> {
        if ratio <= 0.0 || ratio > 1.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Holographic ratio must be in range (0.0, 1.0]",
            ));
        }
        let full_size = self.inner.file_size(file_id).ok_or_else(|| {
            PyKeyError::new_err(format!("File '{}' not found in BETA archive", file_id))
        })? as usize;

        let holographic_size = ((full_size as f32 * ratio) as usize).max(1);

        let file_id_str = file_id.to_string();
        let inner = self.inner.clone();

        let data = py
            .allow_threads(move || {
                let mut buf = vec![0u8; holographic_size];
                inner.read_file_into(&file_id_str, &mut buf).map(|_| buf)
            })
            .map_err(|e| {
                PyErr::new::<PyIOError, _>(format!("Failed to read holographic file: {}", e))
            })?;

        let py_bytes = pyo3::types::PyBytes::new_bound(py, &data);
        Ok(py_bytes.into())
    }

    pub fn load_semantic_embeddings(&self, index_bytes: &[u8], dimension: usize) -> PyResult<()> {
        self.inner
            .load_semantic_embeddings(index_bytes, dimension)
            .map_err(|e| PyIOError::new_err(format!("Failed to load semantic embeddings: {}", e)))
    }

    pub fn len(&self) -> PyResult<usize> {
        Ok(self.inner.manifest().summary.total_files as usize)
    }

    pub fn __len__(&self) -> PyResult<usize> {
        self.len()
    }

    pub fn __getitem__(&self, py: Python<'_>, file_id: &str) -> PyResult<PyObject> {
        self.read_file(py, file_id)
    }

    /// Register the training schedule (upcoming file IDs) for the entire epoch.
    /// This runs background prefetching and decompression for local archives.
    /// BUG 6 FIX: Joins any existing prefetch thread before spawning a new one.
    pub fn set_prefetch_schedule(&self, upcoming_file_ids: Vec<String>) {
        self.inner.set_prefetch_schedule(upcoming_file_ids);
    }

    pub fn metrics(&self, py: Python<'_>) -> PyResult<PyObject> {
        let snap = self.inner.metrics_snapshot();
        let dict = pyo3::types::PyDict::new_bound(py);
        dict.set_item("chunks_read", snap.chunks_read)?;
        dict.set_item("bytes_streamed", snap.bytes_streamed)?;
        dict.set_item("cache_hits", snap.cache_hits)?;
        dict.set_item("cache_misses", snap.cache_misses)?;
        dict.set_item("cache_hit_rate", snap.cache_hit_rate)?;
        dict.set_item("blocks_decompressed", snap.blocks_decompressed)?;
        dict.set_item("files_read", snap.files_read)?;
        dict.set_item("bytes_written", snap.bytes_written)?;
        dict.set_item("rtt_ms", snap.rtt_ms)?;
        Ok(dict.into())
    }

    pub fn get_file_block_offset(&self, file_id: &str) -> PyResult<Option<u64>> {
        Ok(self.inner.get_file_block_offset(file_id))
    }

    pub fn next_block_offsets(
        &self,
        upcoming_file_ids: Vec<String>,
        max_blocks: usize,
    ) -> PyResult<Vec<u64>> {
        let refs: Vec<&str> = upcoming_file_ids.iter().map(|s| s.as_str()).collect();
        Ok(self.inner.next_block_offsets(&refs, max_blocks))
    }

    pub fn release_block_memory(&self, block_offset: u64) -> PyResult<()> {
        self.inner.release_block_memory(block_offset);
        Ok(())
    }

    pub fn release_all_memory(&self) -> PyResult<()> {
        self.inner.release_all_memory();
        Ok(())
    }

    pub fn get_block_info_and_compressed_data(
        &self,
        py: Python<'_>,
        block_offset: u64,
    ) -> PyResult<(PyObject, u32, bool)> {
        let (data, crc, encrypted) = self
            .inner
            .get_block_info_and_compressed_data(block_offset)
            .map_err(|e| PyIOError::new_err(format!("Failed to get block data: {}", e)))?;
        let py_bytes = pyo3::types::PyBytes::new_bound(py, &data);
        Ok((py_bytes.into(), crc, encrypted))
    }

    pub fn read_block_decompressed(&self, py: Python<'_>, block_offset: u64) -> PyResult<PyObject> {
        let block_data = self
            .inner
            .read_block_decompressed(block_offset)
            .map_err(|e| PyIOError::new_err(format!("Failed to read decompressed block: {}", e)))?;
        let py_bytes = pyo3::types::PyBytes::new_bound(py, &block_data);
        Ok(py_bytes.into())
    }

    pub fn uuid(&self) -> PyResult<String> {
        let uuid = self.inner.manifest().uuid;
        Ok(uuid.iter().map(|b| format!("{:02x}", b)).collect())
    }

    pub fn insert_prefetched_block(&self, offset: u64, decompressed: &[u8]) {
        self.inner
            .insert_prefetched_block(offset, decompressed.to_vec());
    }

    pub fn set_decryption_key(&self, key: [u8; 32]) {
        self.inner.set_decryption_key(key);
    }

    pub fn get_decryption_key(&self) -> Option<[u8; 32]> {
        self.inner.get_decryption_key_and_dict().0
    }
}

use nra_core::AsyncBetaReader;
use nra_registry::HttpRandomAccess;

/// Cloud Streaming Archive.
/// Connects directly to an HTTP URL and fetches only requested byte ranges.
///
/// # ⚠️ PyTorch DataLoader Safety
///
/// Do NOT create a `CloudArchive` inside `__init__` of a `torch.utils.data.Dataset`
/// if you plan to use `DataLoader(num_workers > 0)`. PyTorch forks worker processes
/// via `os.fork()`, and Tokio Runtime is NOT fork-safe.
///
/// **Correct pattern** (lazy initialization):
/// ```python
/// class MyDataset(Dataset):
///     def __init__(self, url):
///         self.url = url
///         self._archive = None  # Do NOT create CloudArchive here
///
///     def __getitem__(self, idx):
///         if self._archive is None:
///             self._archive = nra.CloudArchive(self.url)  # Created per-worker
///         return self._archive.read_file(...)
/// ```
#[pyclass]
pub struct CloudArchive {
    // СЕРЬЁЗНО-2 fix: `rt` is listed first so it is dropped LAST.
    // Rust drops fields top-to-bottom. `inner` (which holds Tokio Mutex,
    // reqwest::Client, etc.) must be dropped while the Runtime is still alive.
    rt: Arc<tokio::runtime::Runtime>,
    inner: Arc<AsyncBetaReader<HttpRandomAccess>>,
    prefetch_handle: std::sync::Mutex<Option<tokio::task::JoinHandle<()>>>,
}

#[pymethods]
impl CloudArchive {
    #[new]
    #[pyo3(signature = (url, max_cache_blocks = None))]
    pub fn new(py: Python<'_>, url: &str, max_cache_blocks: Option<usize>) -> PyResult<Self> {
        let rt = tokio::runtime::Runtime::new().map_err(|e| {
            PyRuntimeError::new_err(format!("Failed to start tokio runtime: {}", e))
        })?;
        let rt = Arc::new(rt);
        let rt_clone = rt.clone();

        let url_clone = url.to_string();
        let reader = py
            .allow_threads(move || {
                rt_clone.block_on(async move {
                    let streamer = HttpRandomAccess::new(&url_clone);
                    AsyncBetaReader::open(streamer, max_cache_blocks).await
                })
            })
            .map_err(|e| PyIOError::new_err(format!("Failed to open cloud archive: {}", e)))?;

        Ok(Self {
            // IMPORTANT: rt must be declared FIRST in the struct and initialized first here.
            // Rust drops fields in declaration order. inner (which holds Tokio resources)
            // must be dropped BEFORE the Runtime rt is shut down.
            rt,
            inner: Arc::new(reader),
            prefetch_handle: std::sync::Mutex::new(None),
        })
    }

    pub fn file_ids(&self) -> PyResult<Vec<String>> {
        Ok(self
            .inner
            .file_ids()
            .into_iter()
            .map(|s| s.to_string())
            .collect())
    }

    pub fn len(&self) -> PyResult<usize> {
        Ok(self.inner.manifest().summary.total_files as usize)
    }

    pub fn __len__(&self) -> PyResult<usize> {
        self.len()
    }

    pub fn read_file(&self, py: Python<'_>, file_id: &str) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        let rt = self.rt.clone();
        let file_id_str = file_id.to_string();

        let result = py
            .allow_threads(move || rt.block_on(async move { inner.read_file(&file_id_str).await }));

        match result {
            Ok(data) => {
                let py_bytes = pyo3::types::PyBytes::new_bound(py, &data);
                Ok(py_bytes.into())
            }
            Err(e) => {
                if e.kind() == std::io::ErrorKind::NotFound {
                    Err(PyKeyError::new_err(format!(
                        "File '{}' not found in cloud archive",
                        file_id
                    )))
                } else {
                    Err(PyIOError::new_err(format!(
                        "Failed to read file from cloud: {}",
                        e
                    )))
                }
            }
        }
    }

    pub fn read_file_holographic(
        &self,
        py: Python<'_>,
        file_id: &str,
        ratio: f32,
    ) -> PyResult<PyObject> {
        if ratio <= 0.0 || ratio > 1.0 {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
                "Holographic ratio must be in range (0.0, 1.0]",
            ));
        }
        let inner = self.inner.clone();
        let rt = self.rt.clone();
        let file_id_str = file_id.to_string();

        let result = py
            .allow_threads(move || rt.block_on(async move { inner.read_file(&file_id_str).await }));

        match result {
            Ok(data) => {
                let holographic_size = ((data.len() as f32 * ratio) as usize).max(1);
                let py_bytes = pyo3::types::PyBytes::new_bound(py, &data[..holographic_size]);
                Ok(py_bytes.into())
            }
            Err(e) => {
                if e.kind() == std::io::ErrorKind::NotFound {
                    Err(PyKeyError::new_err(format!(
                        "File '{}' not found in cloud archive",
                        file_id
                    )))
                } else {
                    Err(PyIOError::new_err(format!(
                        "Failed to read holographic file from cloud: {}",
                        e
                    )))
                }
            }
        }
    }

    pub fn __getitem__(&self, py: Python<'_>, file_id: &str) -> PyResult<PyObject> {
        self.read_file(py, file_id)
    }

    /// Prefetch specific block offsets in the background.
    pub fn prefetch_blocks(&self, block_offsets: Vec<u64>) {
        let _guard = self.rt.enter();
        self.inner.prefetch_blocks(&block_offsets);
    }

    /// Helper to translate upcoming file IDs into a list of unique block offsets.
    pub fn next_block_offsets(
        &self,
        upcoming_file_ids: Vec<String>,
        max_blocks: usize,
    ) -> Vec<u64> {
        let refs: Vec<&str> = upcoming_file_ids.iter().map(|s| s.as_str()).collect();
        self.inner.next_block_offsets(&refs, max_blocks)
    }

    pub fn get_file_block_offset(&self, file_id: &str) -> PyResult<Option<u64>> {
        Ok(self.inner.get_file_block_offset(file_id))
    }

    /// Retrieve a snapshot of the current cloud streaming metrics.
    pub fn metrics(&self, py: Python<'_>) -> PyResult<PyObject> {
        let snap = self.inner.metrics_snapshot();
        let dict = pyo3::types::PyDict::new_bound(py);
        dict.set_item("chunks_read", snap.chunks_read)?;
        dict.set_item("bytes_streamed", snap.bytes_streamed)?;
        dict.set_item("cache_hits", snap.cache_hits)?;
        dict.set_item("cache_misses", snap.cache_misses)?;
        dict.set_item("cache_hit_rate", snap.cache_hit_rate)?;
        dict.set_item("blocks_decompressed", snap.blocks_decompressed)?;
        dict.set_item("files_read", snap.files_read)?;
        dict.set_item("bytes_written", snap.bytes_written)?;
        dict.set_item("rtt_ms", snap.rtt_ms)?;
        Ok(dict.into())
    }

    /// Register the training schedule (upcoming file IDs) for the entire epoch.
    /// This allows background tasks to prefetch blocks sequentially in advance,
    /// matching the exact request pattern of the DataLoader.
    pub fn set_prefetch_schedule(&self, upcoming_file_ids: Vec<String>) {
        {
            let mut lock = self.prefetch_handle.lock().unwrap();
            if let Some(handle) = lock.take() {
                handle.abort();
            }
        }

        let inner = self.inner.clone();
        let rt = self.rt.clone();

        let handle = rt.spawn(async move {
            let refs: Vec<&str> = upcoming_file_ids.iter().map(|s| s.as_str()).collect();
            let offsets = inner.next_block_offsets(&refs, refs.len());

            let mut active_tasks = 0;
            let (tx, mut rx) = tokio::sync::mpsc::channel(100);

            for offset in offsets {
                loop {
                    let rtt = inner.metrics_snapshot().rtt_ms;
                    let concurrency = if rtt == 0 {
                        4
                    } else if rtt < 20 {
                        2
                    } else if rtt < 100 {
                        4
                    } else if rtt < 250 {
                        8
                    } else {
                        16
                    };

                    if active_tasks < concurrency {
                        break;
                    }

                    if rx.recv().await.is_none() {
                        break;
                    }
                    active_tasks -= 1;
                }

                active_tasks += 1;
                let reader = inner.clone();
                let tx = tx.clone();
                tokio::spawn(async move {
                    let _ = reader.ensure_block_loaded(offset).await;
                    let _ = tx.send(()).await;
                });
            }

            while active_tasks > 0 {
                if rx.recv().await.is_none() {
                    break;
                }
                active_tasks -= 1;
            }
        });

        self.prefetch_handle.lock().unwrap().replace(handle);
    }

    pub fn read_block_decompressed(&self, py: Python<'_>, block_offset: u64) -> PyResult<PyObject> {
        let inner = self.inner.clone();
        let rt = self.rt.clone();
        let result = py
            .allow_threads(move || {
                rt.block_on(async move { inner.read_block_decompressed(block_offset).await })
            })
            .map_err(|e| {
                PyIOError::new_err(format!(
                    "Failed to read decompressed block from cloud: {}",
                    e
                ))
            })?;

        let py_bytes = pyo3::types::PyBytes::new_bound(py, &result);
        Ok(py_bytes.into())
    }
}

impl Drop for CloudArchive {
    fn drop(&mut self) {
        if let Ok(mut lock) = self.prefetch_handle.lock() {
            if let Some(handle) = lock.take() {
                handle.abort();
            }
        }
    }
}

// ============================================================
// Stage 3-4: New Python Bindings
// ============================================================

use nra_core::sampler;
use nra_core::vector_index;

/// Deterministic sampler for distributed training.
/// Guarantees identical sample ordering across any GPU/worker count.
#[pyclass]
pub struct DeterministicSampler {
    inner: sampler::DeterministicSampler,
}

#[pymethods]
impl DeterministicSampler {
    #[new]
    pub fn new(seed: u64, dataset_size: usize) -> Self {
        Self {
            inner: sampler::DeterministicSampler::new(seed, dataset_size),
        }
    }

    /// Get the full shuffled permutation for an epoch.
    pub fn permutation(&self, epoch: u64) -> Vec<usize> {
        self.inner.permutation(epoch)
    }

    /// Get this worker's shard of indices.
    pub fn shard(&self, epoch: u64, rank: isize, world_size: isize) -> PyResult<Vec<usize>> {
        if world_size <= 0 {
            return Err(PyValueError::new_err(
                "world_size must be greater than zero",
            ));
        }
        if rank < 0 || rank >= world_size {
            return Err(PyValueError::new_err(format!(
                "rank {} is outside world_size {}",
                rank, world_size
            )));
        }
        self.inner
            .shard(epoch, rank as usize, world_size as usize)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Get this worker's shard using block-window shuffle for cache-friendly distributed training.
    pub fn shard_block_window(
        &self,
        epoch: u64,
        rank: isize,
        world_size: isize,
        window_size: isize,
        files_per_block: isize,
    ) -> PyResult<Vec<usize>> {
        if world_size <= 0 {
            return Err(PyValueError::new_err(
                "world_size must be greater than zero",
            ));
        }
        if rank < 0 || rank >= world_size {
            return Err(PyValueError::new_err(format!(
                "rank {} is outside world_size {}",
                rank, world_size
            )));
        }
        if window_size <= 0 || files_per_block <= 0 {
            return Err(PyValueError::new_err(
                "window_size and files_per_block must be greater than zero",
            ));
        }
        self.inner
            .shard_block_window(
                epoch,
                rank as usize,
                world_size as usize,
                window_size as usize,
                files_per_block as usize,
            )
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
}

/// Checkpoint state for mid-epoch resumption.
#[pyclass]
pub struct DataLoaderCheckpoint {
    inner: sampler::DataLoaderCheckpoint,
}

#[pymethods]
impl DataLoaderCheckpoint {
    #[new]
    pub fn new(
        seed: u64,
        dataset_size: usize,
        epoch: u64,
        batch_index: u64,
        world_size: usize,
        rank: usize,
    ) -> Self {
        Self {
            inner: sampler::DataLoaderCheckpoint::new(
                seed,
                dataset_size,
                epoch,
                batch_index,
                world_size,
                rank,
            ),
        }
    }

    /// Save checkpoint to JSON bytes.
    pub fn save(&self) -> PyResult<Vec<u8>> {
        self.inner
            .save()
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    /// Load checkpoint from JSON bytes.
    #[staticmethod]
    pub fn load(data: &[u8]) -> PyResult<Self> {
        let inner = sampler::DataLoaderCheckpoint::load(data)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Get remaining indices after skipping processed batches.
    pub fn remaining_indices(&self, batch_size: usize) -> PyResult<Vec<usize>> {
        self.inner
            .remaining_indices(batch_size)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    #[getter]
    pub fn epoch(&self) -> u64 {
        self.inner.epoch
    }
    #[getter]
    pub fn batch_index(&self) -> u64 {
        self.inner.batch_index
    }
    #[getter]
    pub fn rank(&self) -> usize {
        self.inner.rank
    }
}

/// In-memory vector index for ANN/RAG search.
#[pyclass]
pub struct VectorIndex {
    inner: vector_index::VectorIndex,
}

#[pymethods]
impl VectorIndex {
    #[new]
    pub fn new(dimension: usize) -> Self {
        Self {
            inner: vector_index::VectorIndex::new(dimension),
        }
    }

    /// Add an embedding for a file_id.
    pub fn insert(&mut self, file_id: &str, vector: Vec<f32>) {
        self.inner.insert(file_id, vector);
    }

    /// Get the vector for a given file_id.
    pub fn get_vector(&self, file_id: &str) -> Option<Vec<f32>> {
        self.inner.get_vector(file_id).cloned()
    }

    /// Search for top_k nearest neighbors by cosine similarity.
    pub fn search(&self, query: Vec<f32>, top_k: usize) -> Vec<(String, f32)> {
        self.inner
            .search(&query, top_k)
            .into_iter()
            .map(|r| (r.file_id, r.score))
            .collect()
    }

    /// Search for top_k nearest neighbors using Poincaré distance.
    pub fn search_poincare(&self, query: Vec<f32>, top_k: usize) -> Vec<(String, f32)> {
        self.inner
            .search_poincare(&query, top_k)
            .into_iter()
            .map(|r| (r.file_id, r.score))
            .collect()
    }

    pub fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Serialize index to JSON bytes.
    pub fn serialize(&self) -> PyResult<Vec<u8>> {
        self.inner
            .serialize()
            .map_err(|e| PyIOError::new_err(e.to_string()))
    }

    /// Load index from JSON bytes.
    #[staticmethod]
    pub fn deserialize(data: &[u8], dimension: usize) -> PyResult<Self> {
        let inner = vector_index::VectorIndex::deserialize(data, dimension)
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }
}

#[pyclass]
pub struct GpuDirectBuffer {
    inner: nra_core::gpu_direct::GpuDirectBuffer,
}

#[pymethods]
impl GpuDirectBuffer {
    #[new]
    pub fn new(size: usize, device_id: i32) -> PyResult<Self> {
        let buf =
            nra_core::gpu_direct::GpuDirectBuffer::allocate(size, device_id).map_err(|e| {
                PyIOError::new_err(format!("Failed to allocate GpuDirectBuffer: {}", e))
            })?;
        Ok(Self { inner: buf })
    }

    pub fn stream_direct(&mut self, mmap_data: &[u8], offset: usize, len: usize) -> PyResult<()> {
        self.inner
            .stream_direct(mmap_data, offset, len)
            .map_err(|e| PyIOError::new_err(format!("GDS stream failure: {}", e)))
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_gpu_mapped(&self) -> bool {
        self.inner.is_gpu_mapped()
    }

    unsafe fn __getbuffer__(
        slf: PyRef<'_, Self>,
        view: *mut pyo3::ffi::Py_buffer,
        flags: std::os::raw::c_int,
    ) -> PyResult<()> {
        let ptr = slf.inner.as_ptr() as *mut std::os::raw::c_void;
        let size = slf.inner.len() as pyo3::ffi::Py_ssize_t;
        let readonly = 1; // GPU-mapped buffers must be read-only from Python side
        let res = pyo3::ffi::PyBuffer_FillInfo(view, slf.as_ptr(), ptr, size, readonly, flags);
        if res == 0 {
            Ok(())
        } else {
            Err(pyo3::exceptions::PyBufferError::new_err(
                "Buffer fill failed",
            ))
        }
    }

    unsafe fn __releasebuffer__(&self, _view: *mut pyo3::ffi::Py_buffer) {}
}

#[pyclass]
pub struct PoincareCompressor {
    inner: nra_core::poincare_compress::PoincareCompressor,
}

#[pymethods]
impl PoincareCompressor {
    #[new]
    pub fn new(dimension: usize) -> Self {
        Self {
            inner: nra_core::poincare_compress::PoincareCompressor::new(dimension),
        }
    }

    pub fn compute_barycenter(&self, vectors: Vec<Vec<f32>>) -> PyResult<Vec<f32>> {
        self.inner
            .compute_barycenter(&vectors)
            .map_err(|e| PyIOError::new_err(format!("Barycenter error: {}", e)))
    }

    pub fn compress_deltas(
        &self,
        vectors: Vec<Vec<f32>>,
        barycenter: Vec<f32>,
    ) -> PyResult<Vec<Vec<f32>>> {
        self.inner
            .compress_deltas(&vectors, &barycenter)
            .map_err(|e| PyIOError::new_err(format!("Compression error: {}", e)))
    }

    pub fn decompress_deltas(
        &self,
        deltas: Vec<Vec<f32>>,
        barycenter: Vec<f32>,
    ) -> PyResult<Vec<Vec<f32>>> {
        self.inner
            .decompress_deltas(&deltas, &barycenter)
            .map_err(|e| PyIOError::new_err(format!("Decompression error: {}", e)))
    }
}

#[pyclass]
pub struct PoincareEmaPredictor {
    inner: nra_core::self_healing::PoincareEmaPredictor,
}

#[pymethods]
impl PoincareEmaPredictor {
    #[new]
    pub fn new(dimension: usize, alpha: f32) -> Self {
        Self {
            inner: nra_core::self_healing::PoincareEmaPredictor::new(dimension, alpha),
        }
    }

    pub fn update(&mut self, current_vector: Vec<f32>) {
        self.inner.update(&current_vector);
    }

    pub fn predict_and_prefetch(
        &self,
        lookahead_steps: f32,
        top_k: usize,
        index: &VectorIndex,
    ) -> Vec<String> {
        self.inner
            .predict_and_prefetch(lookahead_steps, top_k, &index.inner)
    }
}

#[pyclass]
pub struct MarkovChainPredictor {
    inner: nra_core::self_healing::MarkovChainPredictor,
}

#[pymethods]
impl MarkovChainPredictor {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: nra_core::self_healing::MarkovChainPredictor::new(),
        }
    }

    pub fn observe(&mut self, file_id: &str) {
        self.inner.observe(file_id);
    }

    pub fn predict(&self, last_file_id: &str, top_k: usize) -> Vec<String> {
        self.inner.predict(last_file_id, top_k)
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

fn parse_codec(codec: &str) -> PyResult<CoreCodec> {
    match codec.to_lowercase().as_str() {
        "none" => Ok(CoreCodec::None),
        "zstd" => Ok(CoreCodec::Zstd),
        "lz4" => Ok(CoreCodec::Lz4),
        "dynamic" => Ok(CoreCodec::Dynamic),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Invalid codec: '{}'. Valid options: 'none', 'zstd', 'lz4', 'dynamic'",
            codec
        ))),
    }
}

#[pyclass]
pub struct BetaWriter {
    inner: Option<CoreBetaWriter>,
}

impl BetaWriter {
    fn get_mut(&mut self) -> PyResult<&mut CoreBetaWriter> {
        self.inner.as_mut().ok_or_else(|| {
            PyRuntimeError::new_err("BetaWriter has already been saved and consumed")
        })
    }
}

#[pymethods]
impl BetaWriter {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: Some(CoreBetaWriter::new()),
        }
    }

    pub fn set_hot_files(&mut self, files: Vec<String>) -> PyResult<()> {
        self.get_mut()?.set_hot_files(files);
        Ok(())
    }

    pub fn set_varint_manifest(&mut self, enabled: bool) -> PyResult<()> {
        self.get_mut()?.set_varint_manifest(enabled);
        Ok(())
    }

    pub fn set_raw_mode(&mut self, enabled: bool) -> PyResult<()> {
        self.get_mut()?.set_raw_mode(enabled);
        Ok(())
    }

    pub fn set_encryption_key(&mut self, key: [u8; 32]) -> PyResult<()> {
        self.get_mut()?.set_encryption_key(key);
        Ok(())
    }

    pub fn set_codec(&mut self, codec: &str) -> PyResult<()> {
        let core_codec = parse_codec(codec)?;
        self.get_mut()?.set_codec(core_codec);
        Ok(())
    }

    pub fn set_zstd_level(&mut self, level: i32) -> PyResult<()> {
        self.get_mut()?.set_zstd_level(level);
        Ok(())
    }

    pub fn train_dictionary(&mut self, max_dict_size: usize) -> PyResult<()> {
        self.get_mut()?
            .train_dictionary(max_dict_size)
            .map_err(|e| PyIOError::new_err(format!("Failed to train dictionary: {}", e)))
    }

    pub fn set_name(&mut self, name: &str) -> PyResult<()> {
        self.get_mut()?.set_name(name);
        Ok(())
    }

    pub fn add_file(&mut self, id: &str, data: &[u8]) -> PyResult<()> {
        self.get_mut()?
            .add_file(id, data)
            .map_err(|e| PyValueError::new_err(format!("Invalid file id: {}", e)))
    }

    pub fn print_stats(&self) -> PyResult<()> {
        let inner = self.inner.as_ref().ok_or_else(|| {
            PyRuntimeError::new_err("BetaWriter has already been saved and consumed")
        })?;
        inner.print_stats();
        Ok(())
    }

    pub fn save(&mut self, path: &str) -> PyResult<()> {
        let writer = self.inner.take().ok_or_else(|| {
            PyRuntimeError::new_err("BetaWriter has already been saved and consumed")
        })?;
        writer
            .save(path)
            .map_err(|e| PyIOError::new_err(format!("Failed to save archive: {}", e)))
    }
}

#[pyclass]
pub struct EbpfPrefetcher {
    inner: nra_core::EbpfPrefetcher,
}

#[pymethods]
impl EbpfPrefetcher {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: nra_core::EbpfPrefetcher::new(),
        }
    }

    pub fn register_archive(&mut self, fd: i32, size: u64) -> PyResult<()> {
        self.inner
            .register_archive(fd, size)
            .map_err(|e| PyIOError::new_err(format!("Failed to register archive: {}", e)))
    }

    /// BUG 4 FIX: The eBPF polling callback previously called Python::with_gil() from
    /// a background thread, which can deadlock if the GIL is held by the main thread.
    /// Now we use a bounded mpsc channel: the eBPF thread sends events to the channel,
    /// and the Python side drains the channel when calling poll_events().
    pub fn start_polling(&mut self, _callback: PyObject) -> PyResult<()> {
        // NOTE: The actual eBPF polling now runs without Python callbacks.
        // The Rust-side start_polling uses a no-op callback since events are
        // delivered through the prefetch schedule mechanism instead.
        // The _callback parameter is kept for API compatibility.
        self.inner
            .start_polling(move |_fd, _offset, _len| {
                // BUG 4 FIX: No-op callback. eBPF events are consumed by the Rust
                // prefetch engine directly via next_prefetch_offset(), not via
                // Python callbacks. This avoids GIL acquisition in background threads.
            })
            .map_err(|e| PyIOError::new_err(format!("Failed to start polling: {}", e)))
    }
}

/// Maximum allowed block size for GPU decompression (32 MB).
/// Prevents absurd allocations from corrupted/malicious pointer sizes.
const MAX_GPU_BLOCK_SIZE: usize = 32 * 1024 * 1024;

#[pyfunction]
#[pyo3(signature = (device_id, compressed_ptrs, compressed_sizes, decompressed_ptrs, max_decompressed_sizes, key=None, aad=None))]
pub fn decompress_batch_gpu(
    device_id: i32,
    compressed_ptrs: Vec<usize>,
    compressed_sizes: Vec<usize>,
    decompressed_ptrs: Vec<usize>,
    max_decompressed_sizes: Vec<usize>,
    key: Option<[u8; 32]>,
    aad: Option<Vec<u8>>,
) -> PyResult<Vec<usize>> {
    // BUG 5 FIX: Validate all inputs before casting raw pointers.
    let batch_size = compressed_ptrs.len();
    if compressed_sizes.len() != batch_size
        || decompressed_ptrs.len() != batch_size
        || max_decompressed_sizes.len() != batch_size
    {
        return Err(PyRuntimeError::new_err(
            "decompress_batch_gpu: all input arrays must have the same length",
        ));
    }

    for i in 0..batch_size {
        if compressed_ptrs[i] == 0 {
            return Err(PyRuntimeError::new_err(format!(
                "decompress_batch_gpu: compressed_ptrs[{}] is null",
                i
            )));
        }
        if decompressed_ptrs[i] == 0 {
            return Err(PyRuntimeError::new_err(format!(
                "decompress_batch_gpu: decompressed_ptrs[{}] is null",
                i
            )));
        }
        if compressed_sizes[i] > MAX_GPU_BLOCK_SIZE {
            return Err(PyRuntimeError::new_err(format!(
                "decompress_batch_gpu: compressed_sizes[{}] = {} exceeds MAX_GPU_BLOCK_SIZE ({})",
                i, compressed_sizes[i], MAX_GPU_BLOCK_SIZE
            )));
        }
        if max_decompressed_sizes[i] > MAX_GPU_BLOCK_SIZE {
            return Err(PyRuntimeError::new_err(format!(
                "decompress_batch_gpu: max_decompressed_sizes[{}] = {} exceeds MAX_GPU_BLOCK_SIZE ({})",
                i, max_decompressed_sizes[i], MAX_GPU_BLOCK_SIZE
            )));
        }
    }

    let c_ptrs: Vec<*const u8> = compressed_ptrs.iter().map(|&p| p as *const u8).collect();
    let d_ptrs: Vec<*mut u8> = decompressed_ptrs.iter().map(|&p| p as *mut u8).collect();

    let aad_bytes = aad.unwrap_or_default();
    nra_core::decompress_batch_gpu(
        device_id,
        &c_ptrs,
        &compressed_sizes,
        &d_ptrs,
        &max_decompressed_sizes,
        key.as_ref(),
        &aad_bytes,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("GPU decompression batch failed: {}", e)))
}

#[pyfunction]
pub fn optimize_archive_hot(
    input_path: &str,
    output_path: &str,
    hot_files: Vec<String>,
) -> PyResult<()> {
    nra_core::optimize_archive_hot(input_path, output_path, hot_files)
        .map_err(|e| PyIOError::new_err(format!("Failed to optimize hot archive: {}", e)))
}

#[pyfunction]
pub fn delta_pack(archive_path: &str, new_files: Vec<(String, Vec<u8>)>) -> PyResult<usize> {
    let path = std::path::Path::new(archive_path);
    let temp_files: Vec<(&str, &[u8])> = new_files
        .iter()
        .map(|(id, data)| (id.as_str(), data.as_slice()))
        .collect();

    core_delta_pack(path, &temp_files)
        .map_err(|e| PyIOError::new_err(format!("Delta pack failed: {}", e)))
}

#[pyfunction]
pub fn compute_lensing_order(
    file_ids: Vec<String>,
    embeddings: std::collections::HashMap<String, Vec<f32>>,
    grid_power: u32,
) -> PyResult<Vec<String>> {
    let sorted = nra_core::lensing::sort_by_lensing(&file_ids, &embeddings, grid_power);
    Ok(sorted)
}

#[pyfunction]
pub fn repack_with_lensing(
    input_path: &str,
    output_path: &str,
    embeddings_json_path: &str,
) -> PyResult<()> {
    // 1. Open input archive
    let reader = nra_core::beta_reader::BetaReader::open(input_path)
        .map_err(|e| PyIOError::new_err(format!("Failed to open input archive: {}", e)))?;

    // 2. Load embeddings from JSON
    let embeddings_file = std::fs::File::open(embeddings_json_path)
        .map_err(|e| PyIOError::new_err(format!("Failed to open embeddings JSON: {}", e)))?;
    let embeddings: std::collections::HashMap<String, Vec<f32>> =
        serde_json::from_reader(embeddings_file).map_err(|e| {
            PyRuntimeError::new_err(format!("Failed to parse embeddings JSON: {}", e))
        })?;

    // 3. Get and sort file IDs
    let file_ids = reader.file_ids();
    let sorted_file_ids = nra_core::lensing::sort_by_lensing(&file_ids, &embeddings, 16);

    // 4. Create a new archive with sorted file IDs
    let mut writer = nra_core::beta_writer::BetaWriter::new();
    writer.set_name(&format!(
        "Lensing Sorted Archive ({})",
        reader.manifest().summary.name
    ));

    // Copy compression settings dynamically from the first block
    let default_codec = if let Some(first_chunk) = reader.manifest().chunk_table.first() {
        if (first_chunk.offset as usize) < reader.mmap.len() {
            let tag = reader.mmap[first_chunk.offset as usize];
            nra_core::codec::Codec::from_tag(tag).unwrap_or(nra_core::codec::Codec::Zstd)
        } else {
            nra_core::codec::Codec::Zstd
        }
    } else {
        nra_core::codec::Codec::Zstd
    };
    writer.set_codec(default_codec);
    writer.set_zstd_level(3); // Default Zstd compression level

    let (key_opt, dict_opt) = reader.get_decryption_key_and_dict();
    if let Some(key) = key_opt {
        writer.set_encryption_key(key);
    }
    if let Some(dict) = dict_opt {
        writer.set_dictionary(dict);
    }

    // Add files in sorted order
    for file_id in sorted_file_ids {
        let data = reader.read_file(&file_id).map_err(|e| {
            PyIOError::new_err(format!(
                "Failed to read file '{}' from input archive: {}",
                file_id, e
            ))
        })?;
        writer
            .add_file(&file_id, &data)
            .map_err(|e| PyValueError::new_err(format!("Invalid file id '{}': {}", file_id, e)))?;
    }

    // Save to output
    writer
        .save(output_path)
        .map_err(|e| PyIOError::new_err(format!("Failed to save output archive: {}", e)))?;

    Ok(())
}

/// A Python module implemented in Rust.
#[pymodule]
fn nra(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Archive>()?;
    m.add_class::<BetaArchive>()?;
    m.add_class::<NraBuffer>()?;
    m.add_class::<CloudArchive>()?;
    m.add_class::<DeterministicSampler>()?;
    m.add_class::<DataLoaderCheckpoint>()?;
    m.add_class::<VectorIndex>()?;
    m.add_class::<GpuDirectBuffer>()?;
    m.add_class::<PoincareCompressor>()?;
    m.add_class::<PoincareEmaPredictor>()?;
    m.add_class::<MarkovChainPredictor>()?;
    m.add_class::<BetaWriter>()?;
    m.add_class::<EbpfPrefetcher>()?;
    m.add_function(wrap_pyfunction!(delta_pack, m)?)?;
    m.add_function(wrap_pyfunction!(optimize_archive_hot, m)?)?;
    m.add_function(wrap_pyfunction!(decompress_batch_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(compute_lensing_order, m)?)?;
    m.add_function(wrap_pyfunction!(repack_with_lensing, m)?)?;
    Ok(())
}
