"""
PyTorch Dataset API for Neural Ready Archive (NRA).

Provides high-performance, process-safe, and distributed-ready PyTorch Dataset
implementations designed to feed training pipelines directly from local or remote
deduplicated NRA archives.
"""

import os
import math
import random
import logging
import warnings
from typing import Callable, Optional, Union, Dict, Any, Tuple, List

import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

# Suppress expected UserWarning from torch.frombuffer on read-only NraBuffer.
# NRA uses read-only zero-copy buffers by design (Rule 48: Zero-Copy Buffer Protocol Proxy).
# The warning is harmless as we never write through the resulting tensor.
warnings.filterwarnings("ignore", message=".*The given buffer is not writable.*", category=UserWarning)

try:
    import nra
    HAS_RUST = True
except ImportError:
    HAS_RUST = False
    from .pure_python_reader import mock_nra_module
    mock_nra_module()
    import nra

logger = logging.getLogger(__name__)

def _safe_bytes(data: Any) -> bytes:
    if isinstance(data, bytes):
        return data
    if hasattr(data, "tobytes"):
        return data.tobytes()
    try:
        return memoryview(data).tobytes()
    except Exception:
        pass
    return bytes(data)

def _apply_lensing_order(file_ids: List[str], lensing_order: Union[List[int], List[str]]) -> List[str]:
    """
    Apply a custom lensing layout order to the file IDs.
    """
    if not lensing_order:
        return file_ids
    
    import numpy as np
    # If it's a list of indices (integers)
    if isinstance(lensing_order[0], (int, np.integer)):
        new_file_ids = []
        for idx in lensing_order:
            if 0 <= idx < len(file_ids):
                new_file_ids.append(file_ids[idx])
        # Append any missing files that were not in lensing_order
        set_new = set(new_file_ids)
        for fid in file_ids:
            if fid not in set_new:
                new_file_ids.append(fid)
        return new_file_ids
    else:
        # It's a list of file ID strings
        lensing_set = set(lensing_order)
        # Find any files that exist in dataset but not in lensing_order, to append them at the end
        missing = [fid for fid in file_ids if fid not in lensing_set]
        # Keep only the ones in lensing_order that are actually in the dataset
        dataset_set = set(file_ids)
        valid_order = [fid for fid in lensing_order if fid in dataset_set]
        return valid_order + missing

def _enable_lensing(file_ids: List[str], embeddings: Union[str, Dict[str, List[float]]], grid_power: int = 16) -> List[str]:
    """
    Compute lensing order from embeddings (either a JSON file path or a dictionary)
    and return the reordered file IDs.
    """
    # If it's a string, treat as path to JSON file
    if isinstance(embeddings, str):
        try:
            import json
            with open(embeddings, 'r') as f:
                emb_dict = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load embeddings JSON in enable_lensing: {e}")
            return file_ids
    elif isinstance(embeddings, dict):
        emb_dict = embeddings
    else:
        raise TypeError("embeddings must be a file path string or a dictionary")
    
    if HAS_RUST and hasattr(nra, 'compute_lensing_order'):
        try:
            sorted_fids = nra.compute_lensing_order(file_ids, emb_dict, grid_power)
            return _apply_lensing_order(file_ids, sorted_fids)
        except Exception as e:
            logger.warning(f"Rust compute_lensing_order failed: {e}, falling back to python Sorter")
            
    # Fallback to python lensing Sorter
    try:
        from .lensing import GravitationalLensingSorter
        sorted_fids = GravitationalLensingSorter.sort_by_lensing(file_ids, emb_dict, order=grid_power)
        return _apply_lensing_order(file_ids, sorted_fids)
    except Exception as e:
        logger.error(f"Failed to compute lensing order via Python GravitationalLensingSorter: {e}")
        return file_ids

class NRAMapDataset(Dataset):
    """
    Map-style PyTorch Dataset for local NRA BETA archives.
    
    Guarantees thread and process safety when used with PyTorch DataLoader
    `num_workers > 0` by deferring the archive file-descriptor opening to
    each worker's process initialization (lazy loading pattern).
    
    Example:
        >>> from nra_datasets.pytorch import NRAMapDataset
        >>> dataset = NRAMapDataset("/path/to/archive.nra", transform=lambda b: decode_img(b))
        >>> loader = DataLoader(dataset, batch_size=32, num_workers=4, shuffle=True)
        >>> for file_id, x in loader:
        ...     train_step(x)
    """
    def __init__(
        self, 
        archive_path: str, 
        transform: Optional[Callable[[bytes], Any]] = None,
        return_tensors: bool = False,
        holographic_ratio: Optional[float] = None,
        adaptive_relativistic_balance: bool = True,
        prefetch_lookahead: int = 16,
        use_gpu_decompress: bool = False,
        use_ebpf: bool = False,
        use_io_uring: bool = False,
        device_id: int = 0,
        decryption_key: Optional[Union[bytes, list]] = None,
        lensing_order: Optional[Union[List[int], List[str]]] = None,
        auto_metamorphic: bool = False,
        hot_cache_dir: Optional[str] = None
    ):
        """
        Initialize the local NRA dataset.
        
        Args:
            archive_path: Path to the local .nra archive.
            transform: Optional callable to transform the raw bytes of each file.
            return_tensors: If True (default), automatically wraps raw bytes in zero-copy torch.Tensors
                            to enable PyTorch Shared Memory IPC across workers.
            holographic_ratio: If provided (0.0 < ratio <= 1.0), reads only a partial holographic slice of the file.
        """
        import sys
        self.archive_path = os.path.abspath(archive_path)
        if not os.path.exists(self.archive_path):
            raise FileNotFoundError(f"NRA archive not found: {self.archive_path}")
            
        self.transform = transform
        self.return_tensors = return_tensors
        self.holographic_ratio = holographic_ratio
        self.adaptive_relativistic_balance = adaptive_relativistic_balance
        self.prefetch_lookahead = prefetch_lookahead
        self._ema_latency = None
        self.hardware_layer = self._detect_hardware_layer()
        logger.info(f"NRA Hardware-Aware Cascade: Selected layer -> {self.hardware_layer}")
        self._active_ratio = holographic_ratio if holographic_ratio is not None else 1.0
        
        self.use_gpu_decompress = use_gpu_decompress
        self.use_ebpf = use_ebpf
        self.use_io_uring = use_io_uring
        self.device_id = device_id
        self._gpu_cached_blocks = set()
        self._ebpf_prefetcher = None
        self._ebpf_fd = -1
        self.decryption_key = decryption_key
        
        self.auto_metamorphic = auto_metamorphic
        self.hot_cache_dir = hot_cache_dir
        self._metamorphic_manager = None
        self._epoch = 1
        import threading
        self._lock = threading.RLock()
        
        # Read the file list in the main process to establish dataset size
        temp_archive = nra.BetaArchive(self.archive_path, use_io_uring=self.use_io_uring)
        self.file_ids = temp_archive.file_ids()
        self._archive = None  # Process-local cache
        self._markov_predictor = None
        self._access_counts = {}

        if lensing_order is not None:
            self.apply_lensing_order(lensing_order)

    def apply_lensing_order(self, lensing_order: Union[List[int], List[str]]):
        """
        Apply a custom lensing layout order to the file IDs.
        """
        self.file_ids = _apply_lensing_order(self.file_ids, lensing_order)

    def enable_lensing(self, embeddings: Union[str, Dict[str, List[float]]], grid_power: int = 16):
        """
        Compute lensing order from embeddings (either a JSON file path or a dictionary)
        and apply it to this dataset.
        """
        self.file_ids = _enable_lensing(self.file_ids, embeddings, grid_power)

    def set_epoch(self, epoch: int):
        """
        Set the current epoch.
        """
        self._epoch = epoch
        self._gpu_cached_blocks.clear()

    def to_threaded_loader(
        self,
        batch_size: int = 1,
        shuffle: bool = False,
        num_workers: int = 0,
        collate_fn: Optional[Callable] = None,
        drop_last: bool = False,
        sampler = None,
        force: bool = False
    ):
        """
        Returns a thread-based NRAThreadedDataLoader if GIL is disabled,
        or falls back to a standard PyTorch DataLoader by default if GIL is enabled.
        """
        from .threaded_loader import NRAThreadedDataLoader, is_gil_disabled
        from torch.utils.data import DataLoader
        if is_gil_disabled() or force:
            return NRAThreadedDataLoader(
                self,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                collate_fn=collate_fn,
                drop_last=drop_last,
                sampler=sampler
            )
        else:
            logger.warning(
                "GIL is active. NRAThreadedDataLoader is experimental and optimized for no-GIL. "
                "Falling back to standard PyTorch DataLoader. Pass force=True to force threading."
            )
            return DataLoader(
                self,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                collate_fn=collate_fn,
                drop_last=drop_last,
                sampler=sampler
            )


    def _detect_hardware_layer(self) -> str:
        import sys
        if not HAS_RUST:
            return "pure_python"
        if torch.cuda.is_available() and sys.platform.startswith("linux"):
            try:
                test_buf = nra.GpuDirectBuffer(4096, 0)
                if test_buf.is_gpu_mapped():
                    return "gds"
            except Exception:
                pass
        if sys.platform == "darwin":
            try:
                test_buf = nra.GpuDirectBuffer(4096, 0)
                if not test_buf.is_gpu_mapped():
                    return "uma"
            except Exception:
                pass
        return "shm_ipc"

    def _get_archive(self) -> nra.BetaArchive:
        """Process-safe archive accessor (lazy initialization)."""
        if self._archive is None:
            self._archive = nra.BetaArchive(self.archive_path, use_io_uring=self.use_io_uring)
            if self.decryption_key is not None:
                key_bytes = list(self.decryption_key)
                if len(key_bytes) != 32:
                    raise ValueError("decryption_key must be exactly 32 bytes")
                self._archive.set_decryption_key(key_bytes)
            if self.auto_metamorphic:
                try:
                    uuid_str = self._archive.uuid()
                    from .metamorphic import MetamorphicManager
                    self._metamorphic_manager = MetamorphicManager(
                        self.archive_path,
                        uuid_str,
                        hot_cache_dir=self.hot_cache_dir,
                    )
                except Exception as e:
                    logger.warning(f"Failed to initialize MetamorphicManager: {e}")
            
            # eBPF Prefetcher setup inside the worker process
            if self.use_ebpf:
                import sys
                if sys.platform.startswith("linux"):
                    try:
                        fd = os.open(self.archive_path, os.O_RDONLY)
                        self._ebpf_fd = fd
                        size = os.path.getsize(self.archive_path)
                        self._ebpf_prefetcher = nra.EbpfPrefetcher()
                        self._ebpf_prefetcher.register_archive(fd, size)
                        
                        def _bpf_callback(event_fd, offset, length):
                            logger.debug(f"eBPF Event: fd={event_fd}, offset={offset}, len={length}")
                            
                        self._ebpf_prefetcher.start_polling(_bpf_callback)
                        logger.info("eBPF Prefetcher initialized and started polling successfully.")
                    except Exception as e:
                        logger.warning(f"Failed to initialize eBPF Prefetcher: {e}. Falling back to standard prefetch.")
                else:
                    try:
                        self._ebpf_prefetcher = nra.EbpfPrefetcher()
                        self._ebpf_prefetcher.register_archive(999, 1024 * 1024)
                        logger.info("eBPF Prefetcher dummy fallback initialized.")
                    except Exception as e:
                        logger.warning(f"Failed to initialize eBPF dummy prefetcher: {e}")
        return self._archive

    def _decompress_blocks_gpu_batch(self, archive, offsets):
        if not offsets:
            return
        
        device = 'cuda' if torch.cuda.is_available() and self.device_id >= 0 else 'cpu'
        key = archive.get_decryption_key()
        max_decomp_size = 8 * 1024 * 1024
        
        comp_ptrs = []
        comp_sizes = []
        decomp_ptrs = []
        decomp_tensors = []
        # Keep references to comp_tensors to prevent GC from freeing underlying memory
        # while raw pointers in comp_ptrs are in use
        comp_tensors = []
        
        for offset in offsets:
            try:
                comp_data, expected_crc, encrypted = archive.get_block_info_and_compressed_data(offset)
                # Convert PyBytes (read-only) to bytearray (writable) to avoid
                # torch.frombuffer UserWarning about non-writable buffers
                comp_data_rw = bytearray(comp_data)
                comp_tensor = torch.frombuffer(comp_data_rw, dtype=torch.uint8)
                decomp_tensor = torch.empty(max_decomp_size, dtype=torch.uint8, device=device)
                
                comp_ptrs.append(comp_tensor.data_ptr())
                comp_sizes.append(len(comp_data_rw))
                decomp_ptrs.append(decomp_tensor.data_ptr())
                decomp_tensors.append(decomp_tensor)
                comp_tensors.append(comp_tensor)
            except Exception as e:
                logger.warning(f"Failed to prepare GPU decompression for block {offset}: {e}")
                
        if not comp_ptrs:
            return
            
        try:
            actual_sizes = nra.decompress_batch_gpu(
                self.device_id,
                comp_ptrs,
                comp_sizes,
                decomp_ptrs,
                [max_decomp_size] * len(comp_ptrs),
                key
            )
            
            for i, offset in enumerate(offsets):
                actual_size = actual_sizes[i]
                decomp_tensor = decomp_tensors[i]
                if device == 'cuda':
                    decomp_bytes = decomp_tensor[:actual_size].cpu().numpy().tobytes()
                else:
                    decomp_bytes = decomp_tensor[:actual_size].numpy().tobytes()
                archive.insert_prefetched_block(offset, decomp_bytes)
                self._gpu_cached_blocks.add(offset)
        except Exception as e:
            logger.warning(f"GPU batch decompression failed: {e}. Falling back to standard CPU decompression on demand.")

    def _get_markov_predictor(self) -> nra.MarkovChainPredictor:
        """Get or lazily initialize the Markov Chain Predictor."""
        if getattr(self, "_markov_predictor", None) is None:
            self._markov_predictor = nra.MarkovChainPredictor()
        return self._markov_predictor

    def __len__(self) -> int:
        return len(self.file_ids)

    def _update_latency_and_get_ratio(self, dt: float) -> float:
        if not getattr(self, "adaptive_relativistic_balance", True):
            return self.holographic_ratio if self.holographic_ratio is not None else 1.0
            
        with self._lock:
            ema = self._ema_latency
            if ema is None:
                ema = dt
            else:
                ema = 0.9 * ema + 0.1 * dt
            self._ema_latency = ema

            # Relativistic Latency Compensation (Lorentz Dilation Factor)
            target_latency = 0.02  # 20ms baseline target
            if ema <= target_latency:
                max_ratio = self.holographic_ratio if self.holographic_ratio is not None else 1.0
                active_ratio = max_ratio
            else:
                # Lorentz dilation factor gamma grows as latency approaches max limit (200ms)
                max_limit = 0.20
                v = min(0.99, (ema - target_latency) / (max_limit - target_latency))
                gamma = 1.0 / math.sqrt(1.0 - v * v)
                max_ratio = self.holographic_ratio if self.holographic_ratio is not None else 1.0
                active_ratio = max(0.3, min(max_ratio, max_ratio / gamma))
                
            self._active_ratio = max(0.3, active_ratio)
            return active_ratio

    def __getitem__(self, idx: int) -> Tuple[str, Any]:
        """
        Retrieve a sample by index.
        
        Args:
            idx: Index of the file to read.
            
        Returns:
            Tuple of (file_id, data), where data is raw bytes, transformed object, or torch.Tensor.
        """
        import time
        archive = self._get_archive()
        file_id = self.file_ids[idx]
        
        # Track access counts and observe transitions thread-safely
        with self._lock:
            self._access_counts[file_id] = self._access_counts.get(file_id, 0) + 1
            predictor = self._get_markov_predictor()
            predictor.observe(file_id)
        
        # Speculative prefetching schedule
        if self.prefetch_lookahead > 0:
            predicted_ids = predictor.predict(file_id, self.prefetch_lookahead)
            # Skip prefetch if Markov has no predictions (e.g. epoch 1).
            # Sequential fallback was removed: at shuffle it guarantees cache
            # thrashing because ids[(idx+i) % total] do not correlate with
            # the actual access order.
            if predicted_ids:
                if self.use_gpu_decompress:
                    try:
                        offsets = archive.next_block_offsets(predicted_ids, 4)
                        uncached_offsets = [off for off in offsets if off not in self._gpu_cached_blocks]
                        if uncached_offsets:
                            self._decompress_blocks_gpu_batch(archive, uncached_offsets)
                    except Exception as e:
                        logger.warning(f"Failed to run GPU prefetch batch: {e}")
                else:
                    try:
                        archive.set_prefetch_schedule(predicted_ids)
                    except Exception as e:
                        logger.warning(f"Failed to set prefetch schedule: {e}")

        # Metamorphic Codec handling (Intercept & Cache)
        if self.auto_metamorphic and self._metamorphic_manager is not None:
            try:
                block_offset = archive.get_file_block_offset(file_id)
                if block_offset is not None:
                    if self._epoch >= 2 and self._metamorphic_manager.is_block_hot(block_offset):
                        block_data = self._metamorphic_manager.read_hot_block(block_offset)
                        if block_data is not None:
                            archive.insert_prefetched_block(block_offset, block_data)
            except Exception as e:
                logger.warning(f"Metamorphic cache prefetch interception failed for {file_id}: {e}")

        # On-demand GPU decompression checks before actual file read
        if self.use_gpu_decompress:
            try:
                block_offset = archive.get_file_block_offset(file_id)
                if block_offset is not None and block_offset not in self._gpu_cached_blocks:
                    self._decompress_blocks_gpu_batch(archive, [block_offset])
            except Exception as e:
                logger.warning(f"Failed to run GPU decompression on demand: {e}")

        ratio = self._active_ratio
        
        if self.return_tensors and self.transform is None and ratio >= 1.0:
            try:
                raw_buffer = archive.read_file_by_index_buffer(idx)
                data = torch.frombuffer(raw_buffer, dtype=torch.uint8)
                
                # Zero-copy successful read: trigger metamorphic caching if epoch == 1
                if self.auto_metamorphic and self._metamorphic_manager is not None and self._epoch == 1:
                    try:
                        block_offset = archive.get_file_block_offset(file_id)
                        if block_offset is not None and not self._metamorphic_manager.is_block_hot(block_offset):
                            block_data = archive.read_block_decompressed(block_offset)
                            self._metamorphic_manager.write_hot_block_async(block_offset, block_data)
                    except Exception as e:
                        pass
                
                return file_id, data
            except Exception as e:
                logger.warning(f"Zero-copy read failed for {file_id}: {e}. Falling back to copy path.")

        t0 = time.perf_counter()
        try:
            if ratio < 1.0:
                raw_bytes = archive.read_file_holographic(file_id, ratio)
            else:
                raw_bytes = archive.read_file(file_id)
        except Exception as e:
            raise KeyError(f"Failed to read file_id '{file_id}' at index {idx} from archive: {e}")
        dt = time.perf_counter() - t0
        self._update_latency_and_get_ratio(dt)

        if self.auto_metamorphic and self._metamorphic_manager is not None and self._epoch == 1:
            try:
                block_offset = archive.get_file_block_offset(file_id)
                if block_offset is not None and not self._metamorphic_manager.is_block_hot(block_offset):
                    block_data = archive.read_block_decompressed(block_offset)
                    self._metamorphic_manager.write_hot_block_async(block_offset, block_data)
            except Exception as e:
                logger.warning(f"Failed to metamorphic cache block at {block_offset} in background: {e}")

        if self.transform is not None:
            data = self.transform(_safe_bytes(raw_bytes))
        elif self.return_tensors:
            data = torch.frombuffer(raw_bytes, dtype=torch.uint8)
        else:
            data = raw_bytes
        return file_id, data

    def save_hot_list(self, path: str, threshold: int = 1):
        """Save hot file list (accessed at least `threshold` times) to a JSON file."""
        import json
        hot_files = [fid for fid, count in self._access_counts.items() if count >= threshold]
        with open(path, "w") as f:
            json.dump(hot_files, f)

    def create_hot_archive(self, output_path: str, threshold: int = 1):
        """Optimize and create a hot archive (.nra.hot) based on access counts."""
        import nra
        hot_files = [fid for fid, count in self._access_counts.items() if count >= threshold]
        nra.optimize_archive_hot(self.archive_path, output_path, hot_files)

    def get_curriculum_sorter(self) -> Any:
        """
        Create and return a curriculum sorter (NRACurriculumSorter) for this dataset
        to easily track losses and reorder dataset samples.
        """
        from .curriculum import NRACurriculumSorter
        return NRACurriculumSorter(self)

    def __del__(self):
        if hasattr(self, '_metamorphic_manager') and self._metamorphic_manager is not None:
            try:
                self._metamorphic_manager.shutdown()
            except Exception:
                pass
        if hasattr(self, "_archive") and self._archive is not None:
            try:
                self._archive.release_all_memory()
            except Exception:
                pass
        # Close leaked eBPF file descriptor
        if hasattr(self, "_ebpf_fd") and self._ebpf_fd >= 0:
            try:
                os.close(self._ebpf_fd)
            except OSError:
                pass

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_archive'] = None
        state['_markov_predictor'] = None
        state['_ebpf_prefetcher'] = None
        state['_ebpf_fd'] = -1
        state['_gpu_cached_blocks'] = set()
        state['_metamorphic_manager'] = None
        state['_lock'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._archive = None
        self._markov_predictor = None
        self._ebpf_prefetcher = None
        self._ebpf_fd = -1
        self._gpu_cached_blocks = set()
        self._metamorphic_manager = None
        import threading
        self._lock = threading.RLock()


class NRACloudDataset(Dataset):
    """
    Map-style PyTorch Dataset for remote Cloud Streaming NRA archives.
    
    Streams chunks on-demand over HTTP/S3 range requests. Implements background
    prefetching to double-buffer network transfers: while the GPU processes
    batch N, the CPU/Tokio worker pool pre-downloads blocks for batch N+1.
    
    Example:
        >>> from nra_datasets.pytorch import NRACloudDataset
        >>> dataset = NRACloudDataset("https://my-bucket.s3.amazonaws.com/dataset.nra")
        >>> loader = DataLoader(dataset, batch_size=32, num_workers=4)
        >>> for file_id, x in loader:
        ...     train_step(x)
    """
    def __init__(
        self, 
        url: str, 
        transform: Optional[Callable[[bytes], Any]] = None,
        prefetch_lookahead: int = 16,
        return_tensors: bool = False,
        holographic_ratio: Optional[float] = None,
        adaptive_relativistic_balance: bool = True,
        lensing_order: Optional[Union[List[int], List[str]]] = None
    ):
        """
        Initialize the Cloud NRA dataset.
        
        Args:
            url: HTTP/S3 URL of the remote .nra archive.
            transform: Optional callable to transform raw bytes.
            prefetch_lookahead: Number of files to look ahead for background prefetching.
                                Set to 0 to disable prefetching.
            return_tensors: If True (default), automatically wraps raw bytes in zero-copy torch.Tensors
                            to enable PyTorch Shared Memory IPC across workers.
            holographic_ratio: If provided (0.0 < ratio <= 1.0), reads only a partial holographic slice of the file.
        """
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"NRACloudDataset requires an HTTP/HTTPS URL, got: {url}")
            
        self.url = url
        self.transform = transform
        self.return_tensors = return_tensors
        self.holographic_ratio = holographic_ratio
        self.adaptive_relativistic_balance = adaptive_relativistic_balance
        self._ema_latency = None
        self._active_ratio = holographic_ratio if holographic_ratio is not None else 1.0
        
        env_prefetch = os.environ.get("NRA_PREFETCH_DEPTH")
        if env_prefetch is not None:
            try:
                prefetch_lookahead = int(env_prefetch)
            except ValueError:
                pass
        self.prefetch_lookahead = prefetch_lookahead
        
        # Calculate dynamic RAM cache size for cloud archives
        self.max_cache_blocks = None
        try:
            import psutil
            available_ram_mb = psutil.virtual_memory().available / (1024 * 1024)
            suggested_blocks = int((available_ram_mb * 0.15) / 4.0)
            self.max_cache_blocks = max(64, min(512, suggested_blocks))
        except Exception:
            pass

        # Initialize once to fetch manifest/file list
        temp_archive = nra.CloudArchive(url, self.max_cache_blocks)
        self.file_ids = temp_archive.file_ids()
        self._archive = None
        self._markov_predictor = None
        self._access_counts = {}
        import threading
        self._lock = threading.RLock()

        if lensing_order is not None:
            self.apply_lensing_order(lensing_order)

    def apply_lensing_order(self, lensing_order: Union[List[int], List[str]]):
        """
        Apply a custom lensing layout order to the file IDs.
        """
        self.file_ids = _apply_lensing_order(self.file_ids, lensing_order)

    def enable_lensing(self, embeddings: Union[str, Dict[str, List[float]]], grid_power: int = 16):
        """
        Compute lensing order from embeddings (either a JSON file path or a dictionary)
        and apply it to this dataset.
        """
        self.file_ids = _enable_lensing(self.file_ids, embeddings, grid_power)

    def _get_archive(self) -> nra.CloudArchive:
        """Process-safe archive accessor (lazy initialization)."""
        if self._archive is None:
            self._archive = nra.CloudArchive(self.url, self.max_cache_blocks)
        return self._archive

    def _get_markov_predictor(self) -> nra.MarkovChainPredictor:
        """Get or lazily initialize the Markov Chain Predictor."""
        if getattr(self, "_markov_predictor", None) is None:
            self._markov_predictor = nra.MarkovChainPredictor()
        return self._markov_predictor

    def __len__(self) -> int:
        return len(self.file_ids)

    def _update_latency_and_get_ratio(self, dt: float) -> float:
        if not getattr(self, "adaptive_relativistic_balance", True):
            return self.holographic_ratio if self.holographic_ratio is not None else 1.0

        with self._lock:
            ema = self._ema_latency
            if ema is None:
                ema = dt
            else:
                ema = 0.9 * ema + 0.1 * dt
            self._ema_latency = ema

            # Relativistic Latency Compensation (Lorentz Dilation Factor)
            target_latency = 0.02  # 20ms baseline target
            if ema <= target_latency:
                max_ratio = self.holographic_ratio if self.holographic_ratio is not None else 1.0
                active_ratio = max_ratio
            else:
                max_limit = 0.20
                v = min(0.99, (ema - target_latency) / (max_limit - target_latency))
                gamma = 1.0 / math.sqrt(1.0 - v * v)
                max_ratio = self.holographic_ratio if self.holographic_ratio is not None else 1.0
                active_ratio = max(0.3, min(max_ratio, max_ratio / gamma))

            self._active_ratio = max(0.3, active_ratio)
            return active_ratio

    def __getitem__(self, idx: int) -> Tuple[str, Any]:
        """
        Retrieve a sample from the cloud archive.
        
        Triggers best-effort background prefetching for upcoming files.
        """
        import time
        archive = self._get_archive()
        file_id = self.file_ids[idx]

        # Track access counts and observe transitions thread-safely
        with self._lock:
            self._access_counts[file_id] = self._access_counts.get(file_id, 0) + 1
            predictor = self._get_markov_predictor()
            predictor.observe(file_id)

        # 1. Trigger background prefetch for upcoming blocks
        if self.prefetch_lookahead > 0:
            predicted_ids = predictor.predict(file_id, self.prefetch_lookahead)
            # Skip prefetch if Markov has no predictions (e.g. epoch 1).
            # Sequential fallback was removed: at shuffle it guarantees cache
            # thrashing because ids[(idx+i) % total] do not correlate with
            # the actual access order.
            if predicted_ids:
                # Convert upcoming ids to block offsets and trigger async prefetch
                offsets = archive.next_block_offsets(predicted_ids, max_blocks=4)
                if offsets:
                    archive.prefetch_blocks(offsets)

        # 2. Fetch target file (may hit cache or perform HTTP Range request)
        ratio = self._active_ratio
        t0 = time.perf_counter()
        max_retries = 5
        base_delay = 0.1
        raw_bytes = None
        for retry in range(max_retries):
            try:
                if ratio < 1.0:
                    raw_bytes = archive.read_file_holographic(file_id, ratio)
                else:
                    raw_bytes = archive.read_file(file_id)
                break  # Success!
            except Exception as e:
                err_msg = str(e)
                if "429" in err_msg or "Too Many Requests" in err_msg:
                    if retry == max_retries - 1:
                        raise KeyError(f"Failed to read cloud file '{file_id}' at index {idx} after {max_retries} retries: {e}")
                    delay = base_delay * (2 ** retry) + random.uniform(0.05, 0.15)
                    print(f"⚠️ [HTTP 429 Rate Limited] Retrying in {delay:.2f}s... File: {file_id}")
                    time.sleep(delay)
                else:
                    raise KeyError(f"Failed to read cloud file '{file_id}' at index {idx}: {e}")
        dt = time.perf_counter() - t0
        self._update_latency_and_get_ratio(dt)

        if self.transform is not None:
            data = self.transform(_safe_bytes(raw_bytes))
        elif self.return_tensors:
            data = torch.frombuffer(raw_bytes, dtype=torch.uint8)
        else:
            data = raw_bytes
        return file_id, data

    def save_hot_list(self, path: str, threshold: int = 1):
        """Save hot file list (accessed at least `threshold` times) to a JSON file."""
        import json
        hot_files = [fid for fid, count in self._access_counts.items() if count >= threshold]
        with open(path, "w") as f:
            json.dump(hot_files, f)

    def create_hot_archive(self, output_path: str, threshold: int = 1):
        """Optimize and create a hot archive (.nra.hot) based on access counts. Note: target must be local."""
        import nra
        hot_files = [fid for fid, count in self._access_counts.items() if count >= threshold]
        # In a cloud context, the source path is a URL, but we need a local file for the Rust API.
        # Since this method requires a local source path, we raise an error if self.archive_path is not present.
        local_src = getattr(self, "archive_path", None)
        if not local_src:
            raise ValueError("create_hot_archive requires a local source archive path.")
        nra.optimize_archive_hot(local_src, output_path, hot_files)

    def get_curriculum_sorter(self) -> Any:
        """
        Create and return a curriculum sorter (NRACurriculumSorter) for this dataset
        to easily track losses and reorder dataset samples.
        """
        from .curriculum import NRACurriculumSorter
        return NRACurriculumSorter(self)

    def metrics(self) -> Dict[str, Any]:
        """Get the current snapshot of cloud streaming metrics (cache hits, misses, etc.)."""
        archive = self._get_archive()
        return archive.metrics()

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_archive'] = None
        state['_markov_predictor'] = None
        state['_lock'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._archive = None
        self._markov_predictor = None
        import threading
        self._lock = threading.RLock()


class NRAIterableDataset(IterableDataset):
    """
    High-performance distributed-ready IterableDataset for NRA archives.
    
    Supports both local files and cloud URLs. Guarantees deterministic elastic
    sharding across arbitrary numbers of PyTorch DataLoader workers and
    distributed training ranks (DDP) using `DeterministicSampler`.
    
    Integrates block-window shuffling (`ShuffleMode::BlockWindow`) to maintain
    cloud-streaming cache locality while ensuring SGD convergence.
    
    Example:
        >>> from nra_datasets.pytorch import NRAIterableDataset
        >>> dataset = NRAIterableDataset(
        ...     "https://my-bucket.s3.amazonaws.com/dataset.nra",
        ...     shuffle_mode="block_window",
        ...     window_size=8,
        ...     files_per_block=50
        ... )
        >>> loader = DataLoader(dataset, batch_size=32, num_workers=4)
        >>> for epoch in range(10):
        ...     dataset.set_epoch(epoch)
        ...     for file_id, x in loader:
        ...         train_step(x)
    """
    def __init__(
        self,
        source: str,
        epoch: int = 0,
        seed: int = 42,
        shuffle_mode: Optional[str] = "global",
        window_size: int = 8,
        files_per_block: int = 50,
        transform: Optional[Callable[[bytes], Any]] = None,
        prefetch_lookahead: int = 16,
        return_tensors: bool = False,
        holographic_ratio: Optional[float] = None,
        adaptive_relativistic_balance: bool = True,
        use_gpu_decompress: bool = False,
        use_ebpf: bool = False,
        use_io_uring: bool = False,
        device_id: int = 0,
        decryption_key: Optional[Union[bytes, list]] = None,
        lensing_order: Optional[Union[List[int], List[str]]] = None,
        auto_metamorphic: bool = False,
        hot_cache_dir: Optional[str] = None
    ):
        """
        Initialize the Iterable NRA dataset.
        
        Args:
            source: Local filepath or HTTP URL to the .nra archive.
            epoch: Initial training epoch (influences sampler permutation).
            seed: Base random seed for shuffling.
            shuffle_mode: One of "global", "block_window", or None.
            window_size: Size of block window for sliding window shuffle.
            files_per_block: Logical block size (in files) for block_window.
            transform: Optional callable to transform raw bytes.
            prefetch_lookahead: Lookahead distance for cloud prefetch.
        """
        self.source = source
        self.epoch = epoch
        self.seed = seed
        self.holographic_ratio = holographic_ratio
        self.adaptive_relativistic_balance = adaptive_relativistic_balance
        self._ema_latency = None
        self._active_ratio = holographic_ratio if holographic_ratio is not None else 1.0
        
        self.use_gpu_decompress = use_gpu_decompress
        self.use_ebpf = use_ebpf
        self.use_io_uring = use_io_uring
        self.device_id = device_id
        self._gpu_cached_blocks = set()
        self._ebpf_prefetcher = None
        self._ebpf_fd = -1
        self.decryption_key = decryption_key
        
        self.auto_metamorphic = auto_metamorphic
        self.hot_cache_dir = hot_cache_dir
        self._metamorphic_manager = None
        import threading
        self._lock = threading.RLock()
        
        self.is_cloud = source.startswith(("http://", "https://"))

        # Enforce block_window shuffle mode for cloud archives to avoid Cache Thrashing
        if self.is_cloud and shuffle_mode == "global":
            logger.warning(
                "shuffle_mode='global' on a remote cloud archive is highly inefficient "
                "due to Cache Thrashing. Switching default to 'block_window' with window_size=8."
            )
            shuffle_mode = "block_window"
        
        if shuffle_mode not in ("global", "block_window", None):
            raise ValueError(f"Invalid shuffle_mode: {shuffle_mode}. Choose from 'global', 'block_window', or None.")
        self.shuffle_mode = shuffle_mode
        self.window_size = window_size
        self.files_per_block = files_per_block
        self.transform = transform
        
        env_prefetch = os.environ.get("NRA_PREFETCH_DEPTH")
        if env_prefetch is not None:
            try:
                prefetch_lookahead = int(env_prefetch)
            except ValueError:
                pass
        self.prefetch_lookahead = prefetch_lookahead
        self.return_tensors = return_tensors
        
        # Calculate dynamic RAM cache size for cloud archives
        self.max_cache_blocks = None
        if self.is_cloud:
            try:
                import psutil
                available_ram_mb = psutil.virtual_memory().available / (1024 * 1024)
                suggested_blocks = int((available_ram_mb * 0.15) / 4.0)
                self.max_cache_blocks = max(64, min(512, suggested_blocks))
                logger.info(f"Dynamically set max_cache_blocks = {self.max_cache_blocks} (RAM-bound)")
            except Exception:
                pass

        # Read the file list once in the main process to establish dataset size
        if self.is_cloud:
            temp_archive = nra.CloudArchive(source, self.max_cache_blocks)
        else:
            temp_archive = nra.BetaArchive(source, use_io_uring=self.use_io_uring)
            
        self.file_ids = temp_archive.file_ids()
        self._archive = None
        self._sampler = nra.DeterministicSampler(self.seed, len(self.file_ids))
        self._markov_predictor = None
        self._access_counts = {}
        import sys
        self.hardware_layer = self._detect_hardware_layer()
        logger.info(f"NRA Hardware-Aware Cascade (Iterable): Selected layer -> {self.hardware_layer}")

        if lensing_order is not None:
            self.apply_lensing_order(lensing_order)

    def apply_lensing_order(self, lensing_order: Union[List[int], List[str]]):
        """
        Apply a custom lensing layout order to the file IDs.
        """
        self.file_ids = _apply_lensing_order(self.file_ids, lensing_order)
        # Re-initialize deterministic sampler with the new length (or just keep it if same)
        self._sampler = nra.DeterministicSampler(self.seed, len(self.file_ids))

    def enable_lensing(self, embeddings: Union[str, Dict[str, List[float]]], grid_power: int = 16):
        """
        Compute lensing order from embeddings (either a JSON file path or a dictionary)
        and apply it to this dataset.
        """
        self.file_ids = _enable_lensing(self.file_ids, embeddings, grid_power)
        # Re-initialize deterministic sampler
        self._sampler = nra.DeterministicSampler(self.seed, len(self.file_ids))

    def set_epoch(self, epoch: int):
        """
        Set the current epoch. Call this at the start of each training epoch
        to ensure different deterministic shuffling permutations.
        """
        self.epoch = epoch
        self._gpu_cached_blocks.clear()

    def to_threaded_loader(
        self,
        batch_size: int = 1,
        shuffle: bool = False,
        num_workers: int = 0,
        collate_fn: Optional[Callable] = None,
        drop_last: bool = False,
        sampler = None,
        force: bool = False
    ):
        """
        Returns a thread-based NRAThreadedDataLoader if GIL is disabled,
        or falls back to a standard PyTorch DataLoader by default if GIL is enabled.
        """
        from .threaded_loader import NRAThreadedDataLoader, is_gil_disabled
        from torch.utils.data import DataLoader
        if is_gil_disabled() or force:
            return NRAThreadedDataLoader(
                self,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=num_workers,
                collate_fn=collate_fn,
                drop_last=drop_last,
                sampler=sampler
            )
        else:
            logger.warning(
                "GIL is active. NRAThreadedDataLoader is experimental and optimized for no-GIL. "
                "Falling back to standard PyTorch DataLoader. Pass force=True to force threading."
            )
            return DataLoader(
                self,
                batch_size=batch_size,
                num_workers=num_workers,
                collate_fn=collate_fn,
                drop_last=drop_last
            )

    def _detect_hardware_layer(self) -> str:
        import sys
        if not HAS_RUST:
            return "pure_python"
        if torch.cuda.is_available() and sys.platform.startswith("linux"):
            try:
                test_buf = nra.GpuDirectBuffer(4096, 0)
                if test_buf.is_gpu_mapped():
                    return "gds"
            except Exception:
                pass
        if sys.platform == "darwin":
            try:
                test_buf = nra.GpuDirectBuffer(4096, 0)
                if not test_buf.is_gpu_mapped():
                    return "uma"
            except Exception:
                pass
        return "shm_ipc"

    def _get_archive(self) -> Union[nra.BetaArchive, nra.CloudArchive]:
        """Lazy worker-safe initialization."""
        if self._archive is None:
            if self.is_cloud:
                self._archive = nra.CloudArchive(self.source, self.max_cache_blocks)
            else:
                self._archive = nra.BetaArchive(self.source, use_io_uring=self.use_io_uring)
                if self.decryption_key is not None:
                    key_bytes = list(self.decryption_key)
                    if len(key_bytes) != 32:
                        raise ValueError("decryption_key must be exactly 32 bytes")
                    self._archive.set_decryption_key(key_bytes)
                if self.auto_metamorphic:
                    try:
                        uuid_str = self._archive.uuid()
                        from .metamorphic import MetamorphicManager
                        self._metamorphic_manager = MetamorphicManager(
                            self.source,
                            uuid_str,
                            hot_cache_dir=self.hot_cache_dir,
                        )
                    except Exception as e:
                        logger.warning(f"Failed to initialize MetamorphicManager: {e}")
                
                # eBPF Prefetcher setup inside the worker process
                if self.use_ebpf:
                    import sys
                    if sys.platform.startswith("linux"):
                        try:
                            fd = os.open(self.source, os.O_RDONLY)
                            self._ebpf_fd = fd
                            size = os.path.getsize(self.source)
                            self._ebpf_prefetcher = nra.EbpfPrefetcher()
                            self._ebpf_prefetcher.register_archive(fd, size)
                            
                            def _bpf_callback(event_fd, offset, length):
                                logger.debug(f"eBPF Event (Iterable): fd={event_fd}, offset={offset}, len={length}")
                                
                            self._ebpf_prefetcher.start_polling(_bpf_callback)
                            logger.info("eBPF Prefetcher initialized and started polling successfully.")
                        except Exception as e:
                            logger.warning(f"Failed to initialize eBPF Prefetcher: {e}. Falling back.")
                    else:
                        try:
                            self._ebpf_prefetcher = nra.EbpfPrefetcher()
                            self._ebpf_prefetcher.register_archive(999, 1024 * 1024)
                            logger.info("eBPF Prefetcher dummy fallback initialized.")
                        except Exception as e:
                            logger.warning(f"Failed to initialize eBPF dummy prefetcher: {e}")
        return self._archive

    def _decompress_blocks_gpu_batch(self, archive, offsets):
        if not offsets:
            return
        
        device = 'cuda' if torch.cuda.is_available() and self.device_id >= 0 else 'cpu'
        key = archive.get_decryption_key()
        max_decomp_size = 8 * 1024 * 1024
        
        comp_ptrs = []
        comp_sizes = []
        decomp_ptrs = []
        decomp_tensors = []
        # Keep references to comp_tensors to prevent GC from freeing underlying memory
        comp_tensors = []
        
        for offset in offsets:
            try:
                comp_data, expected_crc, encrypted = archive.get_block_info_and_compressed_data(offset)
                # Convert PyBytes (read-only) to bytearray (writable) to avoid
                # torch.frombuffer UserWarning about non-writable buffers
                comp_data_rw = bytearray(comp_data)
                comp_tensor = torch.frombuffer(comp_data_rw, dtype=torch.uint8)
                decomp_tensor = torch.empty(max_decomp_size, dtype=torch.uint8, device=device)
                
                comp_ptrs.append(comp_tensor.data_ptr())
                comp_sizes.append(len(comp_data_rw))
                decomp_ptrs.append(decomp_tensor.data_ptr())
                decomp_tensors.append(decomp_tensor)
                comp_tensors.append(comp_tensor)
            except Exception as e:
                logger.warning(f"Failed to prepare GPU decompression for block {offset}: {e}")
                
        if not comp_ptrs:
            return
            
        try:
            actual_sizes = nra.decompress_batch_gpu(
                self.device_id,
                comp_ptrs,
                comp_sizes,
                decomp_ptrs,
                [max_decomp_size] * len(comp_ptrs),
                key
            )
            
            for i, offset in enumerate(offsets):
                actual_size = actual_sizes[i]
                decomp_tensor = decomp_tensors[i]
                if device == 'cuda':
                    decomp_bytes = decomp_tensor[:actual_size].cpu().numpy().tobytes()
                else:
                    decomp_bytes = decomp_tensor[:actual_size].numpy().tobytes()
                archive.insert_prefetched_block(offset, decomp_bytes)
                self._gpu_cached_blocks.add(offset)
        except Exception as e:
            logger.warning(f"GPU batch decompression failed: {e}. Falling back to standard CPU decompression on demand.")

    def _get_markov_predictor(self) -> nra.MarkovChainPredictor:
        """Get or lazily initialize the Markov Chain Predictor."""
        if getattr(self, "_markov_predictor", None) is None:
            self._markov_predictor = nra.MarkovChainPredictor()
        return self._markov_predictor

    def _update_latency_and_get_ratio(self, dt: float) -> float:
        if not getattr(self, "adaptive_relativistic_balance", True):
            return self.holographic_ratio if self.holographic_ratio is not None else 1.0
            
        with self._lock:
            ema = self._ema_latency
            if ema is None:
                ema = dt
            else:
                ema = 0.9 * ema + 0.1 * dt
            self._ema_latency = ema

            # Relativistic Latency Compensation (Lorentz Dilation Factor)
            target_latency = 0.02  # 20ms baseline target
            if ema <= target_latency:
                max_ratio = self.holographic_ratio if self.holographic_ratio is not None else 1.0
                active_ratio = max_ratio
            else:
                max_limit = 0.20
                v = min(0.99, (ema - target_latency) / (max_limit - target_latency))
                gamma = 1.0 / math.sqrt(1.0 - v * v)
                max_ratio = self.holographic_ratio if self.holographic_ratio is not None else 1.0
                active_ratio = max(0.3, min(max_ratio, max_ratio / gamma))
                
            self._active_ratio = max(0.3, active_ratio)
            return active_ratio

    def _read_element(self, idx: int) -> Tuple[str, Any]:
        if self.is_cloud:
            with self._lock:
                return self._read_element_impl(idx)
        else:
            return self._read_element_impl(idx)

    def _read_element_impl(self, idx: int) -> Tuple[str, Any]:
        import time
        import random
        archive = self._get_archive()
        file_id = self.file_ids[idx]
        
        # Track access counts and train Markov Chain Predictor thread-safely
        with self._lock:
            self._access_counts[file_id] = self._access_counts.get(file_id, 0) + 1
            predictor = self._get_markov_predictor()
            predictor.observe(file_id)

        # GPU On-demand Decompression
        if self.use_gpu_decompress and not self.is_cloud:
            try:
                block_offset = archive.get_file_block_offset(file_id)
                if block_offset is not None and block_offset not in self._gpu_cached_blocks:
                    self._decompress_blocks_gpu_batch(archive, [block_offset])
            except Exception as e:
                logger.warning(f"Failed to run GPU decompression on demand: {e}")

        # Metamorphic Codec handling (Intercept & Cache)
        if self.auto_metamorphic and self._metamorphic_manager is not None:
            try:
                block_offset = archive.get_file_block_offset(file_id)
                if block_offset is not None:
                    if self.epoch >= 2 and self._metamorphic_manager.is_block_hot(block_offset):
                        block_data = self._metamorphic_manager.read_hot_block(block_offset)
                        if block_data is not None:
                            archive.insert_prefetched_block(block_offset, block_data)
            except Exception as e:
                logger.warning(f"Metamorphic cache prefetch interception failed for {file_id}: {e}")

        ratio = self._active_ratio
        
        if self.return_tensors and self.transform is None and ratio >= 1.0 and not self.is_cloud:
            try:
                raw_buffer = archive.read_file_by_index_buffer(idx)
                data = torch.frombuffer(raw_buffer, dtype=torch.uint8)
                
                # Zero-copy successful read: trigger metamorphic caching if epoch == 1
                if self.auto_metamorphic and self._metamorphic_manager is not None and self.epoch == 1:
                    try:
                        block_offset = archive.get_file_block_offset(file_id)
                        if block_offset is not None and not self._metamorphic_manager.is_block_hot(block_offset):
                            block_data = archive.read_block_decompressed(block_offset)
                            self._metamorphic_manager.write_hot_block_async(block_offset, block_data)
                    except Exception as e:
                        pass
                
                return file_id, data
            except Exception as e:
                pass

        t0 = time.perf_counter()
        max_retries = 5
        base_delay = 0.1
        raw_bytes = None
        success = False
        for retry in range(max_retries):
            try:
                if ratio < 1.0:
                    raw_bytes = archive.read_file_holographic(file_id, ratio)
                else:
                    raw_bytes = archive.read_file(file_id)
                success = True
                break  # Success!
            except Exception as e:
                err_msg = str(e)
                if "429" in err_msg or "Too Many Requests" in err_msg:
                    if retry == max_retries - 1:
                        logger.error(f"Failed to read file_id '{file_id}' after {max_retries} retries: {e}")
                        break
                    delay = base_delay * (2 ** retry) + random.uniform(0.05, 0.15)
                    time.sleep(delay)
                else:
                    logger.error(f"Failed to read file_id '{file_id}' (idx: {idx}): {e}")
                    break
        if not success:
            raise KeyError(f"Failed to read file_id '{file_id}' (idx: {idx})")
        dt = time.perf_counter() - t0
        self._update_latency_and_get_ratio(dt)

        # Trigger metamorphic caching if epoch == 1
        if self.auto_metamorphic and self._metamorphic_manager is not None and self.epoch == 1:
            try:
                block_offset = archive.get_file_block_offset(file_id)
                if block_offset is not None and not self._metamorphic_manager.is_block_hot(block_offset):
                    block_data = archive.read_block_decompressed(block_offset)
                    self._metamorphic_manager.write_hot_block_async(block_offset, block_data)
            except Exception as e:
                logger.warning(f"Failed to metamorphic cache block at {block_offset} in background: {e}")

        if self.transform is not None:
            data = self.transform(_safe_bytes(raw_bytes))
        elif self.return_tensors:
            data = torch.frombuffer(raw_bytes, dtype=torch.uint8)
        else:
            data = raw_bytes
        return file_id, data

    def __iter__(self):
        self._gpu_cached_blocks.clear()
        # 1. Determine Distributed rank/world_size
        rank = 0
        world_size = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            world_size = torch.distributed.get_world_size()

        # 2. Determine DataLoader worker_id/num_workers
        worker_info = get_worker_info()
        worker_id = 0
        num_workers = 1
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        # Calculate global worker coordinates
        global_rank = rank * num_workers + worker_id
        global_world_size = world_size * num_workers

        # 3. Generate deterministic shard indices
        if self.shuffle_mode == "global":
            indices = self._sampler.shard(self.epoch, global_rank, global_world_size)
        elif self.shuffle_mode == "block_window":
            indices = self._sampler.shard_block_window(
                self.epoch, 
                global_rank, 
                global_world_size, 
                self.window_size, 
                self.files_per_block
            )
        else:
            # No shuffle: sequential scan but still sharded between workers
            all_indices = list(range(len(self.file_ids)))
            indices = all_indices[global_rank::global_world_size]

        # 4. Stream samples
        archive = self._get_archive()
        if self.prefetch_lookahead > 0:
            if self.use_gpu_decompress and not self.is_cloud:
                pass
            else:
                schedule_ids = [self.file_ids[idx] for idx in indices]
                archive.set_prefetch_schedule(schedule_ids)
        
        try:
            for loop_idx, idx in enumerate(indices):
                # GPU Prefetch Batch
                if self.use_gpu_decompress and not self.is_cloud and self.prefetch_lookahead > 0:
                    try:
                        predicted_indices = indices[loop_idx + 1 : loop_idx + 1 + self.prefetch_lookahead]
                        predicted_ids = [self.file_ids[p_idx] for p_idx in predicted_indices]
                        if predicted_ids:
                            offsets = archive.next_block_offsets(predicted_ids, 4)
                            uncached_offsets = [off for off in offsets if off not in self._gpu_cached_blocks]
                            if uncached_offsets:
                                self._decompress_blocks_gpu_batch(archive, uncached_offsets)
                    except Exception as e:
                        logger.warning(f"Failed to run GPU prefetch batch: {e}")
                
                yield self._read_element(idx)
        finally:
            # Stop eBPF prefetcher and close its file descriptor to prevent resource leaks
            if hasattr(self, '_ebpf_prefetcher') and self._ebpf_prefetcher is not None:
                try:
                    self._ebpf_prefetcher.stop()
                except Exception:
                    pass
            if hasattr(self, '_ebpf_fd') and self._ebpf_fd >= 0:
                try:
                    os.close(self._ebpf_fd)
                    self._ebpf_fd = -1
                except OSError:
                    pass
            try:
                if self._archive is not None and not self.is_cloud:
                    self._archive.release_all_memory()
            except Exception:
                pass

    def save_hot_list(self, path: str, threshold: int = 1):
        """Save hot file list (accessed at least `threshold` times) to a JSON file."""
        import json
        hot_files = [fid for fid, count in self._access_counts.items() if count >= threshold]
        with open(path, "w") as f:
            json.dump(hot_files, f)

    def create_hot_archive(self, output_path: str, threshold: int = 1):
        """Optimize and create a hot archive (.nra.hot) based on access counts. Note: target must be local."""
        import nra
        hot_files = [fid for fid, count in self._access_counts.items() if count >= threshold]
        if self.is_cloud:
            raise ValueError("create_hot_archive requires a local source archive path.")
        nra.optimize_archive_hot(self.source, output_path, hot_files)

    def __del__(self):
        if hasattr(self, "_metamorphic_manager") and self._metamorphic_manager is not None:
            try:
                self._metamorphic_manager.shutdown()
            except Exception:
                pass
        if hasattr(self, "_archive") and self._archive is not None:
            try:
                if not self.is_cloud:
                    self._archive.release_all_memory()
            except Exception:
                pass
        # Close leaked eBPF file descriptor
        if hasattr(self, "_ebpf_fd") and self._ebpf_fd >= 0:
            try:
                os.close(self._ebpf_fd)
            except OSError:
                pass

    def metrics(self) -> Dict[str, Any]:
        """Get the current snapshot of cloud streaming metrics (only applicable to Cloud sources)."""
        if not self.is_cloud:
            return {}
        archive = self._get_archive()
        return archive.metrics()

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_archive'] = None
        state['_sampler'] = None
        state['_markov_predictor'] = None
        state['_ebpf_prefetcher'] = None
        state['_ebpf_fd'] = -1
        state['_gpu_cached_blocks'] = set()
        state['_metamorphic_manager'] = None
        state['_lock'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._archive = None
        self._sampler = nra.DeterministicSampler(self.seed, len(self.file_ids))
        self._markov_predictor = None
        self._ebpf_prefetcher = None
        self._ebpf_fd = -1
        self._gpu_cached_blocks = set()
        self._metamorphic_manager = None
        import threading
        self._lock = threading.RLock()
