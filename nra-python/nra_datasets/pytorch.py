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
from typing import Callable, Optional, Union, Dict, Any, Tuple

import torch
from torch.utils.data import Dataset, IterableDataset, get_worker_info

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
        prefetch_lookahead: int = 16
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
        
        # Read the file list in the main process to establish dataset size
        temp_archive = nra.BetaArchive(self.archive_path)
        self.file_ids = temp_archive.file_ids()
        self._archive = None  # Process-local cache
        self._markov_predictor = None
        self._access_counts = {}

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
            self._archive = nra.BetaArchive(self.archive_path)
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
            active_ratio = max(0.1, min(max_ratio, max_ratio / gamma))
            
        self._active_ratio = active_ratio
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
        
        # Track access counts
        self._access_counts[file_id] = self._access_counts.get(file_id, 0) + 1
        
        # Train and predict transitions using the Markov Chain Predictor
        predictor = self._get_markov_predictor()
        predictor.observe(file_id)
        
        # Speculative prefetching schedule
        if self.prefetch_lookahead > 0:
            predicted_ids = predictor.predict(file_id, self.prefetch_lookahead)
            if not predicted_ids:
                # Fallback to sequential prediction
                total_files = len(self.file_ids)
                predicted_ids = [
                    self.file_ids[(idx + i) % total_files]
                    for i in range(1, 1 + self.prefetch_lookahead)
                ]
            try:
                archive.set_prefetch_schedule(predicted_ids)
            except Exception as e:
                logger.warning(f"Failed to set prefetch schedule: {e}")

        ratio = self._active_ratio
        
        if self.return_tensors and self.transform is None and ratio >= 1.0:
            try:
                raw_buffer = archive.read_file_by_index_buffer(idx)
                data = torch.frombuffer(raw_buffer, dtype=torch.uint8)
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
        if hasattr(self, "_archive") and self._archive is not None:
            try:
                self._archive.release_all_memory()
            except Exception:
                pass

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_archive'] = None
        state['_markov_predictor'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._archive = None
        self._markov_predictor = None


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
        adaptive_relativistic_balance: bool = True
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
        
        # Initialize once to fetch manifest/file list
        temp_archive = nra.CloudArchive(url)
        self.file_ids = temp_archive.file_ids()
        self._archive = None
        self._markov_predictor = None
        self._access_counts = {}

    def _get_archive(self) -> nra.CloudArchive:
        """Process-safe archive accessor (lazy initialization)."""
        if self._archive is None:
            self._archive = nra.CloudArchive(self.url)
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
            active_ratio = max(0.1, min(max_ratio, max_ratio / gamma))
            
        self._active_ratio = active_ratio
        return active_ratio

    def __getitem__(self, idx: int) -> Tuple[str, Any]:
        """
        Retrieve a sample from the cloud archive.
        
        Triggers best-effort background prefetching for upcoming files.
        """
        import time
        archive = self._get_archive()
        file_id = self.file_ids[idx]

        # Track access counts
        self._access_counts[file_id] = self._access_counts.get(file_id, 0) + 1

        # Train and predict transitions using the Markov Chain Predictor
        predictor = self._get_markov_predictor()
        predictor.observe(file_id)

        # 1. Trigger background prefetch for upcoming blocks
        if self.prefetch_lookahead > 0:
            predicted_ids = predictor.predict(file_id, self.prefetch_lookahead)
            if not predicted_ids:
                total_files = len(self.file_ids)
                predicted_ids = [
                    self.file_ids[(idx + i) % total_files]
                    for i in range(1, 1 + self.prefetch_lookahead)
                ]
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
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._archive = None
        self._markov_predictor = None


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
        adaptive_relativistic_balance: bool = True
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
        
        self.is_cloud = source.startswith(("http://", "https://"))
        
        # Read the file list once in the main process to establish dataset size
        if self.is_cloud:
            temp_archive = nra.CloudArchive(source)
        else:
            temp_archive = nra.BetaArchive(source)
            
        self.file_ids = temp_archive.file_ids()
        self._archive = None
        self._sampler = nra.DeterministicSampler(self.seed, len(self.file_ids))
        self._markov_predictor = None
        self._access_counts = {}
        import sys
        self.hardware_layer = self._detect_hardware_layer()
        logger.info(f"NRA Hardware-Aware Cascade (Iterable): Selected layer -> {self.hardware_layer}")

    def set_epoch(self, epoch: int):
        """
        Set the current epoch. Call this at the start of each training epoch
        to ensure different deterministic shuffling permutations.
        """
        self.epoch = epoch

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
                self._archive = nra.CloudArchive(self.source)
            else:
                self._archive = nra.BetaArchive(self.source)
        return self._archive

    def _get_markov_predictor(self) -> nra.MarkovChainPredictor:
        """Get or lazily initialize the Markov Chain Predictor."""
        if getattr(self, "_markov_predictor", None) is None:
            self._markov_predictor = nra.MarkovChainPredictor()
        return self._markov_predictor

    def _update_latency_and_get_ratio(self, dt: float) -> float:
        if not getattr(self, "adaptive_relativistic_balance", True):
            return self.holographic_ratio if self.holographic_ratio is not None else 1.0
            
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
            active_ratio = max(0.1, min(max_ratio, max_ratio / gamma))
            
        self._active_ratio = active_ratio
        return active_ratio

    def __iter__(self):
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
            schedule_ids = [self.file_ids[idx] for idx in indices]
            archive.set_prefetch_schedule(schedule_ids)
        
        predictor = self._get_markov_predictor()
        try:
            for idx in indices:
                import time
                file_id = self.file_ids[idx]
                
                # Track access counts
                self._access_counts[file_id] = self._access_counts.get(file_id, 0) + 1
                
                # Train the Markov Chain Predictor
                predictor.observe(file_id)

                ratio = self._active_ratio
                
                if self.return_tensors and self.transform is None and ratio >= 1.0 and not self.is_cloud:
                    try:
                        raw_buffer = archive.read_file_by_index_buffer(idx)
                        data = torch.frombuffer(raw_buffer, dtype=torch.uint8)
                        yield file_id, data
                        continue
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
                                logger.error(f"Worker {global_rank} failed to read file_id '{file_id}' after {max_retries} retries: {e}")
                                break
                            delay = base_delay * (2 ** retry) + random.uniform(0.05, 0.15)
                            print(f"⚠️ [HTTP 429 Rate Limited] Retrying in {delay:.2f}s... File: {file_id}")
                            time.sleep(delay)
                        else:
                            logger.error(f"Worker {global_rank} failed to read file_id '{file_id}' (idx: {idx}): {e}")
                            break
                if not success:
                    continue
                dt = time.perf_counter() - t0
                self._update_latency_and_get_ratio(dt)

                if self.transform is not None:
                    data = self.transform(_safe_bytes(raw_bytes))
                elif self.return_tensors:
                    data = torch.frombuffer(raw_bytes, dtype=torch.uint8)
                else:
                    data = raw_bytes
                yield file_id, data
        finally:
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
        if hasattr(self, "_archive") and self._archive is not None:
            try:
                if not self.is_cloud:
                    self._archive.release_all_memory()
            except Exception:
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
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._archive = None
        self._sampler = nra.DeterministicSampler(self.seed, len(self.file_ids))
        self._markov_predictor = None
