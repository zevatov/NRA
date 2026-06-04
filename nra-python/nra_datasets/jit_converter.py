import os
import sys
import hashlib
import threading
import time
import pickle
import warnings
from typing import Union, Callable, Optional, Any, Tuple
import torch
from torch.utils.data import Dataset, IterableDataset

# Dynamic import of nra or fallback
try:
    import nra
except ImportError:
    from .pure_python_reader import mock_nra_module
    mock_nra_module()
    import nra

# Import our PyTorch datasets
from .pytorch import NRAMapDataset, NRAIterableDataset

class FolderDataset(Dataset):
    """Simple wrapper to scan a local folder and serve it as a MapDataset of raw bytes."""
    def __init__(self, folder_path: str):
        self.folder_path = os.path.abspath(folder_path)
        self.file_paths = []
        for root, _, files in os.walk(self.folder_path):
            for file in files:
                if not file.startswith("."):
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, self.folder_path)
                    self.file_paths.append((rel_path, full_path))
        # Sort to keep deterministic order
        self.file_paths.sort(key=lambda x: x[0])

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[str, bytes]:
        rel_path, full_path = self.file_paths[idx]
        with open(full_path, "rb") as f:
            data = f.read()
        return rel_path, data

def get_dataset_hash(dataset: Any) -> str:
    """Generate a stable hash for a dataset to identify its cache file."""
    hasher = hashlib.sha256()
    # Use class name
    hasher.update(dataset.__class__.__name__.encode("utf-8"))
    
    # Try using length
    try:
        hasher.update(str(len(dataset)).encode("utf-8"))
    except (TypeError, AttributeError):
        pass
        
    # Try using folder path if FolderDataset
    if isinstance(dataset, FolderDataset):
        hasher.update(dataset.folder_path.encode("utf-8"))
    elif hasattr(dataset, "path"):
        hasher.update(str(dataset.path).encode("utf-8"))
    elif hasattr(dataset, "data_dir"):
        hasher.update(str(dataset.data_dir).encode("utf-8"))
        
    return hasher.hexdigest()[:16]

def run_bg_compilation(dataset: Any, cache_path: str, ready_path: str):
    """Background worker to iterate over the dataset and write it to an NRA archive."""
    temp_path = cache_path + ".tmp"
    try:
        # Determine writer (Rust or Pure-Python fallback)
        use_rust = hasattr(nra, "BetaWriter") and hasattr(nra.BetaWriter, "save")
        
        if use_rust:
            writer = nra.BetaWriter()
        else:
            from .pure_python_reader import PurePythonBetaWriter
            writer = PurePythonBetaWriter(temp_path, raw_mode=False)

        # Write all samples
        if isinstance(dataset, IterableDataset):
            for i, item in enumerate(dataset):
                # Try to unpack standard (file_id, bytes) or (bytes,) format
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    file_id, val = item[0], item[1]
                else:
                    file_id = f"sample_{i:08d}"
                    val = item
                
                # Serialize if not bytes
                if not isinstance(val, bytes):
                    val = pickle.dumps(val)
                
                if use_rust:
                    writer.add_file(str(file_id), val)
                else:
                    writer.write_file(str(file_id), val)
        else:
            # MapDataset
            for i in range(len(dataset)):
                item = dataset[i]
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    file_id, val = item[0], item[1]
                else:
                    file_id = f"sample_{i:08d}"
                    val = item
                
                if not isinstance(val, bytes):
                    val = pickle.dumps(val)
                
                if use_rust:
                    writer.add_file(str(file_id), val)
                else:
                    writer.write_file(str(file_id), val)

        if use_rust:
            writer.save(temp_path)
        else:
            writer.close()
        
        # Atomically rename to target path and create ready sign
        os.rename(temp_path, cache_path)
        with open(ready_path, "w") as f:
            f.write("ready")
            
    except Exception as e:
        warnings.warn(f"⚠️ NRA JIT Compilation failed: {e}", RuntimeError)
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except IOError:
                pass

class NRAJitMapDataset(Dataset):
    """Map-style dataset wrapper that compiles on the fly and hot-swaps to NRA."""
    def __init__(self, source_dataset: Dataset, cache_path: str, **kwargs):
        self.source_dataset = source_dataset
        self.cache_path = cache_path
        self.ready_path = cache_path + ".ready"
        self.kwargs = kwargs
        
        self._nra_dataset = None
        self._compiled = False
        
        # Start background compilation if not already running/compiled
        if not os.path.exists(self.ready_path):
            threading.Thread(
                target=run_bg_compilation,
                args=(self.source_dataset, self.cache_path, self.ready_path),
                daemon=True
            ).start()
        else:
            self._compiled = True

    @property
    def is_compiled(self) -> bool:
        if not self._compiled:
            self._compiled = os.path.exists(self.ready_path)
        return self._compiled

    def _get_nra_dataset(self) -> NRAMapDataset:
        if self._nra_dataset is None:
            self._nra_dataset = NRAMapDataset(self.cache_path, **self.kwargs)
        return self._nra_dataset

    def __len__(self) -> int:
        return len(self.source_dataset)

    def __getitem__(self, idx: int) -> Tuple[str, Any]:
        if self.is_compiled:
            try:
                return self._get_nra_dataset()[idx]
            except Exception as e:
                # Fallback to source dataset on read errors
                pass
        
        # Serve from original dataset (with pickle helper if needed)
        item = self.source_dataset[idx]
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            return item[0], item[1]
        return f"sample_{idx:08d}", item

class NRAJitIterableDataset(IterableDataset):
    """Iterable-style dataset wrapper that compiles on the fly and hot-swaps to NRA."""
    def __init__(self, source_dataset: IterableDataset, cache_path: str, **kwargs):
        self.source_dataset = source_dataset
        self.cache_path = cache_path
        self.ready_path = cache_path + ".ready"
        self.kwargs = kwargs
        
        self._nra_dataset = None
        self._compiled = False
        self._epoch = 0
        
        # Start background compilation if not already running/compiled
        if not os.path.exists(self.ready_path):
            threading.Thread(
                target=run_bg_compilation,
                args=(self.source_dataset, self.cache_path, self.ready_path),
                daemon=True
            ).start()
        else:
            self._compiled = True

    @property
    def is_compiled(self) -> bool:
        if not self._compiled:
            self._compiled = os.path.exists(self.ready_path)
        return self._compiled

    def set_epoch(self, epoch: int):
        self._epoch = epoch
        if self._nra_dataset is not None:
            self._nra_dataset.set_epoch(epoch)

    def __iter__(self):
        if self.is_compiled:
            if self._nra_dataset is None:
                self._nra_dataset = NRAIterableDataset(self.cache_path, epoch=self._epoch, **self.kwargs)
            return iter(self._nra_dataset)
            
        # Return iterator over original dataset
        return iter(self.source_dataset)

def AutoDataset(source: Any, cache_dir: Optional[str] = None, **kwargs) -> Union[Dataset, IterableDataset]:
    """
    Wrap any dataset or folder and instantly use it as a Neural Ready Archive (NRA) dataset.
    
    If the source is already an NRA archive, it opens it directly.
    If the source is a local folder or another PyTorch Dataset, it compiles it in the background
    and automatically hot-swaps to the high-performance local NRA mmap path.
    
    Args:
        source: Local folder path, path to .nra file, or PyTorch/HuggingFace Dataset.
        cache_dir: Optional folder to store compiled NRA archives.
        **kwargs: Arguments passed to NRAMapDataset or NRAIterableDataset.
    """
    if cache_dir is None:
        cache_dir = os.path.expanduser("~/.cache/nra_jit")
        
    os.makedirs(cache_dir, exist_ok=True)
    
    # 1. Source is a path (string)
    if isinstance(source, str):
        source = os.path.abspath(source)
        if source.endswith(".nra") and os.path.isfile(source):
            # Already an NRA archive
            return NRAMapDataset(source, **kwargs)
        elif os.path.isdir(source):
            # Folder
            dataset = FolderDataset(source)
            ds_hash = get_dataset_hash(dataset)
            cache_path = os.path.join(cache_dir, f"dir_{ds_hash}.nra")
            ready_path = cache_path + ".ready"
            
            if os.path.exists(ready_path):
                return NRAMapDataset(cache_path, **kwargs)
            return NRAJitMapDataset(dataset, cache_path, **kwargs)
        else:
            raise FileNotFoundError(f"Source path not found: {source}")
            
    # 2. Source is an IterableDataset
    if isinstance(source, IterableDataset):
        ds_hash = get_dataset_hash(source)
        cache_path = os.path.join(cache_dir, f"iter_{ds_hash}.nra")
        ready_path = cache_path + ".ready"
        
        if os.path.exists(ready_path):
            return NRAIterableDataset(cache_path, **kwargs)
        return NRAJitIterableDataset(source, cache_path, **kwargs)
        
    # 3. Source is a regular Map Dataset
    if isinstance(source, Dataset) or hasattr(source, "__getitem__"):
        ds_hash = get_dataset_hash(source)
        cache_path = os.path.join(cache_dir, f"map_{ds_hash}.nra")
        ready_path = cache_path + ".ready"
        
        if os.path.exists(ready_path):
            return NRAMapDataset(cache_path, **kwargs)
        return NRAJitMapDataset(source, cache_path, **kwargs)
        
    raise TypeError(f"Unsupported source type for AutoDataset: {type(source)}")
