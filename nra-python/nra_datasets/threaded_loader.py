import sys
import threading
import concurrent.futures
from typing import Optional, Callable, Any, List
import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader

def is_gil_disabled() -> bool:
    """Check if the Python interpreter has GIL disabled (Free-Threaded CPython)."""
    if hasattr(sys.flags, "gil") and sys.flags.gil == 0:
        return True
    if hasattr(sys, "_is_gil_enabled") and not sys._is_gil_enabled():
        return True
    return False

class NRAThreadedDataLoader:
    """
    Experimental Thread-based DataLoader optimized for CPython 3.13+ Free-Threaded (no-GIL).
    Reads and decompresses blocks in parallel using a ThreadPoolExecutor.
    """
    def __init__(
        self,
        dataset,
        batch_size: int = 1,
        shuffle: bool = False,
        num_workers: int = 0,  # maps to worker threads
        collate_fn: Optional[Callable] = None,
        drop_last: bool = False,
        sampler = None,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers if num_workers > 0 else 1
        
        if collate_fn is not None:
            self.collate_fn = collate_fn
        else:
            from torch.utils.data import default_collate
            self.collate_fn = default_collate
            
        self.drop_last = drop_last
        self.sampler = sampler
        self._executor = None

    def __iter__(self):
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers)
        
        if isinstance(self.dataset, IterableDataset):
            # For IterableDataset, we generate shard indices first
            # and then fetch elements in parallel using self.dataset._read_element(idx)
            try:
                # We need to compute shard indices exactly like the standard iterator does
                # 1. Determine Distributed rank/world_size
                rank = 0
                world_size = 1
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    rank = torch.distributed.get_rank()
                    world_size = torch.distributed.get_world_size()

                # 2. Determine worker coord (num_workers threads)
                # Note: since we run in the main process thread pool, there's no DataLoader worker info
                global_rank = rank
                global_world_size = world_size

                # 3. Generate deterministic shard indices
                if self.dataset.shuffle_mode == "global":
                    indices = self.dataset._sampler.shard(self.dataset.epoch, global_rank, global_world_size)
                elif self.dataset.shuffle_mode == "block_window":
                    indices = self.dataset._sampler.shard_block_window(
                        self.dataset.epoch, 
                        global_rank, 
                        global_world_size, 
                        self.dataset.window_size, 
                        self.dataset.files_per_block
                    )
                else:
                    all_indices = list(range(len(self.dataset.file_ids)))
                    indices = all_indices[global_rank::global_world_size]

                # Prepare prefetch schedule if prefetch is enabled
                archive = self.dataset._get_archive()
                if self.dataset.prefetch_lookahead > 0:
                    if not (self.dataset.use_gpu_decompress and not self.dataset.is_cloud):
                        schedule_ids = [self.dataset.file_ids[idx] for idx in indices]
                        archive.set_prefetch_schedule(schedule_ids)

                # Fetch batches
                for i in range(0, len(indices), self.batch_size):
                    batch_indices = indices[i:i + self.batch_size]
                    if self.drop_last and len(batch_indices) < self.batch_size:
                        break
                    
                    futures = [self._executor.submit(self.dataset._read_element, idx) for idx in batch_indices]
                    batch_items = [f.result() for f in futures]
                    yield self.collate_fn(batch_items)
            finally:
                self.shutdown()
        else:
            # MapDataset
            try:
                indices = list(range(len(self.dataset)))
                if self.sampler is not None:
                    if hasattr(self.sampler, "set_epoch") and hasattr(self.dataset, "_epoch"):
                        self.sampler.set_epoch(self.dataset._epoch)
                    indices = list(self.sampler)
                elif self.shuffle:
                    import random
                    random.shuffle(indices)
                
                for i in range(0, len(indices), self.batch_size):
                    batch_indices = indices[i:i + self.batch_size]
                    if self.drop_last and len(batch_indices) < self.batch_size:
                        break
                    
                    futures = [self._executor.submit(self.dataset.__getitem__, idx) for idx in batch_indices]
                    batch_items = [f.result() for f in futures]
                    yield self.collate_fn(batch_items)
            finally:
                self.shutdown()

    def shutdown(self):
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def __del__(self):
        self.shutdown()
