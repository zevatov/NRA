"""
Distributed training utilities and Samplers for Neural Ready Archive (NRA).

Provides PyTorch Distributed Data Parallel (DDP) rank-aware samplers
to enable multi-GPU scale-out training directly from NRA archives.
"""

import math
import torch
from torch.utils.data import Sampler
from typing import Optional
import nra

class NRADistributedSampler(Sampler):
    """
    DDP rank-aware Sampler for NRA Map-style datasets (NRAMapDataset / NRACloudDataset).
    
    Ensures non-overlapping, deterministic partition of the dataset across
    multiple distributed GPU workers (ranks) and data-loader processes.
    
    Integrates seamlessly with NRA's `DeterministicSampler` core engine.
    
    Example:
        >>> from nra_datasets.pytorch import NRAMapDataset
        >>> from nra_datasets.pytorch_ddp import NRADistributedSampler
        >>> dataset = NRAMapDataset("/path/to/dataset.nra")
        >>> sampler = NRADistributedSampler(dataset, shuffle=True)
        >>> loader = DataLoader(dataset, batch_size=32, sampler=sampler, num_workers=4)
        >>> for epoch in range(10):
        ...     sampler.set_epoch(epoch)
        ...     for file_id, batch in loader:
        ...         train_step(batch)
    """
    def __init__(
        self,
        dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 42,
        drop_last: bool = False
    ):
        """
        Initialize the Distributed Sampler.
        
        Args:
            dataset: The NRA dataset instance (must have file_ids or len).
            num_replicas: Number of DDP processes (world size). Auto-detected if None.
            rank: Rank of the current process. Auto-detected if None.
            shuffle: Whether to shuffle the indices at each epoch.
            seed: Base seed for the random permutation.
            drop_last: If True, drops tail samples to make dataset perfectly divisible by replicas.
        """
        super().__init__()
        
        # 1. Resolve replicas & rank via torch.distributed
        if num_replicas is None:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                num_replicas = 1
            else:
                num_replicas = torch.distributed.get_world_size()
                
        if rank is None:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                rank = 0
            else:
                rank = torch.distributed.get_rank()
                
        if rank >= num_replicas or rank < 0:
            raise ValueError(f"Invalid rank {rank}, world_size is {num_replicas}")
            
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self._ema_step_time = None
        
        self.total_size = len(self.dataset)
        
        # Calculate samples per replica
        if self.drop_last:
            self.num_samples = self.total_size // self.num_replicas
            self.padded_size = self.num_samples * self.num_replicas
        else:
            self.num_samples = math.ceil(self.total_size / self.num_replicas)
            self.padded_size = self.num_samples * self.num_replicas
            
        self._sampler = nra.DeterministicSampler(self.seed, self.total_size)

    def set_epoch(self, epoch: int):
        """Set the epoch to ensure different deterministic shuffling at each epoch."""
        self.epoch = epoch

    def __iter__(self):
        # 1. Generate this rank's shard directly using Rust DeterministicSampler
        if self.shuffle:
            # Leverage NRA's Rust DeterministicSampler for direct rank-aware sharding
            # (avoids generating full permutation and re-slicing in Python per Rule 4)
            indices = list(self._sampler.shard(self.epoch, self.rank, self.num_replicas))
        else:
            all_indices = list(range(self.total_size))
            indices = all_indices[self.rank::self.num_replicas]
            
        # 2. Handle padding or truncation for divisibility
        if self.drop_last:
            indices = indices[:self.num_samples]
        else:
            padding_needed = self.num_samples - len(indices)
            if padding_needed > 0:
                if padding_needed <= len(indices):
                    indices += indices[:padding_needed]
                else:
                    indices += (indices * math.ceil(padding_needed / len(indices)))[:padding_needed]
            
        assert len(indices) == self.num_samples, f"Replica sample count mismatch: {len(indices)} vs {self.num_samples}"
        return iter(indices)

    def __len__(self) -> int:
        return self.num_samples

    def record_step_time(self, step_time: float):
        """
        Record the execution time of the current training step on this rank.
        Calculates EMA step latency, shares it with all other ranks via all_gather,
        and dynamically adjusts the dataset's holographic_ratio (active_ratio)
        if this rank is a straggler compared to the cluster average.
        """
        # NOTE: holographic_ratio mutation without lock is safe here because in DDP mode
        # each process has its own instance of this sampler. No cross-process sharing occurs.
        if self._ema_step_time is None:
            self._ema_step_time = step_time
        else:
            self._ema_step_time = 0.9 * self._ema_step_time + 0.1 * step_time

        # Gather latencies from all DDP workers if distributed is initialized
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
            tensor_self = torch.tensor([self._ema_step_time], dtype=torch.float32, device=device_str)
            gather_list = [torch.zeros(1, dtype=torch.float32, device=device_str) for _ in range(world_size)]
            
            try:
                torch.distributed.all_gather(gather_list, tensor_self)
                all_emas = [t.item() for t in gather_list]
            except Exception:
                all_emas = [self._ema_step_time]
        else:
            all_emas = [self._ema_step_time]

        mean_ema = sum(all_emas) / len(all_emas)
        my_ema = self._ema_step_time

        # Adjust dataset holographic ratio
        if my_ema > mean_ema * 1.05:  # lagging by more than 5%
            deficit = mean_ema / my_ema
            new_ratio = max(0.1, min(1.0, deficit))
        else:
            new_ratio = 1.0

        # Update target active_ratio in underlying dataset
        ds = self.dataset
        while hasattr(ds, "dataset") and ds != getattr(ds, "dataset", None):
            ds = ds.dataset

        if hasattr(ds, "holographic_ratio"):
            ds.holographic_ratio = new_ratio
            if hasattr(ds, "_active_ratio"):
                ds._active_ratio = new_ratio

    def __getstate__(self):
        """Exclude Rust DeterministicSampler from pickling."""
        state = self.__dict__.copy()
        state['_sampler'] = None
        return state

    def __setstate__(self, state):
        """Restore Rust DeterministicSampler after unpickling."""
        self.__dict__.update(state)
        self._sampler = nra.DeterministicSampler(self.seed, self.total_size)
