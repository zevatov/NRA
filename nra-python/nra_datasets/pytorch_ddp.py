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
        super().__init__(dataset)
        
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
        # 1. Generate full shuffled/unshuffled index list for the epoch
        if self.shuffle:
            # Leverage NRA's fast Rust DeterministicSampler
            indices = self._sampler.shard(self.epoch, 0, 1)
        else:
            indices = list(range(self.total_size))
            
        # 2. Add padding to make indices perfectly divisible across replicas if not dropping last
        if not self.drop_last:
            padding_needed = self.padded_size - len(indices)
            if padding_needed > 0:
                if padding_needed <= len(indices):
                    indices += indices[:padding_needed]
                else:
                    indices += (indices * math.ceil(padding_needed / len(indices)))[:padding_needed]
        else:
            indices = indices[:self.padded_size]
            
        assert len(indices) == self.padded_size, f"Padded size mismatch: {len(indices)} vs {self.padded_size}"
        
        # 3. Slice out the shard corresponding to this rank
        # We perform simple strided slicing or block slicing. Let's do strided to maximize variance across ranks
        rank_indices = indices[self.rank::self.num_replicas]
        
        assert len(rank_indices) == self.num_samples, f"Replica sample count mismatch: {len(rank_indices)} vs {self.num_samples}"
        return iter(rank_indices)

    def __len__(self) -> int:
        return self.num_samples
