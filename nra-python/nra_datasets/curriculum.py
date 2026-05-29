"""
Curriculum-Aware Disc Sorting & Active Re-Indexer (Idea #32) for NRA.

Allows ranking dataset samples based on training loss epochs and reordering
them dynamically (active curriculum learning) while maintaining high physical
cache-locality and sequential solid-block read performance.
"""

import logging
import random
from typing import Dict, List, Union, Optional, Any

logger = logging.getLogger(__name__)

class NRACurriculumSorter:
    """
    Manages and applies curriculum learning strategies to NRA datasets.
    
    Tracks losses on a per-sample level, groups them by their underlying physical solid blocks,
    and sorts the dataset either fully by loss or using block-aware locality-preserving strategies.
    
    Example:
        >>> from nra_datasets import NRAMapDataset
        >>> from nra_datasets.curriculum import NRACurriculumSorter
        >>> dataset = NRAMapDataset("/path/to/dataset.nra")
        >>> sorter = NRACurriculumSorter(dataset)
        >>>
        >>> # During training epoch:
        >>> for file_id, batch in dataloader:
        ...     loss = model(batch)
        ...     sorter.update_losses(file_id, loss)
        >>>
        >>> # End of epoch: apply curriculum sorting to dataset in place!
        >>> sorter.apply_curriculum(strategy="block_average_easy_to_hard")
    """
    def __init__(self, dataset: Any):
        """
        Initialize the Curriculum Sorter.
        
        Args:
            dataset: An instance of NRAMapDataset, NRACloudDataset, or NRAIterableDataset.
        """
        self.dataset = dataset
        if not hasattr(dataset, "file_ids") or not hasattr(dataset, "_get_archive"):
            raise ValueError("Dataset must be an NRA dataset with 'file_ids' and '_get_archive' method.")
            
        self.original_file_ids = list(dataset.file_ids)
        self.losses: Dict[str, List[float]] = {}
        self.file_to_block: Dict[str, Optional[int]] = {}
        
        # Lazy cached block mappings
        self._initialize_block_mappings()

    def _initialize_block_mappings(self):
        """Pre-query underlying block offsets for all files to optimize curriculum operations."""
        archive = self.dataset._get_archive()
        for fid in self.original_file_ids:
            try:
                # Query physical solid block offset from Rust reader
                offset = archive.get_file_block_offset(fid)
                self.file_to_block[fid] = offset
            except Exception as e:
                logger.warning(f"Failed to query block offset for file '{fid}': {e}")
                self.file_to_block[fid] = None

    def update_loss(self, file_id: str, loss: float):
        """Record the training loss value for a given sample file_id."""
        if file_id not in self.losses:
            self.losses[file_id] = []
        self.losses[file_id].append(loss)

    def update_losses(self, file_ids: Union[str, List[str]], losses: Union[float, List[float], Any]):
        """Record training losses for a batch of sample file_ids."""
        if isinstance(file_ids, str):
            file_ids = [file_ids]
        
        # Handle PyTorch Tensors or numpy arrays
        if hasattr(losses, "tolist"):
            losses = losses.tolist()
        elif not isinstance(losses, list):
            if hasattr(losses, "item"):
                losses = [losses.item()]
            else:
                losses = [losses]
                
        if len(file_ids) != len(losses):
            # If losses is a single float scalar, broadcast it
            if len(losses) == 1:
                losses = losses * len(file_ids)
            else:
                raise ValueError("Length of file_ids and losses must match.")
                
        for fid, loss in zip(file_ids, losses):
            self.update_loss(fid, float(loss))

    def get_average_losses(self) -> Dict[str, float]:
        """Compute the average loss for each file_id. Falls back to 0.0 for unvisited files."""
        return {
            fid: (sum(self.losses[fid]) / len(self.losses[fid])) if fid in self.losses else 0.0
            for fid in self.original_file_ids
        }

    def sort_file_ids(self, strategy: str = "block_average_easy_to_hard") -> List[str]:
        """
        Produce a new sorted permutation of file_ids based on the selected curriculum strategy.
        
        Strategies:
            - "easy_to_hard": Strictly sorts all files by ascending average loss.
            - "hard_to_easy": Strictly sorts all files by descending average loss.
            - "block_average_easy_to_hard" (Recommended): Computes average loss for each solid block,
                              sorts blocks from lowest to highest average loss, and lists files block-by-block.
                              Within each block, files are sorted by ascending loss.
                              Provides ideal curriculum while preserving 100% cache-locality!
            - "block_average_hard_to_easy": Sorts blocks from highest to lowest average loss.
            - "random": Randomly shuffles the original file_ids.
            - "original": Restores original manifest sorting order.
        """
        avg_losses = self.get_average_losses()
        
        if strategy == "original":
            return list(self.original_file_ids)
            
        elif strategy == "random":
            shuffled = list(self.original_file_ids)
            random.shuffle(shuffled)
            return shuffled
            
        elif strategy in ("easy_to_hard", "hard_to_easy"):
            reverse = (strategy == "hard_to_easy")
            return sorted(self.original_file_ids, key=lambda fid: avg_losses[fid], reverse=reverse)
            
        elif strategy in ("block_average_easy_to_hard", "block_average_hard_to_easy"):
            # 1. Group files by physical block
            block_to_files: Dict[Optional[int], List[str]] = {}
            for fid in self.original_file_ids:
                blk = self.file_to_block.get(fid)
                if blk not in block_to_files:
                    block_to_files[blk] = []
                block_to_files[blk].append(fid)
                
            # 2. Compute block average loss
            block_avg_loss: Dict[Optional[int], float] = {}
            for blk, files in block_to_files.items():
                if blk is None:
                    # Unindexed or error files get fallback average loss
                    block_avg_loss[blk] = 0.0
                else:
                    block_avg_loss[blk] = sum(avg_losses[f] for f in files) / len(files)
                    
            # 3. Sort blocks
            reverse_blocks = (strategy == "block_average_hard_to_easy")
            # Keep None blocks at the end
            valid_blocks = [b for b in block_to_files.keys() if b is not None]
            sorted_blocks = sorted(valid_blocks, key=lambda b: block_avg_loss[b], reverse=reverse_blocks)
            
            # 4. Construct sorted file list
            sorted_files = []
            for blk in sorted_blocks:
                # Within the block, sort files by loss
                block_files = block_to_files[blk]
                sorted_block_files = sorted(block_files, key=lambda fid: avg_losses[fid], reverse=reverse_blocks)
                sorted_files.extend(sorted_block_files)
                
            # Append any unindexed files at the very end
            if None in block_to_files:
                sorted_files.extend(block_to_files[None])
                
            return sorted_files
            
        else:
            raise ValueError(f"Unknown curriculum sorting strategy: {strategy}")

    def apply_curriculum(self, strategy: str = "block_average_easy_to_hard"):
        """
        Sort and re-index the parent dataset's active file list in-place.
        
        This forces the subsequent epochs of DataLoader to read files in the
        curriculum-sorted order, while preserving background prefetch efficiency.
        """
        sorted_files = self.sort_file_ids(strategy)
        self.dataset.file_ids = sorted_files
        logger.info(f"Successfully applied curriculum strategy '{strategy}' to dataset. Active files: {len(sorted_files)}")
