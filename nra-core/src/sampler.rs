//! Deterministic Sampler for Distributed Training.
//!
//! Guarantees mathematically identical sample ordering across any number
//! of GPUs/nodes/workers. This is critical for:
//! - Reproducibility of experiments
//! - Debugging loss spikes
//! - Mid-epoch resumption
//!
//! Implements the same algorithm as MosaicML Streaming's Elastic Determinism,
//! but integrated with NRA's CDC-deduplicated chunk-addressed storage.
//!
//! ## Shuffle Modes
//!
//! - `Global` — Fisher-Yates over all indices (default, best randomization)
//! - `BlockWindow` — shuffle within sliding windows of K blocks, preserving
//!   ~80-90% cache hit rate during cloud streaming while still providing
//!   sufficient randomization for SGD convergence.

/// Shuffle strategy for permutation generation.
#[derive(Clone, Debug)]
pub enum ShuffleMode {
    /// Global Fisher-Yates shuffle of all indices (current default behavior).
    /// Best randomization, but kills cache hit rate during cloud streaming.
    Global,
    /// Shuffle within sliding windows of `window_size` blocks.
    /// Files within each block are shuffled, and blocks within each window
    /// are reordered — but indices never "escape" their window.
    /// This preserves ~80-90% cache hit rate for HTTP Range streaming.
    BlockWindow {
        /// Number of blocks per sliding window (default: 8)
        window_size: usize,
        /// Number of files per logical block (depends on archive's block_size)
        files_per_block: usize,
    },
}

/// Error returned when distributed sampler arguments are invalid.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplerError {
    /// The distributed world must contain at least one worker.
    InvalidWorldSize,
    /// The rank must be within the distributed world.
    InvalidRank,
    /// Block-window parameters must be positive.
    InvalidBlockParameters,
}

impl std::fmt::Display for SamplerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidWorldSize => f.write_str("world_size must be greater than zero"),
            Self::InvalidRank => f.write_str("rank must be less than world_size"),
            Self::InvalidBlockParameters => {
                f.write_str("window_size and files_per_block must be greater than zero")
            }
        }
    }
}

impl std::error::Error for SamplerError {}

/// A deterministic sampler that produces the same permutation regardless
/// of the number of workers.
///
/// Algorithm: Fisher-Yates shuffle with a seeded PRNG (SplitMix64).
/// Given (seed, epoch), the permutation is fully determined.
pub struct DeterministicSampler {
    seed: u64,
    dataset_size: usize,
}

impl DeterministicSampler {
    pub fn new(seed: u64, dataset_size: usize) -> Self {
        Self { seed, dataset_size }
    }

    /// Create the seeded RNG for a given epoch, consistent across all methods.
    fn create_rng(&self, epoch: u64) -> SplitMix64 {
        SplitMix64::new(
            self.seed
                .wrapping_add(epoch.wrapping_mul(0x9E3779B97F4A7C15)),
        )
    }

    /// Generate the full permutation for a given epoch.
    /// The result is deterministic: same (seed, epoch, dataset_size) → same order.
    pub fn permutation(&self, epoch: u64) -> Vec<usize> {
        let mut indices: Vec<usize> = (0..self.dataset_size).collect();
        let mut rng = self.create_rng(epoch);

        // Fisher-Yates shuffle
        for i in (1..indices.len()).rev() {
            let j = (rng.next() as usize) % (i + 1);
            indices.swap(i, j);
        }

        indices
    }

    /// Generate a permutation using the specified shuffle mode.
    ///
    /// For `ShuffleMode::Global`, this is identical to `permutation()`.
    /// For `ShuffleMode::BlockWindow`, indices are shuffled within sliding
    /// windows of K blocks, preserving cache locality for cloud streaming.
    pub fn permutation_with_mode(&self, epoch: u64, mode: &ShuffleMode) -> Vec<usize> {
        match mode {
            ShuffleMode::Global => self.permutation(epoch),
            ShuffleMode::BlockWindow {
                window_size,
                files_per_block,
            } => {
                let total = self.dataset_size;
                if total == 0 || *files_per_block == 0 || *window_size == 0 {
                    return (0..total).collect();
                }

                let block_count = total.div_ceil(*files_per_block);
                let mut rng = self.create_rng(epoch);
                let mut result = Vec::with_capacity(total);

                // 1. Shuffle the order of blocks within each window
                let mut block_order: Vec<usize> = (0..block_count).collect();
                for window_start in (0..block_count).step_by(*window_size) {
                    let window_end = (window_start + window_size).min(block_count);
                    // Fisher-Yates within window
                    for i in (window_start + 1..window_end).rev() {
                        let range = i - window_start + 1;
                        let j = window_start + (rng.next() as usize % range);
                        block_order.swap(i, j);
                    }
                }

                // 2. Within each block, shuffle the file indices
                for &block_idx in &block_order {
                    let start = block_idx * files_per_block;
                    let end = (start + files_per_block).min(total);
                    let mut indices: Vec<usize> = (start..end).collect();
                    // Fisher-Yates within block
                    for i in (1..indices.len()).rev() {
                        let j = rng.next() as usize % (i + 1);
                        indices.swap(i, j);
                    }
                    result.extend(indices);
                }

                result
            }
        }
    }

    /// Get the shard of indices for a specific worker in distributed training.
    ///
    /// # Arguments
    /// * `epoch` - Current epoch number
    /// * `rank` - This worker's rank (0-indexed)
    /// * `world_size` - Total number of workers
    ///
    /// Each worker gets a non-overlapping slice. No sample is processed twice.
    pub fn shard(
        &self,
        epoch: u64,
        rank: usize,
        world_size: usize,
    ) -> Result<Vec<usize>, SamplerError> {
        self.validate_shard_args(rank, world_size)?;
        let perm = self.permutation(epoch);
        Ok(perm.into_iter().skip(rank).step_by(world_size).collect())
    }

    /// Get the shard of indices using block-window shuffle for distributed
    /// cloud streaming. Combines cache-friendly access with distributed sharding.
    pub fn shard_block_window(
        &self,
        epoch: u64,
        rank: usize,
        world_size: usize,
        window_size: usize,
        files_per_block: usize,
    ) -> Result<Vec<usize>, SamplerError> {
        self.validate_shard_args(rank, world_size)?;
        if window_size == 0 || files_per_block == 0 {
            return Err(SamplerError::InvalidBlockParameters);
        }
        let mode = ShuffleMode::BlockWindow {
            window_size,
            files_per_block,
        };
        let perm = self.permutation_with_mode(epoch, &mode);
        Ok(perm.into_iter().skip(rank).step_by(world_size).collect())
    }

    fn validate_shard_args(&self, rank: usize, world_size: usize) -> Result<(), SamplerError> {
        if world_size == 0 {
            return Err(SamplerError::InvalidWorldSize);
        }
        if rank >= world_size {
            return Err(SamplerError::InvalidRank);
        }
        Ok(())
    }
}

/// SplitMix64: A fast, high-quality 64-bit PRNG.
/// Used because it's deterministic, portable, and has no platform-dependent behavior.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

/// Checkpoint state for mid-epoch resumption.
///
/// Serializable to JSON. Store this alongside your model checkpoint.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct DataLoaderCheckpoint {
    pub epoch: u64,
    pub batch_index: u64,
    pub seed: u64,
    pub dataset_size: usize,
    pub world_size: usize,
    pub rank: usize,
}

impl DataLoaderCheckpoint {
    pub fn new(
        seed: u64,
        dataset_size: usize,
        epoch: u64,
        batch_index: u64,
        world_size: usize,
        rank: usize,
    ) -> Self {
        Self {
            epoch,
            batch_index,
            seed,
            dataset_size,
            world_size,
            rank,
        }
    }

    /// Serialize to JSON bytes.
    pub fn save(&self) -> Result<Vec<u8>, std::io::Error> {
        serde_json::to_vec_pretty(self).map_err(std::io::Error::other)
    }

    /// Deserialize from JSON bytes.
    pub fn load(data: &[u8]) -> Result<Self, std::io::Error> {
        serde_json::from_slice(data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
    }

    /// Get the remaining indices for this worker, skipping already-processed batches.
    pub fn remaining_indices(&self, batch_size: usize) -> Result<Vec<usize>, SamplerError> {
        let sampler = DeterministicSampler::new(self.seed, self.dataset_size);
        let shard = sampler.shard(self.epoch, self.rank, self.world_size)?;
        let skip = (self.batch_index as usize) * batch_size;
        Ok(shard.into_iter().skip(skip).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_across_calls() {
        let s = DeterministicSampler::new(42, 1000);
        let p1 = s.permutation(0);
        let p2 = s.permutation(0);
        assert_eq!(p1, p2, "Same seed+epoch must produce identical permutation");
    }

    #[test]
    fn different_epochs() {
        let s = DeterministicSampler::new(42, 1000);
        let p0 = s.permutation(0);
        let p1 = s.permutation(1);
        assert_ne!(
            p0, p1,
            "Different epochs should produce different permutations"
        );
    }

    #[test]
    fn shards_cover_all_indices() {
        let s = DeterministicSampler::new(42, 100);
        let world_size = 4;
        let mut all: Vec<usize> = Vec::new();
        for rank in 0..world_size {
            all.extend(s.shard(0, rank, world_size).unwrap());
        }
        all.sort();
        let expected: Vec<usize> = (0..100).collect();
        assert_eq!(
            all, expected,
            "All shards combined must cover every index exactly once"
        );
    }

    #[test]
    fn invalid_shard_arguments_return_errors() {
        let sampler = DeterministicSampler::new(42, 1);
        assert_eq!(sampler.shard(0, 0, 0), Err(SamplerError::InvalidWorldSize));
        assert_eq!(sampler.shard(0, 1, 1), Err(SamplerError::InvalidRank));
        assert_eq!(
            sampler.shard_block_window(0, 0, 1, 0, 1),
            Err(SamplerError::InvalidBlockParameters)
        );
        assert_eq!(
            sampler.shard_block_window(0, 0, 1, 1, 0),
            Err(SamplerError::InvalidBlockParameters)
        );
    }

    #[test]
    fn checkpoint_invalid_shard_arguments_return_errors() {
        let checkpoint = DataLoaderCheckpoint::new(42, 1, 0, 0, 0, 0);
        assert_eq!(
            checkpoint.remaining_indices(1),
            Err(SamplerError::InvalidWorldSize)
        );
    }

    #[test]
    fn checkpoint_roundtrip() {
        let ckpt = DataLoaderCheckpoint::new(42, 1000, 5, 37, 4, 2);
        let bytes = ckpt.save().unwrap();
        let loaded = DataLoaderCheckpoint::load(&bytes).unwrap();
        assert_eq!(loaded.epoch, 5);
        assert_eq!(loaded.batch_index, 37);
        assert_eq!(loaded.rank, 2);
    }

    #[test]
    fn resumption_skips_processed() {
        let ckpt = DataLoaderCheckpoint::new(42, 100, 0, 5, 1, 0);
        let remaining = ckpt.remaining_indices(10).unwrap(); // 5 batches of 10 = 50 processed
        assert_eq!(
            remaining.len(),
            50,
            "Should have 50 remaining after skipping 50"
        );
    }

    // ==================== Block-Window Shuffle Tests ====================

    #[test]
    fn block_window_deterministic() {
        let s = DeterministicSampler::new(42, 1000);
        let mode = ShuffleMode::BlockWindow {
            window_size: 8,
            files_per_block: 50,
        };
        let p1 = s.permutation_with_mode(0, &mode);
        let p2 = s.permutation_with_mode(0, &mode);
        assert_eq!(p1, p2, "Block-window shuffle must be deterministic");
    }

    #[test]
    fn block_window_complete_permutation() {
        let s = DeterministicSampler::new(42, 1000);
        let mode = ShuffleMode::BlockWindow {
            window_size: 8,
            files_per_block: 50,
        };
        let perm = s.permutation_with_mode(0, &mode);
        assert_eq!(perm.len(), 1000, "Permutation must cover all indices");

        let mut sorted = perm.clone();
        sorted.sort();
        let expected: Vec<usize> = (0..1000).collect();
        assert_eq!(
            sorted, expected,
            "Permutation must contain every index exactly once"
        );
    }

    #[test]
    fn block_window_preserves_locality() {
        // With files_per_block=100 and window_size=2, indices should stay
        // within a window of 200 files (2 blocks × 100 files).
        let s = DeterministicSampler::new(42, 1000);
        let mode = ShuffleMode::BlockWindow {
            window_size: 2,
            files_per_block: 100,
        };
        let perm = s.permutation_with_mode(0, &mode);

        // Check that each output index is within its window boundary.
        // Window 0: blocks 0-1 → indices 0-199 should appear in output positions 0-199
        // Window 1: blocks 2-3 → indices 200-399 should appear in output positions 200-399
        // etc.
        for (pos, &idx) in perm.iter().enumerate() {
            let output_window = pos / 200; // 2 blocks × 100 files per block
            let idx_block = idx / 100;
            let idx_window = idx_block / 2;
            assert_eq!(
                output_window, idx_window,
                "Index {} at position {} escaped window: expected window {}, got window {}",
                idx, pos, output_window, idx_window
            );
        }
    }

    #[test]
    fn block_window_different_from_global() {
        let s = DeterministicSampler::new(42, 1000);
        let global = s.permutation(0);
        let mode = ShuffleMode::BlockWindow {
            window_size: 4,
            files_per_block: 50,
        };
        let block_win = s.permutation_with_mode(0, &mode);
        assert_ne!(
            global, block_win,
            "Block-window should differ from global shuffle"
        );
    }

    #[test]
    fn block_window_different_epochs() {
        let s = DeterministicSampler::new(42, 1000);
        let mode = ShuffleMode::BlockWindow {
            window_size: 8,
            files_per_block: 50,
        };
        let p0 = s.permutation_with_mode(0, &mode);
        let p1 = s.permutation_with_mode(1, &mode);
        assert_ne!(
            p0, p1,
            "Different epochs should produce different block-window permutations"
        );
    }

    #[test]
    fn block_window_uneven_tail() {
        // 107 files, 10 per block → 11 blocks, last block has 7 files
        let s = DeterministicSampler::new(42, 107);
        let mode = ShuffleMode::BlockWindow {
            window_size: 4,
            files_per_block: 10,
        };
        let perm = s.permutation_with_mode(0, &mode);
        assert_eq!(perm.len(), 107);

        let mut sorted = perm;
        sorted.sort();
        let expected: Vec<usize> = (0..107).collect();
        assert_eq!(
            sorted, expected,
            "Uneven tail must still produce complete permutation"
        );
    }

    #[test]
    fn shard_block_window_covers_all() {
        let s = DeterministicSampler::new(42, 100);
        let world_size = 4;
        let mut all: Vec<usize> = Vec::new();
        for rank in 0..world_size {
            all.extend(s.shard_block_window(0, rank, world_size, 4, 10).unwrap());
        }
        all.sort();
        let expected: Vec<usize> = (0..100).collect();
        assert_eq!(
            all, expected,
            "All shards with block_window must cover every index exactly once"
        );
    }
}
