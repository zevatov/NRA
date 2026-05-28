import os
import numpy as np
from typing import Callable, Optional, Any, Tuple, Union

import nra

# Lazy imports for framework arrays
def to_jax(raw_bytes: bytes) -> Any:
    import jax.numpy as jnp
    # zero-copy via numpy
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return jnp.asarray(np_arr)

def to_tf(raw_bytes: bytes) -> Any:
    import tensorflow as tf
    # zero-copy via numpy
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return tf.convert_to_tensor(np_arr)

class NRAJaxDataset:
    """
    Map-style Dataset for JAX / Flax.
    Returns samples as jax.numpy.array.
    """
    def __init__(
        self,
        archive_path: str,
        transform: Optional[Callable[[Any], Any]] = None,
    ):
        self.archive_path = os.path.abspath(archive_path)
        self.transform = transform
        
        temp_archive = nra.BetaArchive(self.archive_path)
        self.file_ids = temp_archive.file_ids()
        self._archive = None

    def _get_archive(self) -> nra.BetaArchive:
        if self._archive is None:
            self._archive = nra.BetaArchive(self.archive_path)
        return self._archive

    def __len__(self) -> int:
        return len(self.file_ids)

    def __getitem__(self, idx: int) -> Tuple[str, Any]:
        archive = self._get_archive()
        file_id = self.file_ids[idx]
        raw_bytes = archive.read_file(file_id)
        
        jax_arr = to_jax(raw_bytes)
        if self.transform is not None:
            return file_id, self.transform(jax_arr)
        return file_id, jax_arr


class NRAJaxIterableDataset:
    """
    Iterable Dataset for JAX / Flax.
    Yields samples as jax.numpy.array.
    """
    def __init__(
        self,
        source: str,
        epoch: int = 0,
        seed: int = 42,
        shuffle_mode: Optional[str] = "global",
        window_size: int = 8,
        files_per_block: int = 50,
        transform: Optional[Callable[[Any], Any]] = None,
    ):
        self.source = source
        self.epoch = epoch
        self.seed = seed
        self.shuffle_mode = shuffle_mode
        self.window_size = window_size
        self.files_per_block = files_per_block
        self.transform = transform
        
        self.is_cloud = source.startswith(("http://", "https://"))
        if self.is_cloud:
            temp_archive = nra.CloudArchive(source)
        else:
            temp_archive = nra.BetaArchive(source)
        self.file_ids = temp_archive.file_ids()
        self._archive = None
        self._sampler = nra.DeterministicSampler(self.seed, len(self.file_ids))

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _get_archive(self) -> Union[nra.BetaArchive, nra.CloudArchive]:
        if self._archive is None:
            if self.is_cloud:
                self._archive = nra.CloudArchive(self.source)
            else:
                self._archive = nra.BetaArchive(self.source)
        return self._archive

    def __iter__(self):
        # In JAX/Flax, datasets are typically iterated in a single process,
        # but if we run multi-process/multi-host, we can shard by host.
        # For simplicity, we implement single-worker iteration here.
        if self.shuffle_mode == "global":
            indices = self._sampler.shard(self.epoch, 0, 1)
        elif self.shuffle_mode == "block_window":
            indices = self._sampler.shard_block_window(
                self.epoch, 0, 1, self.window_size, self.files_per_block
            )
        else:
            indices = list(range(len(self.file_ids)))

        archive = self._get_archive()
        schedule_ids = [self.file_ids[idx] for idx in indices]
        archive.set_prefetch_schedule(schedule_ids)

        for idx in indices:
            file_id = self.file_ids[idx]
            try:
                raw_bytes = archive.read_file(file_id)
            except Exception:
                continue
            
            jax_arr = to_jax(raw_bytes)
            if self.transform is not None:
                yield file_id, self.transform(jax_arr)
            else:
                yield file_id, jax_arr


class NRATfDataset:
    """
    TensorFlow Integration for NRA.
    Allows easy creation of tf.data.Dataset pipelines.
    """
    def __init__(
        self,
        source: str,
        shuffle_mode: Optional[str] = "global",
        seed: int = 42,
        transform: Optional[Callable[[Any], Any]] = None,
    ):
        self.source = source
        self.shuffle_mode = shuffle_mode
        self.seed = seed
        self.transform = transform
        self.epoch = 0
        
        self.is_cloud = source.startswith(("http://", "https://"))
        if self.is_cloud:
            self.temp_archive = nra.CloudArchive(source)
        else:
            self.temp_archive = nra.BetaArchive(source)
        self.file_ids = self.temp_archive.file_ids()
        self._sampler = nra.DeterministicSampler(self.seed, len(self.file_ids))

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _generator(self):
        # Deterministic generation
        if self.shuffle_mode == "global":
            indices = self._sampler.shard(self.epoch, 0, 1)
        else:
            indices = list(range(len(self.file_ids)))

        # Create worker-safe archive inside generator thread
        if self.is_cloud:
            archive = nra.CloudArchive(self.source)
        else:
            archive = nra.BetaArchive(self.source)
            
        schedule_ids = [self.file_ids[idx] for idx in indices]
        archive.set_prefetch_schedule(schedule_ids)

        for idx in indices:
            file_id = self.file_ids[idx]
            try:
                raw_bytes = archive.read_file(file_id)
            except Exception:
                continue
            
            tf_tensor = to_tf(raw_bytes)
            if self.transform is not None:
                yield file_id, self.transform(tf_tensor)
            else:
                yield file_id, tf_tensor

    def as_tf_dataset(self):
        """
        Convert to standard tf.data.Dataset.
        """
        import tensorflow as tf
        
        # We output a tuple: (file_id: string, data: uint8 tensor)
        return tf.data.Dataset.from_generator(
            self._generator,
            output_signature=(
                tf.TensorSpec(shape=(), dtype=tf.string),
                tf.TensorSpec(shape=(None,), dtype=tf.uint8),
            )
        )
