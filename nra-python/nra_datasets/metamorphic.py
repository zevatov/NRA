import os
import logging
import hashlib
import threading
import concurrent.futures
from typing import Optional

logger = logging.getLogger(__name__)

class MetamorphicManager:
    """
    Manages background lazy repacking of NRA solid blocks into a local hot tier (.nra.hot).
    """
    def __init__(self, archive_path: str, archive_uuid: str, hot_cache_dir: Optional[str] = None, codec: str = "raw"):
        self.archive_path = os.path.abspath(archive_path)
        self.archive_uuid = archive_uuid
        self.codec = codec.lower()
        if self.codec not in ("raw", "none"):
            raise ValueError(f"Unsupported metamorphic cache codec: {codec}")

        # Choose hot cache directory
        if hot_cache_dir is not None:
            self.hot_dir = os.path.abspath(hot_cache_dir)
        else:
            # Default to adjacent to the archive
            archive_dir = os.path.dirname(self.archive_path)
            self.hot_dir = os.path.join(archive_dir, ".nra.hot")

        self.archive_hash = hashlib.md5(self.archive_path.encode('utf-8')).hexdigest()
        self.block_dir = os.path.join(self.hot_dir, f"{self.archive_hash}_{self.archive_uuid}")
        
        try:
            os.makedirs(self.block_dir, exist_ok=True)
        except Exception as e:
            logger.warning(f"Failed to create metamorphic hot cache directory {self.block_dir}: {e}")

        # Task executor for background writes (maximum 2 worker threads to preserve CPU/IO for training)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self._active_writes = set()
        self._lock = threading.Lock()

    def get_hot_block_path(self, block_offset: int) -> str:
        return os.path.join(self.block_dir, f"block_{block_offset}.bin")

    def is_block_hot(self, block_offset: int) -> bool:
        path = self.get_hot_block_path(block_offset)
        return os.path.exists(path)

    def read_hot_block(self, block_offset: int) -> Optional[bytes]:
        path = self.get_hot_block_path(block_offset)
        try:
            if os.path.exists(path):
                with open(path, "rb") as f:
                    return f.read()
        except Exception as e:
            logger.warning(f"Failed to read hot block at offset {block_offset} from {path}: {e}")
        return None

    def _write_block_task(self, block_offset: int, block_data: bytes):
        path = self.get_hot_block_path(block_offset)
        temp_path = path + ".tmp"
        try:
            with open(temp_path, "wb") as f:
                f.write(block_data)
            os.replace(temp_path, path)
            logger.debug(f"Successfully cached hot block {block_offset} to {path}")
        except Exception as e:
            logger.warning(f"Failed to write hot block {block_offset} to {path}: {e}")
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass
        finally:
            with self._lock:
                self._active_writes.discard(block_offset)

    def write_hot_block_async(self, block_offset: int, block_data: bytes):
        with self._lock:
            # Check if already cached or being written (under lock to avoid TOCTOU)
            if self.is_block_hot(block_offset):
                return
            if block_offset in self._active_writes:
                return
            # Limit task queue to prevent memory blowup (maximum 16 concurrent writes in flight)
            if len(self._active_writes) >= 16:
                return
            self._active_writes.add(block_offset)

        try:
            self._executor.submit(self._write_block_task, block_offset, block_data)
        except Exception as e:
            logger.warning(f"Failed to submit background block write task: {e}")
            with self._lock:
                self._active_writes.discard(block_offset)

    def shutdown(self):
        self._executor.shutdown(wait=False)
