import os
import sys
import struct
import warnings
import zlib
import collections
import hashlib
from typing import List, Dict, Tuple, Optional, Any

# Optional Zstd support
try:
    import zstandard as zstd
except ImportError:
    try:
        import zstd
    except ImportError:
        zstd = None

HEADER_SIZE = 32
MAGIC_BYTES = b"NRA\x00"
MANIFEST_MAGIC_V6 = b"NRA\x06"

def decode_varint(data: bytes, pos: int) -> Tuple[int, int]:
    """Decode a u64 integer from LEB128 byte stream."""
    val = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise EOFError("Varint truncated")
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    return val, pos

def encode_varint(val: int) -> bytes:
    """Encode a u64 integer into LEB128 byte stream."""
    buf = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val != 0:
            byte |= 0x80
        buf.append(byte)
        if val == 0:
            break
    return bytes(buf)

class NraBuffer:
    """Python-fallback implementation of the NraBuffer containing Python Buffer Protocol."""
    def __init__(self, data: bytes, offset: int = 0, length: int = -1):
        self._data = data
        self._offset = offset
        self._len = length if length >= 0 else len(data) - offset
        self._view = memoryview(self._data)[self._offset:self._offset + self._len]

    def __getbuffer__(self, flags):
        return self._view

    def __releasebuffer__(self, view):
        pass

    def __len__(self) -> int:
        return self._len

    def to_bytes(self) -> bytes:
        return self._view.tobytes()

class FlatFileRecord:
    def __init__(
        self,
        hash_bytes: bytes,
        block_offset: int,
        inner_offset: int,
        original_size: int,
        compressed_size: int,
        crc32: int,
        flags: int,
        string_offset: int
    ):
        self.hash = hash_bytes
        self.block_offset = block_offset
        self.inner_offset = inner_offset
        self.original_size = original_size
        self.compressed_size = compressed_size
        self.crc32 = crc32
        self.flags = flags
        self.string_offset = string_offset

class PurePythonBetaReader:
    """Pure-Python implementation of the NRA BetaReader."""
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self._file = open(self.path, "rb")
        
        # Read header
        header_buf = self._file.read(HEADER_SIZE)
        if len(header_buf) < HEADER_SIZE:
            raise IOError("Header too short")
        
        magic = header_buf[0:4]
        if magic != MAGIC_BYTES:
            raise ValueError(f"Invalid NRA magic bytes: {magic}")
            
        version = struct.unpack("<H", header_buf[4:6])[0]
        if version == 0 or version > 3:
            raise ValueError(f"Unsupported NRA format version: {version}")
            
        self.flags = struct.unpack("<H", header_buf[6:8])[0]
        self.manifest_offset = struct.unpack("<Q", header_buf[8:16])[0]
        self.manifest_size = struct.unpack("<Q", header_buf[16:24])[0]
        self.data_section_offset = struct.unpack("<Q", header_buf[24:32])[0]
        
        # Read manifest
        self._file.seek(self.manifest_offset)
        manifest_buf = self._file.read(self.manifest_size)
        if len(manifest_buf) < self.manifest_size:
            raise IOError("Manifest truncated")
            
        if not manifest_buf.startswith(MANIFEST_MAGIC_V6):
            raise ValueError("Only NRA v6 varint manifests are supported by the Pure-Python fallback reader")
            
        self.total_files = struct.unpack("<I", manifest_buf[4:8])[0]
        self.total_chunks = struct.unpack("<I", manifest_buf[8:12])[0]
        self.total_original_bytes = struct.unpack("<Q", manifest_buf[12:20])[0]
        self.total_stored_bytes = struct.unpack("<Q", manifest_buf[20:28])[0]
        self.uuid = manifest_buf[28:44]
        
        landmarks_count = struct.unpack("<I", manifest_buf[44:48])[0]
        landmarks_start = (48 + 64 - 1) // 64 * 64
        landmarks_end = landmarks_start + landmarks_count * 8
        
        self.landmarks = []
        for i in range(landmarks_count):
            off = landmarks_start + i * 8
            self.landmarks.append(struct.unpack("<Q", manifest_buf[off:off+8])[0])
            
        varint_data_size = struct.unpack("<I", manifest_buf[landmarks_end:landmarks_end+4])[0]
        varint_data_start = landmarks_end + 4
        varint_data_end = varint_data_start + varint_data_size
        
        self.varint_data = manifest_buf[varint_data_start:varint_data_end]
        string_table = manifest_buf[varint_data_end:]
        
        # Parse string table to get file names
        self._file_ids = []
        self._file_id_to_idx = {}
        
        current_idx = 0
        current_pos = 0
        while current_pos < len(string_table):
            null_pos = string_table.find(b"\x00", current_pos)
            if null_pos == -1:
                break
            file_id = string_table[current_pos:null_pos].decode("utf-8")
            if file_id:
                self._file_ids.append(file_id)
                self._file_id_to_idx[file_id] = current_idx
                current_idx += 1
            current_pos = null_pos + 1
            
        # Local decompression cache to avoid repeating Zstd decoding
        self._block_cache = collections.OrderedDict()

    def file_ids(self) -> List[str]:
        return self._file_ids

    def _get_record(self, idx: int) -> FlatFileRecord:
        """Decode and retrieve FlatFileRecord by index usinglandmarks."""
        if idx < 0 or idx >= len(self._file_ids):
            raise IndexError(f"Index {idx} out of bounds")
            
        landmark_idx = idx // 128
        local_idx = idx % 128
        
        if landmark_idx >= len(self.landmarks):
            raise IndexError("Landmark index out of bounds")
            
        pos = int(self.landmarks[landmark_idx])
        
        # Sequentially parse up to local_idx
        rec = None
        for _ in range(local_idx + 1):
            hash_bytes = self.varint_data[pos:pos+32]
            pos += 32
            
            block_offset, pos = decode_varint(self.varint_data, pos)
            inner_offset, pos = decode_varint(self.varint_data, pos)
            original_size, pos = decode_varint(self.varint_data, pos)
            compressed_size, pos = decode_varint(self.varint_data, pos)
            crc32, pos = decode_varint(self.varint_data, pos)
            flags, pos = decode_varint(self.varint_data, pos)
            string_offset, pos = decode_varint(self.varint_data, pos)
            
            rec = FlatFileRecord(
                hash_bytes, block_offset, inner_offset, original_size,
                compressed_size, crc32, flags, string_offset
            )
            
        return rec

    def _decompress_block(self, offset: int, compressed_size: int, expected_crc: int) -> bytes:
        """Decompress a solid block from the archive."""
        if offset in self._block_cache:
            self._block_cache.move_to_end(offset)
            return self._block_cache[offset]
            
        self._file.seek(offset)
        block_bytes = self._file.read(compressed_size)
        if len(block_bytes) < compressed_size:
            raise IOError("Block truncated")
            
        # Verify CRC32
        computed_crc = zlib.crc32(block_bytes) & 0xFFFFFFFF
        if computed_crc != expected_crc:
            raise ValueError(f"CRC32 mismatch for block: expected 0x{expected_crc:08X}, got 0x{computed_crc:08X}")
            
        codec_tag = block_bytes[0]
        payload = block_bytes[1:]
        
        if codec_tag == 0x00:  # Codec::None
            decompressed = payload
        elif codec_tag == 0x01:  # Codec::Zstd
            if zstd is None:
                raise ImportError(
                    "Zstd compressed block detected, but no zstandard/zstd library is installed. "
                    "Run 'pip install zstandard' to read compressed archives."
                )
            if hasattr(zstd, "decompress"):
                decompressed = zstd.decompress(payload)
            else:
                dctx = zstd.ZstdDecompressor()
                decompressed = dctx.decompress(payload)
        else:
            raise ValueError(f"Unsupported codec tag in pure-Python reader: 0x{codec_tag:02X}")
            
        # LRU cache eviction (keep up to 8 blocks in Python memory)
        if len(self._block_cache) >= 8:
            self._block_cache.popitem(last=False)
            
        self._block_cache[offset] = decompressed
        return decompressed

    def read_file(self, file_id: str) -> bytes:
        if file_id not in self._file_id_to_idx:
            raise KeyError(f"File '{file_id}' not found in archive")
        idx = self._file_id_to_idx[file_id]
        rec = self._get_record(idx)
        block = self._decompress_block(rec.block_offset, rec.compressed_size, rec.crc32)
        return block[rec.inner_offset:rec.inner_offset + rec.original_size]

    def read_file_holographic(self, file_id: str, ratio: float) -> bytes:
        raw = self.read_file(file_id)
        if ratio >= 1.0:
            return raw
        target_len = int(len(raw) * ratio)
        return raw[:target_len]

    def read_file_slice(self, file_id: str) -> Tuple[bytes, int, int]:
        if file_id not in self._file_id_to_idx:
            raise KeyError(f"File '{file_id}' not found in archive")
        idx = self._file_id_to_idx[file_id]
        return self.read_file_slice_by_index(idx)

    def read_file_slice_by_index(self, idx: int) -> Tuple[bytes, int, int]:
        rec = self._get_record(idx)
        block = self._decompress_block(rec.block_offset, rec.compressed_size, rec.crc32)
        return block, rec.inner_offset, rec.original_size

    def read_file_buffer(self, file_id: str) -> NraBuffer:
        if file_id not in self._file_id_to_idx:
            raise KeyError(f"File '{file_id}' not found in archive")
        idx = self._file_id_to_idx[file_id]
        return self.read_file_by_index_buffer(idx)

    def read_file_by_index_buffer(self, idx: int) -> NraBuffer:
        block, offset, length = self.read_file_slice_by_index(idx)
        return NraBuffer(block, offset, length)

    def release_all_memory(self):
        self._block_cache.clear()

    def set_prefetch_schedule(self, schedule_ids):
        """No-op in pure-Python fallback (prefetch is a Rust optimization)."""
        pass

    def set_decryption_key(self, key):
        """No-op in pure-Python fallback (encryption not supported)."""
        pass

    def get_decryption_key(self):
        """Return None in pure-Python fallback."""
        return None

    def __del__(self):
        if hasattr(self, "_file") and self._file:
            self._file.close()

class PurePythonBetaWriter:
    """Pure-Python writer to pack directories/datasets into valid NRA v6 archives."""
    def __init__(self, path: str, raw_mode: bool = False, zstd_level: int = 3):
        self.path = os.path.abspath(path)
        self.raw_mode = raw_mode
        self.zstd_level = zstd_level
        self._file = open(self.path, "wb")
        
        # Write dummy header (will overwrite on close)
        self._file.write(b"\x00" * HEADER_SIZE)
        
        self.records = []
        self.string_table = bytearray()
        
        # Block aggregation
        self.current_block = bytearray()
        self.block_offset = HEADER_SIZE
        
        self.total_original_bytes = 0
        self.total_stored_bytes = 0
        self.total_chunks = 0
        self.uuid = os.urandom(16)

    def write_file(self, file_id: str, data: bytes):
        """Append a file to the solid block. Compresses and flushes if block exceeds 4MB."""
        original_size = len(data)
        self.total_original_bytes += original_size
        
        # Solid Compression Block size limit = 4MB
        if len(self.current_block) + original_size > 4 * 1024 * 1024 and len(self.current_block) > 0:
            self._flush_block()
            
        inner_offset = len(self.current_block)
        self.current_block.extend(data)
        
        string_offset = len(self.string_table)
        self.string_table.extend(file_id.encode("utf-8") + b"\x00")
        
        self.records.append({
            "id": file_id,
            "original_size": original_size,
            "inner_offset": inner_offset,
            "string_offset": string_offset,
            "hash": hashlib.blake2b(data, digest_size=16).digest() + b"\x00" * 16
        })
        self.total_chunks += 1

    def _flush_block(self):
        if not self.current_block:
            return
            
        # Compress current block
        if self.raw_mode:
            codec_tag = 0x00
            compressed = bytes(self.current_block)
        else:
            if zstd is None:
                codec_tag = 0x00
                compressed = bytes(self.current_block)
            else:
                codec_tag = 0x01
                if hasattr(zstd, "compress"):
                    compressed = zstd.compress(bytes(self.current_block), self.zstd_level)
                else:
                    cctx = zstd.ZstdCompressor(level=self.zstd_level)
                    compressed = cctx.compress(bytes(self.current_block))
                    
        block_data = bytes([codec_tag]) + compressed
        crc32 = zlib.crc32(block_data) & 0xFFFFFFFF
        compressed_size = len(block_data)
        
        # Write to file
        self._file.write(block_data)
        
        # Backfill record metrics for all files in this block
        for rec in self.records:
            if "block_offset" not in rec:
                rec["block_offset"] = self.block_offset
                rec["compressed_size"] = compressed_size
                rec["crc32"] = crc32
                
        self.block_offset += compressed_size
        self.total_stored_bytes += compressed_size
        self.current_block.clear()

    def close(self):
        # Flush the final block
        self._flush_block()
        
        # Build FlatManifest and VarintManifest V6
        landmarks = []
        varint_data = bytearray()
        
        # Serialize records as LEB128 varints
        for i, rec in enumerate(self.records):
            if i % 128 == 0:
                landmarks.append(len(varint_data))
                
            # Serialize FlatFileRecord: hash (32B), block_offset (varint), inner_offset, original_size, compressed_size, crc32, flags, string_offset
            varint_data.extend(rec["hash"])
            varint_data.extend(encode_varint(rec["block_offset"]))
            varint_data.extend(encode_varint(rec["inner_offset"]))
            varint_data.extend(encode_varint(rec["original_size"]))
            varint_data.extend(encode_varint(rec["compressed_size"]))
            varint_data.extend(encode_varint(rec["crc32"]))
            varint_data.extend(encode_varint(0)) # Flags
            varint_data.extend(encode_varint(rec["string_offset"]))
            
        # Build manifest payload
        manifest = bytearray()
        manifest.extend(MANIFEST_MAGIC_V6)
        manifest.extend(struct.pack("<I", len(self.records))) # total_files
        manifest.extend(struct.pack("<I", self.total_chunks)) # total_chunks
        manifest.extend(struct.pack("<Q", self.total_original_bytes))
        manifest.extend(struct.pack("<Q", self.total_stored_bytes))
        manifest.extend(self.uuid)
        
        landmarks_count = len(landmarks)
        manifest.extend(struct.pack("<I", landmarks_count))
        
        # Align landmarks start to 64-byte boundary
        current_len = len(manifest)
        padding = (64 - (current_len % 64)) % 64
        manifest.extend(b"\x00" * padding)
        
        for landmark in landmarks:
            manifest.extend(struct.pack("<Q", landmark))
            
        varint_data_size = len(varint_data)
        manifest.extend(struct.pack("<I", varint_data_size))
        manifest.extend(varint_data)
        manifest.extend(self.string_table)
        
        # Write manifest at current offset
        manifest_offset = self.block_offset
        manifest_size = len(manifest)
        
        self._file.write(manifest)
        
        # Write final header back at 0
        self._file.seek(0)
        header = bytearray()
        header.extend(MAGIC_BYTES)
        header.extend(struct.pack("<H", 3)) # format version = 3
        header.extend(struct.pack("<H", 0)) # Flags
        header.extend(struct.pack("<Q", manifest_offset))
        header.extend(struct.pack("<Q", manifest_size))
        header.extend(struct.pack("<Q", HEADER_SIZE)) # data section offset = 32
        
        self._file.write(header)
        self._file.close()

def delta_pack(archive_path: str, new_files: List[Tuple[str, bytes]]) -> int:
    """
    Append new files incrementally to an existing NRA archive in Pure-Python.
    """
    archive_path = os.path.abspath(archive_path)
    
    # 1. If file does not exist, initialize a new archive
    if not os.path.exists(archive_path):
        writer = PurePythonBetaWriter(archive_path)
        for fid, data in new_files:
            writer.write_file(fid, data)
        writer.close()
        return len(new_files)
        
    # 2. Read existing manifest
    reader = PurePythonBetaReader(archive_path)
    
    existing_records = []
    known_hashes = {}
    for idx, file_id in enumerate(reader.file_ids()):
        rec = reader._get_record(idx)
        existing_records.append({
            "id": file_id,
            "original_size": rec.original_size,
            "inner_offset": rec.inner_offset,
            "block_offset": rec.block_offset,
            "compressed_size": rec.compressed_size,
            "crc32": rec.crc32,
            "hash": rec.hash,
            "flags": rec.flags
        })
        known_hashes[rec.hash] = existing_records[-1]

    manifest_offset = reader.manifest_offset
    total_stored_bytes = reader.total_stored_bytes
    total_original_bytes = reader.total_original_bytes
    total_chunks = reader.total_chunks
    uuid_val = reader.uuid
    
    if hasattr(reader, "_file") and reader._file:
        reader._file.close()

    # 3. Start appending to the existing file at manifest_offset
    f = open(archive_path, "rb+")
    f.seek(manifest_offset)
    f.truncate(manifest_offset)
    
    current_block = bytearray()
    block_offset = manifest_offset
    
    new_records = []
    added_count = 0
    
    for file_id, data in new_files:
        original_size = len(data)
        file_hash = hashlib.blake2b(data, digest_size=16).digest() + b"\x00" * 16
        
        if file_hash in known_hashes:
            # Deduplicated
            dup = known_hashes[file_hash]
            new_records.append({
                "id": file_id,
                "original_size": original_size,
                "inner_offset": dup["inner_offset"],
                "block_offset": dup["block_offset"],
                "compressed_size": dup["compressed_size"],
                "crc32": dup["crc32"],
                "hash": file_hash,
                "flags": dup["flags"]
            })
            total_original_bytes += original_size
            continue
            
        if len(current_block) + original_size > 4 * 1024 * 1024 and len(current_block) > 0:
            if zstd is None:
                codec_tag = 0x00
                compressed = bytes(current_block)
            else:
                codec_tag = 0x01
                if hasattr(zstd, "compress"):
                    compressed = zstd.compress(bytes(current_block), 3)
                else:
                    cctx = zstd.ZstdCompressor(level=3)
                    compressed = cctx.compress(bytes(current_block))
            block_data = bytes([codec_tag]) + compressed
            crc32 = zlib.crc32(block_data) & 0xFFFFFFFF
            compressed_size = len(block_data)
            
            f.write(block_data)
            
            for rec in new_records:
                if "block_offset" not in rec:
                    rec["block_offset"] = block_offset
                    rec["compressed_size"] = compressed_size
                    rec["crc32"] = crc32
                    
            block_offset += compressed_size
            total_stored_bytes += compressed_size
            current_block.clear()
            
        inner_offset = len(current_block)
        current_block.extend(data)
        
        new_records.append({
            "id": file_id,
            "original_size": original_size,
            "inner_offset": inner_offset,
            "hash": file_hash,
            "flags": 0
        })
        total_original_bytes += original_size
        total_chunks += 1
        added_count += 1
        
    if current_block:
        if zstd is None:
            codec_tag = 0x00
            compressed = bytes(current_block)
        else:
            codec_tag = 0x01
            if hasattr(zstd, "compress"):
                compressed = zstd.compress(bytes(current_block), 3)
            else:
                cctx = zstd.ZstdCompressor(level=3)
                compressed = cctx.compress(bytes(current_block))
        block_data = bytes([codec_tag]) + compressed
        crc32 = zlib.crc32(block_data) & 0xFFFFFFFF
        compressed_size = len(block_data)
        
        f.write(block_data)
        
        for rec in new_records:
            if "block_offset" not in rec:
                rec["block_offset"] = block_offset
                rec["compressed_size"] = compressed_size
                rec["crc32"] = crc32
                
        block_offset += compressed_size
        total_stored_bytes += compressed_size
        current_block.clear()

    all_records = existing_records + new_records
    all_records.sort(key=lambda x: x["id"])
    
    string_table = bytearray()
    string_offsets = []
    for rec in all_records:
        string_offsets.append(len(string_table))
        string_table.extend(rec["id"].encode("utf-8") + b"\x00")
        
    landmarks = []
    varint_data = bytearray()
    
    for i, rec in enumerate(all_records):
        if i % 128 == 0:
            landmarks.append(len(varint_data))
            
        varint_data.extend(rec["hash"])
        varint_data.extend(encode_varint(rec["block_offset"]))
        varint_data.extend(encode_varint(rec["inner_offset"]))
        varint_data.extend(encode_varint(rec["original_size"]))
        varint_data.extend(encode_varint(rec["compressed_size"]))
        varint_data.extend(encode_varint(rec["crc32"]))
        varint_data.extend(encode_varint(rec["flags"]))
        varint_data.extend(encode_varint(string_offsets[i]))
        
    manifest = bytearray()
    manifest.extend(MANIFEST_MAGIC_V6)
    manifest.extend(struct.pack("<I", len(all_records)))
    manifest.extend(struct.pack("<I", total_chunks))
    manifest.extend(struct.pack("<Q", total_original_bytes))
    manifest.extend(struct.pack("<Q", total_stored_bytes))
    manifest.extend(uuid_val)
    
    landmarks_count = len(landmarks)
    manifest.extend(struct.pack("<I", landmarks_count))
    
    current_len = len(manifest)
    padding = (64 - (current_len % 64)) % 64
    manifest.extend(b"\x00" * padding)
    
    for landmark in landmarks:
        manifest.extend(struct.pack("<Q", landmark))
        
    varint_data_size = len(varint_data)
    manifest.extend(struct.pack("<I", varint_data_size))
    manifest.extend(varint_data)
    manifest.extend(string_table)
    
    new_manifest_offset = block_offset
    manifest_size = len(manifest)
    
    f.write(manifest)
    
    f.seek(0)
    header = bytearray()
    header.extend(MAGIC_BYTES)
    header.extend(struct.pack("<H", 3))
    header.extend(struct.pack("<H", 0))
    header.extend(struct.pack("<Q", new_manifest_offset))
    header.extend(struct.pack("<Q", manifest_size))
    header.extend(struct.pack("<Q", HEADER_SIZE))
    
    f.write(header)
    f.close()
    
    return added_count

def mock_nra_module():
    """Inject mock classes into sys.modules under the name 'nra'."""
    class MockNraModule:
        BetaArchive = PurePythonBetaReader
        NraBuffer = NraBuffer
        delta_pack = delta_pack
        
        @staticmethod
        def optimize_archive_hot(input_path, output_path, hot_files):
            reader = PurePythonBetaReader(input_path)
            writer = PurePythonBetaWriter(output_path)
            for file_id in reader.file_ids():
                data = reader.read_file(file_id)
                writer.write_file(file_id, data)
            writer.close()
        
        class MarkovChainPredictor:
            def __init__(self):
                self.transitions = {}
                self.last_file_id = None
            def observe(self, file_id):
                if self.last_file_id is not None:
                     counts = self.transitions.setdefault(self.last_file_id, {})
                     counts[file_id] = counts.get(file_id, 0) + 1
                self.last_file_id = file_id
            def predict(self, last_file_id, top_k):
                counts = self.transitions.get(last_file_id, {})
                sorted_keys = sorted(counts.keys(), key=lambda k: counts[k], reverse=True)
                return sorted_keys[:top_k]
            def reset(self):
                self.last_file_id = None
        
        MarkovChainPredictor = MarkovChainPredictor
        
        class DeterministicSampler:
            """Pure-Python fallback for the Rust DeterministicSampler."""
            def __init__(self, seed, total_size):
                self._seed = seed
                self._total_size = total_size

            def permutation(self, epoch):
                """Return the deterministic global permutation for an epoch."""
                import random as _rnd
                rng = _rnd.Random(self._seed + epoch)
                indices = list(range(self._total_size))
                rng.shuffle(indices)
                return indices

            @staticmethod
            def _validate_shard_args(rank, world_size):
                if world_size <= 0:
                    raise ValueError("world_size must be greater than zero")
                if rank < 0 or rank >= world_size:
                    raise ValueError(
                        f"rank {rank} is outside world_size {world_size}"
                    )

            def shard(self, epoch, rank, world_size):
                """Return deterministic shard of indices for given rank."""
                self._validate_shard_args(rank, world_size)
                return self.permutation(epoch)[rank::world_size]

            def shard_block_window(self, epoch, rank, world_size, window_size, files_per_block):
                """Block-window shuffle fallback matching the logic of Rust implementation."""
                self._validate_shard_args(rank, world_size)
                if window_size <= 0 or files_per_block <= 0:
                    raise ValueError(
                        "window_size and files_per_block must be greater than zero"
                    )
                import random as _rnd
                rng = _rnd.Random(self._seed + epoch)
                total = self._total_size
                if total == 0 or files_per_block == 0 or window_size == 0:
                    indices = list(range(total))
                    return indices[rank::world_size]
                block_count = (total + files_per_block - 1) // files_per_block
                block_order = list(range(block_count))
                for window_start in range(0, block_count, window_size):
                    window_end = min(window_start + window_size, block_count)
                    for i in range(window_end - 1, window_start, -1):
                        j = rng.randint(window_start, i)
                        block_order[i], block_order[j] = block_order[j], block_order[i]
                result = []
                for block_idx in block_order:
                    start = block_idx * files_per_block
                    end = min(start + files_per_block, total)
                    indices = list(range(start, end))
                    rng.shuffle(indices)
                    result.extend(indices)
                return result[rank::world_size]
        
        DeterministicSampler = DeterministicSampler
        
        class GpuDirectBuffer:
            """Dummy GpuDirectBuffer for non-GPU platforms."""
            def __init__(self, size, device_id):
                self._size = size
                self._device_id = device_id
            def is_gpu_mapped(self):
                return False
        
        GpuDirectBuffer = GpuDirectBuffer
        
        class EbpfPrefetcher:
            """Dummy eBPF Prefetcher for non-Linux platforms."""
            def __init__(self):
                self._running = False
            def register_archive(self, fd, size):
                pass
            def start_polling(self, callback):
                self._running = True
            def stop(self):
                self._running = False
        
        EbpfPrefetcher = EbpfPrefetcher
        
        class CloudArchive:
            def __init__(self, url):
                raise NotImplementedError("CloudArchive is not supported in the Pure-Python fallback.")
                
        class BetaWriter:
            def __init__(self):
                self.raw_mode = False
                self.zstd_level = 3
                self.files = []
                self.hot_files = set()
            def set_raw_mode(self, val):
                self.raw_mode = val
            def set_zstd_level(self, val):
                self.zstd_level = val
            def set_varint_manifest(self, val):
                pass
            def set_name(self, name):
                pass
            def set_hot_files(self, files):
                self.hot_files = set(files)
            def add_file(self, file_id, data):
                self.files.append((file_id, data))
            def save(self, path):
                writer = PurePythonBetaWriter(path, raw_mode=self.raw_mode, zstd_level=self.zstd_level)
                for fid, data in self.files:
                    writer.write_file(fid, data)
                writer.close()
                
    sys.modules["nra"] = MockNraModule

