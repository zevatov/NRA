"""
Pure-Python Reader/Writer tests for NRA archives.

Verifies write→read roundtrip, CRC32 integrity validation,
and LEB128 varint encoding/decoding correctness.
"""

import os
import sys
import struct
import zlib
import tempfile
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nra_datasets.pure_python_reader import (
    PurePythonBetaWriter,
    PurePythonBetaReader,
    NraBuffer,
    encode_varint,
    decode_varint,
)


# ──────────────────────────── Fixtures ────────────────────────────


@pytest.fixture
def roundtrip_archive(tmp_path):
    """
    Create a small archive with known data and return (path, expected_data_dict).
    Uses raw_mode=True to avoid zstd dependency in tests.
    """
    archive_path = str(tmp_path / "roundtrip.nra")
    test_data = {}
    writer = PurePythonBetaWriter(archive_path, raw_mode=True)
    for i in range(10):
        fid = f"item_{i:03d}.dat"
        # Deterministic content per file
        data = bytes([i] * (100 + i * 10))
        writer.write_file(fid, data)
        test_data[fid] = data
    writer.close()
    return archive_path, test_data


# ─────────── Writer → Reader Roundtrip Tests ──────────────────────


class TestPurePythonRoundtrip:
    """Write files with PurePythonBetaWriter, read back with PurePythonBetaReader."""

    def test_file_ids_match(self, roundtrip_archive):
        """Reader must list exactly the same file IDs that were written."""
        path, test_data = roundtrip_archive
        reader = PurePythonBetaReader(path)
        assert set(reader.file_ids()) == set(test_data.keys())

    def test_content_matches(self, roundtrip_archive):
        """Each file read back must match its original bytes exactly."""
        path, test_data = roundtrip_archive
        reader = PurePythonBetaReader(path)
        for fid, expected in test_data.items():
            actual = reader.read_file(fid)
            assert actual == expected, f"Content mismatch for {fid}"

    def test_holographic_read(self, roundtrip_archive):
        """read_file_holographic with ratio < 1.0 must return a prefix."""
        path, test_data = roundtrip_archive
        reader = PurePythonBetaReader(path)
        fid = list(test_data.keys())[0]
        full = reader.read_file(fid)
        half = reader.read_file_holographic(fid, 0.5)
        expected_len = int(len(full) * 0.5)
        assert len(half) == expected_len
        assert half == full[:expected_len]

    def test_nrabuffer_read(self, roundtrip_archive):
        """read_file_buffer must return an NraBuffer with correct content."""
        path, test_data = roundtrip_archive
        reader = PurePythonBetaReader(path)
        fid = list(test_data.keys())[0]
        buf = reader.read_file_buffer(fid)
        assert isinstance(buf, NraBuffer)
        assert buf.to_bytes() == test_data[fid]
        assert len(buf) == len(test_data[fid])

    def test_single_file_archive(self, tmp_path):
        """Edge case: archive with exactly one file."""
        path = str(tmp_path / "single.nra")
        data = b"only_one_file_content"
        writer = PurePythonBetaWriter(path, raw_mode=True)
        writer.write_file("solo.bin", data)
        writer.close()

        reader = PurePythonBetaReader(path)
        assert reader.file_ids() == ["solo.bin"]
        assert reader.read_file("solo.bin") == data

    def test_empty_data_file(self, tmp_path):
        """Edge case: file with zero-length content."""
        path = str(tmp_path / "empty_data.nra")
        writer = PurePythonBetaWriter(path, raw_mode=True)
        writer.write_file("empty.bin", b"")
        writer.write_file("notempty.bin", b"abc")
        writer.close()

        reader = PurePythonBetaReader(path)
        assert reader.read_file("empty.bin") == b""
        assert reader.read_file("notempty.bin") == b"abc"

    def test_large_block_split(self, tmp_path):
        """Files exceeding 4MB solid block boundary must still roundtrip correctly."""
        path = str(tmp_path / "large.nra")
        writer = PurePythonBetaWriter(path, raw_mode=True)
        # Write enough to trigger at least one block flush (>4MB)
        big_data = os.urandom(3 * 1024 * 1024)  # 3MB
        writer.write_file("big1.bin", big_data)
        small_data = os.urandom(256)
        writer.write_file("small.bin", small_data)
        big_data2 = os.urandom(2 * 1024 * 1024)  # 2MB — will trigger flush
        writer.write_file("big2.bin", big_data2)
        writer.close()

        reader = PurePythonBetaReader(path)
        assert reader.read_file("big1.bin") == big_data
        assert reader.read_file("small.bin") == small_data
        assert reader.read_file("big2.bin") == big_data2


# ─────────────── CRC Validation Tests ─────────────────────────────


class TestCrcValidation:
    """Verify that CRC32 mismatches are detected on read."""

    def test_corrupted_block_raises_error(self, roundtrip_archive):
        """
        Flip a byte in the data section of the archive file.
        Reading the corrupted file must raise a ValueError (CRC mismatch).
        """
        path, test_data = roundtrip_archive

        # Read the header to find data_section_offset
        with open(path, "rb") as f:
            header = f.read(32)
        data_offset = struct.unpack("<Q", header[24:32])[0]

        # Corrupt a byte in the data section
        with open(path, "r+b") as f:
            f.seek(data_offset + 5)
            original_byte = f.read(1)
            f.seek(data_offset + 5)
            f.write(bytes([(original_byte[0] ^ 0xFF)]))

        reader = PurePythonBetaReader(path)
        # Clear any cached blocks
        reader._block_cache.clear()

        fid = reader.file_ids()[0]
        with pytest.raises(ValueError, match="CRC32 mismatch"):
            reader.read_file(fid)

    def test_valid_archive_no_crc_error(self, roundtrip_archive):
        """Uncorrupted archive must read without CRC errors."""
        path, test_data = roundtrip_archive
        reader = PurePythonBetaReader(path)
        for fid in reader.file_ids():
            # Must not raise
            _ = reader.read_file(fid)


# ─────────────── LEB128 Varint Tests ──────────────────────────────


class TestVarintEncoding:
    """Verify LEB128 unsigned varint encode/decode correctness."""

    @pytest.mark.parametrize("value", [0, 1, 127, 128, 255, 256, 16383, 16384, 2**21 - 1, 2**21, 2**28, 2**35, 2**63 - 1])
    def test_roundtrip(self, value):
        """encode_varint → decode_varint must return the original value."""
        encoded = encode_varint(value)
        decoded, end_pos = decode_varint(encoded, 0)
        assert decoded == value
        assert end_pos == len(encoded)

    def test_single_byte_values(self):
        """Values 0–127 must encode to exactly 1 byte."""
        for v in [0, 1, 63, 127]:
            encoded = encode_varint(v)
            assert len(encoded) == 1
            assert encoded[0] == v

    def test_two_byte_boundary(self):
        """Value 128 must encode to exactly 2 bytes."""
        encoded = encode_varint(128)
        assert len(encoded) == 2
        decoded, _ = decode_varint(encoded, 0)
        assert decoded == 128

    def test_multibyte_large(self):
        """Large values must encode to multiple bytes and decode correctly."""
        val = 1_000_000_000
        encoded = encode_varint(val)
        assert len(encoded) > 1
        decoded, _ = decode_varint(encoded, 0)
        assert decoded == val

    def test_decode_with_offset(self):
        """decode_varint must work at arbitrary offsets within a buffer."""
        buf = b"\x00" * 5 + encode_varint(42) + b"\xFF" * 3
        decoded, pos = decode_varint(buf, 5)
        assert decoded == 42

    def test_truncated_varint_raises(self):
        """Truncated varint data must raise EOFError."""
        # Encode a multi-byte varint and truncate it
        encoded = encode_varint(100000)
        truncated = encoded[:1]  # Only first byte (continuation bit set)
        if truncated[0] & 0x80:
            with pytest.raises(EOFError):
                decode_varint(truncated, 0)

    def test_zero_encodes_to_single_zero_byte(self):
        """Zero must encode to a single 0x00 byte."""
        assert encode_varint(0) == b"\x00"
