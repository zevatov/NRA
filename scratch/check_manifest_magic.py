import os
import struct

path = "/tmp/nra_delta_varint.nra"
if not os.path.exists(path):
    # Try temp dir in macOS
    import tempfile
    path = os.path.join(tempfile.gettempdir(), "nra_delta_varint.nra")

if not os.path.exists(path):
    print("Archive not found at standard temp locations!")
    exit(1)

print(f"Archive path: {path}")
print(f"File size: {os.path.getsize(path)} bytes")

with open(path, "rb") as f:
    header_data = f.read(32)
    magic, version, manifest_offset, manifest_size, data_section_offset = struct.unpack("<4sIQQQ", header_data)
    print(f"Header:")
    print(f"  Magic: {magic}")
    print(f"  Version: {version}")
    print(f"  Manifest Offset: {manifest_offset}")
    print(f"  Manifest Size: {manifest_size}")
    print(f"  Data Section Offset: {data_section_offset}")

    # Read manifest
    f.seek(manifest_offset)
    manifest_bytes = f.read(manifest_size)
    print(f"Manifest Magic: {manifest_bytes[:4]}")

    if manifest_bytes.startswith(b"NRA\x06"):
        # Decode VarintManifest summary
        total_files = struct.unpack("<I", manifest_bytes[4:8])[0]
        total_chunks = struct.unpack("<I", manifest_bytes[8:12])[0]
        total_original_bytes = struct.unpack("<Q", manifest_bytes[12:20])[0]
        total_stored_bytes = struct.unpack("<Q", manifest_bytes[20:28])[0]
        uuid = manifest_bytes[28:44]
        landmarks_count = struct.unpack("<I", manifest_bytes[44:48])[0]
        print(f"VarintManifest Summary:")
        print(f"  Total Files: {total_files}")
        print(f"  Total Chunks: {total_chunks}")
        print(f"  Total Original Bytes: {total_original_bytes}")
        print(f"  Total Stored Bytes: {total_stored_bytes}")
        print(f"  Landmarks Count: {landmarks_count}")

        # Decode landmarks
        landmarks_start = (48 + 64 - 1) // 64 * 64
        landmarks = []
        for i in range(landmarks_count):
            offset = landmarks_start + i * 8
            landmarks.append(struct.unpack("<Q", manifest_bytes[offset:offset+8])[0])
        print(f"  Landmarks: {landmarks}")

        landmarks_end = landmarks_start + landmarks_count * 8
        varint_data_size = struct.unpack("<I", manifest_bytes[landmarks_end:landmarks_end+4])[0]
        print(f"  Varint Data Size: {varint_data_size}")

        varint_data_start = landmarks_end + 4
        varint_data = manifest_bytes[varint_data_start : varint_data_start + varint_data_size]
        print(f"  Varint Data Length: {len(varint_data)}")

        # Decode string table
        string_table = manifest_bytes[varint_data_start + varint_data_size:]
        print(f"  String Table: {string_table}")

        # Helper to decode LEB128
        def decode_leb128(data, pos):
            val = 0
            shift = 0
            while True:
                byte = data[pos]
                pos += 1
                val |= (byte & 0x7F) << shift
                if not (byte & 0x80):
                    break
                shift += 7
            return val, pos

        pos = 0
        records = []
        for i in range(total_files):
            start_pos = pos
            hash_val = varint_data[pos:pos+32]
            pos += 32
            block_offset, pos = decode_leb128(varint_data, pos)
            inner_offset, pos = decode_leb128(varint_data, pos)
            original_size, pos = decode_leb128(varint_data, pos)
            compressed_size, pos = decode_leb128(varint_data, pos)
            crc32, pos = decode_leb128(varint_data, pos)
            flags, pos = decode_leb128(varint_data, pos)
            string_offset, pos = decode_leb128(varint_data, pos)
            end_pos = pos

            records.append({
                "hash": hash_val.hex()[:8] + "...",
                "block_offset": block_offset,
                "inner_offset": inner_offset,
                "original_size": original_size,
                "compressed_size": compressed_size,
                "crc32": crc32,
                "flags": flags,
                "string_offset": string_offset,
                "raw_bytes": varint_data[start_pos:end_pos].hex()
            })
        print(f"Records:")
        for r in records:
            print(f"  {r}")
