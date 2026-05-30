import os
import tempfile
import struct

temp_dir = tempfile.gettempdir()
flat_path = os.path.join(temp_dir, "benchmark_flat.nra")
varint_path = os.path.join(temp_dir, "benchmark_varint.nra")

for name, path in [("Flat (V5)", flat_path), ("Varint (V6)", varint_path)]:
    if not os.path.exists(path):
        print(f"{name} not found at {path}")
        continue
    
    print(f"\n=========================================")
    print(f"Archive: {name}")
    print(f"Path: {path}")
    print(f"File Size: {os.path.getsize(path)} bytes")
    
    with open(path, "rb") as f:
        header = f.read(32)
        magic, version, manifest_offset, manifest_size, data_offset = struct.unpack("<4sIQQQ", header)
        print(f"Header:")
        print(f"  Magic: {magic}")
        print(f"  Version: {version}")
        print(f"  Manifest Offset: {manifest_offset}")
        print(f"  Manifest Size: {manifest_size}")
        print(f"  Data Section Offset: {data_offset}")
        
        f.seek(manifest_offset)
        manifest_bytes = f.read(manifest_size)
        print(f"Manifest Magic: {manifest_bytes[:4]}")
        print(f"Manifest length: {len(manifest_bytes)}")
