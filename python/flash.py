"""Builds the 4 KiB trailer sector that records the model length for the board.

  python3 -I python/flash.py build/stories260K.tlm build/stories260K.len
Flash the model at the partition offset and the trailer at 0xfff000 (its end).
Pass the partition size as a third argument if it is not the engine default.
"""
import struct
import sys
from pathlib import Path

PARTITION_BYTES = int(sys.argv[3], 0) if len(sys.argv) > 3 else 0xCF0000  # see partitions.csv
size = Path(sys.argv[1]).stat().st_size
assert size <= PARTITION_BYTES - 4096, "model larger than the partition"
Path(sys.argv[2]).write_bytes(b"\xff" * 4092 + struct.pack("<I", size))
print(f"model is {size:,} bytes")
