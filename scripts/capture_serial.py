"""Records one complete result block ("=== name" to "=== done") from a board.

  python capture_serial.py <port> <output file> [timeout seconds]
Every line is also appended to <output file>.raw as it arrives, so that crashes
and partial runs can be inspected. Reconnects if the serial link drops.
"""
import sys
import time

import serial

port, out = sys.argv[1], sys.argv[2]
end = time.time() + float(sys.argv[3] if len(sys.argv) > 3 else 560)
lines, on, link, partial = [], False, None, b""
with open(out + ".raw", "w") as raw:
    while time.time() < end:
        try:
            if link is None:
                link = serial.Serial(port, 115200, timeout=1)
            partial += link.readline()
        except (serial.SerialException, OSError) as error:
            raw.write(f"# serial link dropped: {error}\n")
            link, partial = None, b""
            time.sleep(1)
            continue
        if not partial.endswith(b"\n"):
            continue  # a long line can span several read timeouts
        line = partial.decode(errors="replace").strip()
        partial = b""
        raw.write(line + "\n")
        raw.flush()
        if line.startswith("===") and not line.startswith("=== done"):
            on, lines = True, []
        if on and line:
            lines.append(line)
            print(line, flush=True)
            if line.startswith("=== done"):
                break
    else:
        sys.exit("timed out")
open(out, "w").write("\n".join(lines) + "\n")
