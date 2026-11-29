"""Summarises a split experiment log: speed per configuration over repeats.

  python3 -I python/analyze.py results/<log>
"""
import re
import statistics as st
import sys
from pathlib import Path

speed, exact, times, errors = {}, {}, {}, []
for line in Path(sys.argv[1]).read_text().splitlines():
    f = line.split(",")
    if f[0] in ("SPEED", "EXACT", "TIMES"):
        shape, kv, _ = f[1].split("-")
        key = (kv, shape)
    if f[0] == "SPEED":
        fields = dict(x.split("=") for x in f[2:])
        speed.setdefault(key, []).append(fields)
    elif f[0] == "EXACT":
        same, total = map(int, re.match(r"identical=(\d+)/(\d+)", f[2]).groups())
        t = exact.setdefault(key, [0, 0])
        t[0] += same
        t[1] += total
    elif f[0] == "TIMES":
        for pos, us in enumerate(f[4].split()):
            times.setdefault(key, {}).setdefault(pos // 50, []).append(int(us) / 1000)
    elif f[0] == "ERROR":
        errors.append(line)

print("kv   configuration runs  tok/s mean     sd  speed-up  identical   retransmits")
for (kv, shape), runs in sorted(speed.items(), key=lambda i: (i[0][0] != "f32", i[0][1] != "local")):
    values = [float(r["tokens_per_s"]) for r in runs]
    base = st.mean(float(r["tokens_per_s"]) for r in speed[(kv, "local")])
    sd = st.stdev(values) if len(values) > 1 else float("nan")
    same = "-" if (kv, shape) not in exact else "%d/%d" % tuple(exact[(kv, shape)])
    resent = sum(int(r.get("retransmits", 0)) for r in runs)
    print(f"{kv:4} {shape:13} {len(values):4} {st.mean(values):11.3f} {sd:6.3f} "
          f"{st.mean(values) / base:8.2f}x  {same:>10} {resent:8}")
print("\nmean ms per token by position (blocks of 50)")
for key, blocks in sorted(times.items()):
    print(f"{key[0]:4} {key[1]:13}", " ".join(f"{st.mean(v):7.1f}" for _, v in sorted(blocks.items())))
for e in errors:
    print(e)
