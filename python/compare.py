"""Compares engine predictions (PC or board log) with the Python reference.

Both are fed the same tokens. Exact equality is not expected: float32 rounding
can flip an int8 value that falls on a .5 boundary. A run passes if at least 99%
of predicted tokens agree and the mean difference of the top logit is below 0.05.

  python3 -I python/compare.py build/stories260K.ref.json <log> [name filter]
"""
import json
import sys
from pathlib import Path

cases = json.loads(Path(sys.argv[1]).read_text())
runs = {}
only = sys.argv[3] if len(sys.argv) > 3 else ""  # keep runs whose name contains this
for line in Path(sys.argv[2]).read_text().splitlines():
    f = line.split(",")
    if f[0] in ("TOP", "LOGITS") and only in f[1]:  # KIND,memory,cores,case,values
        run = runs.setdefault((f[1], f[2], int(f[3])), {})
        run[f[0]] = [float(v) for v in f[4].split()]

totals = {}
for (memory, cores, i), run in runs.items():
    ref = cases[i]
    assert len(run["TOP"]) == len(ref["top"]) == len(run["LOGITS"]), "incomplete log"
    agree = sum(int(a) == b for a, b in zip(run["TOP"], ref["top"]))
    diffs = [abs(a - b) for a, b in zip(run["LOGITS"], ref["best_logit"])]
    t = totals.setdefault((memory, cores), [0, 0, []])
    t[0] += agree
    t[1] += len(ref["top"])
    t[2] += diffs

failures = 0
for (memory, cores), (agree, n, diffs) in sorted(totals.items()):
    mean = sum(diffs) / n
    ok = agree / n >= 0.99 and mean < 0.05
    failures += not ok
    print(f"{memory:6} cores={cores} same_token={agree}/{n} ({100 * agree / n:.2f}%) "
          f"logit_diff mean={mean:.5f} max={max(diffs):.5f} {'PASS' if ok else 'FAIL'}")
if not runs:
    sys.exit("no results found in log")
sys.exit(1 if failures else 0)
