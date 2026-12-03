"""Companion-read conditions (k2_comp500 / 2000 / 5000): is a stuck probe read released when another read arrives?

  python companion.py results/seq_b

Every probe read (primary) is followed, companion_us later, by a second 4 KiB read from another thread (companion).
From the per-read dump in probe.txt:
  pending   = primaries still not complete when the companion was issued
  released  = of those, completed within 1.0 ms after the companion was issued
"""
import glob, re, statistics as st, sys
from pathlib import Path

root = Path(sys.argv[1])
BINS = [0, 0.5, 1, 2, 5, 10, 20, 1e9]
print('delay  rep  primaries  primary >5ms   primary ms histogram [<0.5, <1, <2, <5, <10, <20, more]   pending  released<1.0ms   median ms after companion   companion >5ms')
for d in (500, 2000, 5000):
    for f in sorted(glob.glob(str(root / f'r*_k2_comp{d}' / 'probe.txt'))):
        P = {}
        for m in re.finditer(r'(?:P|SLOW) batch=(\d+) i=(\d) start_mono_ns=(\d+) dur_ms=([\d.]+)', Path(f).read_text(errors='replace')):
            P.setdefault(int(m[1]), {})[int(m[2])] = (int(m[3]), float(m[4]))
        both = [v for v in P.values() if 0 in v and 1 in v]
        pr = [v[0][1] for v in both]; co = [v[1][1] for v in both]
        # time from the companion's issue to the primary's completion; positive = primary was still pending
        after = [v[0][1] - (v[1][0] - v[0][0]) / 1e6 for v in both]
        pend = [x for x in after if x > 0]
        h = [sum(1 for x in pr if BINS[i] <= x < BINS[i + 1]) for i in range(len(BINS) - 1)]
        print(f"{d:5d}  {Path(f).parent.name[:2]}   {len(pr):8d}  {sum(1 for x in pr if x > 5):6d} ({100 * sum(1 for x in pr if x > 5) / len(pr):4.1f} %)  {str(h):52s} "
              f"{len(pend):7d}  {sum(1 for x in pend if x < 1.0):6d} ({100 * sum(1 for x in pend if x < 1.0) / max(1, len(pend)):3.0f} %)   {st.median(pend) if pend else 0:10.2f}"
              f"               {sum(1 for x in co if x > 5):6d} ({100 * sum(1 for x in co if x > 5) / len(co):4.1f} %)")
