"""LLM side of the app-latency runs (2026-10-30): per condition, flash read bandwidth and decode speed of the LLM
(a) over the whole op phase (first op start -> last op end) and (b) inside the app op windows only.
Inputs in <dir>: ops.csv (mono ms + wall ms per op), tl_<cond>.csv (GGML_OPENCL_STREAM_TIMELINE, host-clock "wread" rows,
one per streamed layer read, us), llm_<cond>.log (LLAMA_ROUND_LOG "RND wall_ms=.. rounds=.. tok=..").
The phase is cut at the last timeline event (chunked flush; the killed LLM loses its tail). A layer read is LAYER_MB; a read that straddles a window edge counts in proportion to its overlap.
Usage: python scripts/host/app18_llm_bw.py <dir> [layer MiB, default 54.1]
"""
import csv
import os
import re
import sys

d = sys.argv[1]
LAYER_MB = float(sys.argv[2]) if len(sys.argv) > 2 else 54.1   # MiB: the runtime's "MB" is 2**20 bytes
GB = 1.048576 / 1000   # MiB -> GB (1e9 bytes)
ops = list(csv.DictReader(open(os.path.join(d, "ops.csv"))))
conds = list(dict.fromkeys(o["cond"] for o in ops))


def overlap(a, b, lo, hi):
    return max(0, min(b, hi) - max(a, lo))


print(f"{'cond':6s} {'phase_s':>7s} {'GB/s':>6s} {'busy%':>6s} {'tok/s':>6s} {'rnd_ms':>7s} | {'op GB/s':>7s} {'op busy%':>8s}")
for c in conds:
    oc = [o for o in ops if o["cond"] == c]
    m0, m1 = int(oc[0]["mono0"]) * 1000, int(oc[-1]["mono1"]) * 1000          # us
    w0, w1 = int(oc[0]["wall0"]), int(oc[-1]["wall1"])                          # ms
    tl = os.path.join(d, f"tl_{c}.csv")
    reads = []
    if os.path.exists(tl):
        rows = [r for r in csv.reader(open(tl)) if r]
        reads = [(int(r[2]), int(r[3])) for r in rows if r[0] == "wread"]
        # the timeline is flushed in chunks, so a killed LLM loses its tail: cut the phase at the last logged event
        m1 = min(m1, max(int(r[3]) if r[0] == "wread" else int(r[2]) for r in rows))
    def bw(lo, hi):
        busy = sum(overlap(a, b, lo, hi) for a, b in reads)
        mb = sum(LAYER_MB * overlap(a, b, lo, hi) / (b - a) for a, b in reads if b > a)
        return mb, busy
    mb, busy = bw(m0, m1)
    span = m1 - m0
    omb = obusy = ospan = 0
    for o in oc:
        lo, hi = int(o["mono0"]) * 1000, int(o["mono1"]) * 1000
        if hi > m1:
            continue
        x, y = bw(lo, hi); omb += x; obusy += y; ospan += hi - lo
    rnd = []
    log = os.path.join(d, f"llm_{c}.log")
    if os.path.exists(log):
        rnd = [tuple(map(int, m.groups())) for m in
               (re.match(r"RND wall_ms=(\d+) rounds=(\d+) tok=(\d+)", l) for l in open(log, errors="replace")) if m]
    inw = [r for r in rnd if w0 <= r[0] <= w1]
    if len(inw) >= 2:
        tps = (inw[-1][2] - inw[0][2]) / ((inw[-1][0] - inw[0][0]) / 1000)
        rms = (inw[-1][0] - inw[0][0]) / (inw[-1][1] - inw[0][1])
        tps_s, rms_s = f"{tps:6.2f}", f"{rms:7.0f}"
    else:
        tps_s, rms_s = f"{'-':>6s}", f"{'-':>7s}"
    print(f"{c:6s} {span/1e6:7.1f} {mb*GB/(span/1e6):6.2f} {100*busy/span:6.0f} {tps_s} {rms_s} | "
          f"{omb*GB/(ospan/1e6):7.2f} {100*obusy/ospan:8.0f}")
