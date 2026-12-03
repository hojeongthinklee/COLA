"""Runtime overhead per read method (run_overhead.sh, 2026-11-12): CPU and GPU utilization and round latency over the
decoding window. CPU from per-thread utime + stime ticks (100 Hz) at window start / end; GPU busy = sum of per-second kgsl
gpubusy busy / total; rounds = RND wall_ms differences inside the window.
Usage: python scripts/host/overhead_summary.py [--s25] [cond ...]   (dirs in results/overhead_<8650|s25>/<cond>)"""
import glob, os, re, statistics, sys

ARGS = [a for a in sys.argv[1:] if a != "--s25"]
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results",
                 "overhead_s25" if "--s25" in sys.argv else "overhead_8650")


def snap(path):
    lines = open(path).read().split("\n")
    sysv = list(map(int, lines[0].split()[1:]))
    th = {}
    for ln in lines[1:]:
        if ln.strip():
            tid, name, u, s = ln.split()
            th[tid] = (name, int(u), int(s))
    return sysv, th


for c in ARGS or sorted(os.listdir(R)):
    d = os.path.join(R, c)
    out = open(os.path.join(d, "out.txt")).read()
    m = re.search(r"window uptime ([\d.]+) ([\d.]+) epoch_ms (\d+) (\d+)", out)
    secs = float(m.group(2)) - float(m.group(1))
    e0, e1 = int(m.group(3)), int(m.group(4))
    (s0, t0), (s1, t1) = snap(os.path.join(d, "cpu0.txt")), snap(os.path.join(d, "cpu1.txt"))
    ds = [b - a for a, b in zip(s0, s1)]
    tot, idle = sum(ds[:8]), ds[3] + ds[4]
    print(f"\n{c}: window {secs:.1f} s, {out.split()[1]}")
    proc = 0
    for tid, (name, u, s) in t1.items():
        u0, s0_ = t0.get(tid, (name, 0, 0))[1:]
        du, dst = u - u0, s - s0_
        proc += du + dst
        if du + dst:
            print(f"  thread {tid:>6} {name:<16} user {du / secs:5.1f} %  sys {dst / secs:5.1f} %  (of one core)")
    print(f"  LLM process {proc / secs:5.1f} % of one core = {proc / tot * 100:4.1f} % of all 8 cores; "
          f"system busy (all processes) {(tot - idle) / tot * 100:4.1f} %, iowait {ds[4] / tot * 100:4.1f} %")
    busy = total = 0; clk = []; last = None
    rows = [ln.split() for ln in open(os.path.join(d, "gpu.csv"))]
    s25 = len(rows[0]) == 6   # S25: kgsl gpuclk unreadable (empty) -> uptime busy total gpu_busy% gpu_clock gpu_max_clock
    for f in rows:   # gpubusy = last ~1 s window, refreshed ~1/s: count each window once
        clk.append(int(f[4]) if s25 else int(f[3]) / 1e6)
        if int(f[2]) and f[1:3] != last:
            busy += int(f[1]); total += int(f[2])
        last = f[1:3]
    if total:
        print(f"  GPU busy {busy / total * 100:4.1f} % (kgsl)  (clock mean {statistics.mean(clk):.0f} MHz, min {min(clk):.0f}, max {max(clk):.0f})")
    if s25:
        print(f"  GPU busy {statistics.mean(int(f[3]) for f in rows):4.1f} % (gpu_busy node, per sample); cap min {min(int(f[5]) for f in rows)} MHz")
    log = glob.glob(os.path.join(d, "llm_*.log"))[0]
    w = [(int(a), int(b), int(t)) for a, b, t in re.findall(r"RND wall_ms=(\d+) rounds=(\d+) tok=(\d+)", open(log, encoding="utf-8", errors="replace").read())]
    w = [x for x in w if e0 <= x[0] <= e1]
    lat = [b[0] - a[0] for a, b in zip(w, w[1:])]
    print(f"  rounds {len(lat)}: mean {statistics.mean(lat):.1f} ms, median {statistics.median(lat):.1f}, "
          f"tokens {w[-1][2] - w[0][2]} ({(w[-1][2] - w[0][2]) / (w[-1][0] - w[0][0]) * 1000:.2f} tok/s)")
