"""Step 4 read-time criterion (2026-10-28): per run of run_pipe_wread.sh, the weight read time per layer from the runtime
timeline ("wread" rows: kind,layer,t0_us,t1_us). Layers differ in size (layers 0-3 hold Q4_1 ffn_down), so runs are
compared layer by layer: ratio = single pread's median read time / window's median read time, per layer, then the
median over layers (= effective bandwidth relative to the single pread). Reference = mean of the first and last single.
Usage: wread_check.py <dir with N_<reader>.csv and out.txt>"""
import csv, glob, os, re, statistics, sys

d = sys.argv[1]
runs = {}
for p in sorted(glob.glob(os.path.join(d, "*.csv"))):
    name = os.path.basename(p)[:-4]
    per = {}
    for row in csv.reader(open(p)):
        if row and row[0] == "wread":
            per.setdefault(int(row[1]), []).append((int(row[3]) - int(row[2])) / 1000.0)
    runs[name] = {l: statistics.median(v) for l, v in per.items()}
    runs[name]["_n"] = sum(len(v) for v in per.values())
tok = {}
for line in open(os.path.join(d, "out.txt")):
    m = re.match(r"(\S+) \| ([0-9.]+) tok/s.*draft=([0-9.]+)", line)
    if m: tok[m.group(1)] = (float(m.group(2)), float(m.group(3)))
singles = [k for k in runs if k.endswith("_single")]
layers = sorted(l for l in runs[singles[0]] if l != "_n")
ref = {l: statistics.mean(runs[s][l] for s in singles) for l in layers}
ref_tok = statistics.mean(tok[s][0] for s in singles)
print(f"reference = mean of {singles}; single-to-single read drift "
      f"{100 * (statistics.median(runs[singles[-1]][l] / runs[singles[0]][l] for l in layers) - 1):+.1f} %")
print("run          reads  med ms/layer(4-35) | read BW vs single | tok/s  vs single | draft ms")
for k in runs:
    r = statistics.median(ref[l] / runs[k][l] for l in layers)
    mid = statistics.median(runs[k][l] for l in layers if l >= 4)
    t, dr = tok.get(k, (0, 0))
    print(f"{k:12s} {runs[k]['_n']:5d}  {mid:6.1f}             | {100 * r:6.1f} %          | {t:5.2f}  {100 * (t / ref_tok - 1):+5.1f} % | {dr:.0f}")
