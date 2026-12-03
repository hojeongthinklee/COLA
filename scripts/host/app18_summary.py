"""Per-app summary of the 18-layer app-latency runs (2026-10-30, run_app18.sh / run_app18_msg.sh results).
App latency per op (ms): gallery / launch / open = `am start -W` TotalTime, whisper = LOAD_MS, sstart = home -> menu from the
recording (scripts/host/game_load_frames.py), track = tap -> race start from the screenshot's in-race timer (scripts/host/stk_timer_ocr.py,
race start = screenshot time - timer; includes the countdown). Writes <dir>/latency.csv and prints, per condition, mean app
latency (x no-LLM) and the LLM's round latency and flash read bandwidth over the op phase (x default reader).
Usage: python scripts/host/app18_summary.py <dir> [kind]
"""
import csv
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
d = sys.argv[1]
ops = list(csv.DictReader(open(os.path.join(d, "ops.csv"))))
kind_sel = sys.argv[2] if len(sys.argv) > 2 else None
MIB_PER_MB_SI = 1.048576   # 2**20 / 1e6
LAYER_MB = 54.1   # MiB: the runtime's "MB" is 2**20 bytes


def latency(o):
    k, v = o["kind"], o["value"]
    if k == "sstart":
        p = os.path.join(d, f"sstart_{o['cond']}_{o['i']}.mp4")
        out = subprocess.run([sys.executable, os.path.join(HERE, "game_load_frames.py"), p], capture_output=True, text=True).stdout
        m = re.search(r"load_ms (\d+)", out)
        return float(m.group(1)) if m else None
    if k == "track":
        p = os.path.join(d, f"track_{o['cond']}_{o['i']}.png")
        out = subprocess.run([sys.executable, os.path.join(HERE, "stk_timer_ocr.py"), "read", os.path.join(HERE, "stk_timer_tpl.npz"), p],
                             capture_output=True, text=True).stdout.split()
        if len(out) < 2 or out[-1] == "NA":
            return None
        return int(v.split("@")[1]) - int(o["mono0"]) - 1000 * float(out[-1])
    try:
        return float(v)
    except ValueError:
        return None


def llm_phase(d, c, ops):
    oc = [o for o in ops if o["cond"] == c]
    if "dmono0" in oc[0]:   # run_app18_paced.py: the LLM decodes only in each op's window (resume .. pause)
        wins = [(int(o["dmono0"]) * 1000, int(o["dmono1"]) * 1000, int(o["dwall0"]), int(o["dwall1"])) for o in oc]
    else:                   # one continuous decode over the whole op phase
        wins = [(int(oc[0]["mono0"]) * 1000, int(oc[-1]["mono1"]) * 1000, int(oc[0]["wall0"]), int(oc[-1]["wall1"]))]
    rnd = [tuple(map(int, m.groups())) for m in
           (re.match(r"RND wall_ms=(\d+) rounds=(\d+) tok=(\d+)", l) for l in open(os.path.join(d, f"llm_{c}.log"), errors="replace")) if m]
    # layer size from the backend's staging line ("... x 54.1 MB" 4B, "x 117.0 MB" 8B); LAYER_MB if absent
    m = re.search(r"x ([0-9.]+) MB, prefetch", open(os.path.join(d, f"llm_{c}.log"), errors="replace").read())
    lmb = float(m.group(1)) if m else LAYER_MB
    dt = dr = 0
    for _, _, w0, w1 in wins:
        inw = [r for r in rnd if w0 <= r[0] <= w1]
        if len(inw) >= 2:
            dt += inw[-1][0] - inw[0][0]; dr += inw[-1][1] - inw[0][1]
    rms = dt / dr
    tl = os.path.join(d, f"tl_{c}.csv")
    if not os.path.exists(tl):
        return rms, 0.0
    rows = [r for r in csv.reader(open(tl)) if r]
    reads = [(int(r[2]), int(r[3])) for r in rows if r[0] == "wread"]
    last = max(int(r[3]) if r[0] == "wread" else int(r[2]) for r in rows)   # chunked flush (killed LLM)
    mb = span = 0
    for m0, m1, _, _ in wins:
        m1 = min(m1, last)
        if m1 <= m0:
            continue
        mb += sum(lmb * max(0, min(b, m1) - max(a, m0)) / (b - a) for a, b in reads if b > a); span += m1 - m0
    return rms, mb * MIB_PER_MB_SI / 1000 / (span / 1e6)   # mb is in MiB -> GB/s (1e9 bytes/s)


lat = {}
with open(os.path.join(d, "latency.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["kind", "cond", "i", "latency_ms", "llm_before", "llm_after"])
    for o in ops:
        if kind_sel and o["kind"] != kind_sel:
            continue
        x = latency(o)
        w.writerow([o["kind"], o["cond"], o["i"], "NA" if x is None else round(x, 1), o["llm_before"], o["llm_after"]])
        if x is not None:
            lat.setdefault(o["cond"], []).append(x)
conds = list(dict.fromkeys(o["cond"] for o in ops))
base = sum(lat["none"]) / len(lat["none"])
llm = {c: llm_phase(d, c, ops) for c in conds if c != "none"}
print(f"{'cond':6s} {'app ms':>8s} {'x none':>7s} {'runs':>12s} | {'round ms':>8s} {'x full':>6s} {'GB/s':>5s} {'x full':>6s}")
for c in conds:
    v = lat.get(c, [])
    m = sum(v) / len(v) if v else float("nan")
    s = f"{c:6s} {m:8.0f} {m / base:7.2f} {'/'.join(str(round(x)) for x in v):>12s}"
    if c in llm:
        r, b = llm[c]
        f = llm.get("full")   # the "x full" ratios need a Default (full) block in the same run
        s += f" | {r:8.0f} {r / f[0] if f else float('nan'):6.2f} {b:5.2f} {b / f[1] if f and f[1] else float('nan'):6.2f}"
    print(s)
