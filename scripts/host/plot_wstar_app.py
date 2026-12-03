"""W* selection on the SM8650 board (2026-11-10): window W = k x 1 MiB, Qwen3-4B with all 36 layers streamed (4 slots,
PREFLUSH). Left axis: the LLM's layer read bandwidth with no other app (the 10/28 W* sweep, results/wread_k_8650,
scripts/host/wread_check.py: per-layer median read time of the single pread / of the window, median over layers), with the
90 / 95 / 98 % thresholds and the k each one picks. Right axis: Whisper small model load latency / no-LLM latency with
the LLM decoding at that k (run_app18.sh LAYERS=0-35, conditions none / seq1 / win2-4).
    python scripts/host/plot_wstar_app.py <whisper result dir> [<more dirs> ...] <out.png>   (dirs pooled: mean over all ops)
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIRS, OUT = sys.argv[1:-1], sys.argv[-1]
# no-app read bandwidth (% of single pread), wread_k_8650 via scripts/host/wread_check.py (repeat runs of 10/28: k=2 96.2, k=3 98.1 / 98.5)
BW = {1: 74.7, 2: 95.5, 3: 98.6, 4: 99.3, 6: 99.1}
APP = {1: "seq1", 2: "win2", 3: "win3", 4: "win4", 6: "win6"}
vals = {}
for d in DIRS:
    for o in csv.DictReader(open(os.path.join(d, "ops.csv"))):
        vals.setdefault(o["cond"], []).append(float(o["value"]))
lat_ms = {c: sum(v) / len(v) for c, v in vals.items()}
base = lat_ms["none"]
nrun = min(len(v) for v in vals.values())

fig, ax = plt.subplots(figsize=(6.2, 4.0))
xb = sorted(BW)
ax.plot(xb, [BW[k] for k in xb], "o-", color="#1f77b4", lw=2, label="LLM read bandwidth, no other app (% of single pread)")
for k in xb:
    ax.annotate(f"{BW[k]:.1f}%", (k, BW[k]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1f77b4")
for th, ls in ((98, "-"), (95, "--"), (90, ":")):
    ax.axhline(th, color="#7f7f7f", ls=ls, lw=0.8)
    pick = next(k for k in xb if BW[k] >= th)
    ax.text(xb[-1] + 0.25, th, f"{th}%: k={pick}", va="center", fontsize=7.5, color="#555555")
ax.set_xlabel("Window W = k x 1 MiB"); ax.set_ylabel("LLM read bandwidth (%)"); ax.set_xticks(xb)
ax.set_ylim(60, 106); ax.set_xlim(0.6, xb[-1] + 1.3); ax.grid(alpha=0.3)
ax2 = ax.twinx()
xa = [k for k in xb if APP[k] in lat_ms]
lat = [lat_ms[APP[k]] / base for k in xa]
ax2.plot(xa, lat, "s-", color="#d62728", lw=2, label="Whisper load latency with the LLM (x no LLM)")
for k, v in zip(xa, lat):
    ax2.annotate(f"{v:.2f}x", (k, v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#d62728")
ax2.set_ylabel("Whisper load latency (x no LLM)"); ax2.set_ylim(0, max(lat) * 1.6)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False)
ax.set_title(f"SM8650 board, Qwen3-4B 36/36 layers streamed, 4 slots\n"
             f"(single pread: Whisper {lat_ms['full'] / base:.1f}x; Whisper {nrun} runs per point)", fontsize=9)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(OUT)
