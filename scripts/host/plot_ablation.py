"""Round-latency ablation, SM8650 board (2026-11-10; run lists scripts/host/abl*_runs_{4b,8b}.txt).
Three memory points per model -- the knee (4B 10 layers at 4 slots, 8B 7 at 3), half the target streamed (4B 18 at 4,
8B 16 at 3) and all streamed (4B 36 at 4, 8B 32 at 3) -- and components added one at a time at the same memory (S* adds slots and as many streamed layers), in two
orders, both from "none" (back-contiguous layers, 2 slots, no PREFLUSH, default read) to ours with the default read:
  order 1: none -> +clFlush -> +layer placement -> +S*
  order 2: none -> +layer placement -> +S* -> +clFlush
plus ours with the 3 MiB window reader. Round latency = total decode time / rounds. Stages not run yet are left out.
    python scripts/host/plot_ablation.py <out.png>
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
OUT = sys.argv[1]
# (point label, tag prefix of order 1 / ours, tag prefix of the order-2 stages)
POINTS = [("knee", "abl1", "ablo1"), ("half streamed", "ablh1", "ablho1"), ("all streamed", "ablm1", "ablmo1")]
MODELS = [("4b", "Qwen3-4B", {"knee": "10 of 36 layers, 4 slots", "half streamed": "18 of 36 layers, 4 slots",
                                  "all streamed": "36 of 36 layers, 4 slots"}),
          ("8b", "Llama-3.1-8B", {"knee": "7 of 32 layers, 3 slots", "half streamed": "16 of 32 layers, 3 slots",
                                      "all streamed": "32 of 32 layers, 3 slots"})]


def stats(model, tag):
    p = os.path.join(R, f"final_{model}_8650", f"{tag}_gsm8k", "run.log")
    if not os.path.exists(p):
        return None
    ms = rounds = 0
    for m in re.finditer(r"DFTree\s*:\s*\d+ tok in (\d+) ms .*?rounds=(\d+)", open(p, errors="replace").read()):
        ms += int(m.group(1)); rounds += int(m.group(2))
    return ms / rounds if rounds else None


fig, axes = plt.subplots(len(POINTS), 2, figsize=(14, 4.25 * len(POINTS)))
for r, (pt, p1, p2) in enumerate(POINTS):
    for c, (model, mname, cfg) in enumerate(MODELS):
        ax = axes[r][c]
        bars = [  # (x, tag, label, color)
            (0, f"{p1}_a0", "None", "#9e9e9e"), (1, f"{p1}_a1", "+clFlush", "#fdae6b"),
            (2, f"{p1}_a2", "+Placement", "#6baed6"), (3, f"{p1}_a3", "+S*", "#2171b5"),
            (4.8, f"{p1}_a0", "None", "#9e9e9e"), (5.8, f"{p2}_b1", "+Placement", "#6baed6"),
            (6.8, f"{p2}_b2", "+S*", "#2171b5"), (7.8, f"{p1}_a3", "+clFlush", "#fdae6b"),
            (9.6, f"{p1}_a4", "Ours\n3 MiB win", "#08306b")]
        base = stats(model, f"{p1}_a0")
        top = 0
        for x, tag, lab, col in bars:
            v = stats(model, tag)
            if v is None:
                continue
            ax.bar(x, v, 0.8, color=col)
            ax.text(x, v, f"{v:.0f}" + (f"\n{(v / base - 1) * 100:+.1f}%" if base and tag != f"{p1}_a0" else ""),
                    ha="center", va="bottom", fontsize=7.5)
            top = max(top, v)
        ax.set_xticks([b[0] for b in bars]); ax.set_xticklabels([b[2] for b in bars], fontsize=7.5)
        ax.text(1.5, -0.2, "order 1", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, style="italic")
        ax.text(6.3, -0.2, "order 2", transform=ax.get_xaxis_transform(), ha="center", fontsize=8, style="italic")
        ax.set_ylim(0, top * 1.25 if top else 1); ax.grid(axis="y", alpha=0.3)
        ax.set_ylabel("Round latency (ms)"); ax.set_title(f"{mname}, {pt}: {cfg[pt]} (same memory)", fontsize=9.5)
fig.suptitle("SM8650 board, round-latency ablation, GSM8K prompt 1 (ours stages use the default read)", fontsize=11)
fig.tight_layout(h_pad=3)
fig.savefig(OUT, dpi=150)
print(OUT)
