"""Round-latency ablation in the chosen order, SM8650 board (2026-11-10): none -> +layer placement -> +clFlush -> +S*
(= ours, default read) -> ours with the 3 MiB window, each at the same memory. One group per (model, memory point),
round latency normalised to "none", the percent change printed on each bar. Groups whose runs are missing are left out.
Tags: none / +clFlush / +S* / window = <p>_a0 / <p>_a2 / <p>_a3 / <p>_a4, +placement (no clFlush) = <q>_b1.
    python scripts/host/plot_ablation_order.py <out.png>
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
OUT = sys.argv[1]
GROUPS = [("4b", "abl1", "ablo1", "Qwen3-4B\nknee\n(10 of 36)"), ("4b", "ablh1", "ablho1", "Qwen3-4B\nhalf\n(18 of 36)"),
          ("4b", "ablm1", "ablmo1", "Qwen3-4B\nall\n(36 of 36)"), ("8b", "abl1", "ablo1", "Llama-3.1-8B\nknee\n(7 of 32)"),
          ("8b", "ablh1", "ablho1", "Llama-3.1-8B\nhalf\n(16 of 32)"), ("8b", "ablm1", "ablmo1", "Llama-3.1-8B\nall\n(32 of 32)")]
STAGES = [("{p}_a0", "None", "#9e9e9e"), ("{q}_b1", "+Layer placement", "#6baed6"), ("{p}_a2", "+clFlush", "#fdae6b"),
          ("{p}_a3", "+S* (Ours, default read)", "#2171b5"), ("{p}_a4", "Ours + 3 MiB window", "#08306b")]


def rnd(model, tag):
    p = os.path.join(R, f"final_{model}_8650", f"{tag}_gsm8k", "run.log")
    if not os.path.exists(p):
        return None
    ms = rounds = 0
    for m in re.finditer(r"DFTree\s*:\s*\d+ tok in (\d+) ms .*?rounds=(\d+)", open(p, errors="replace").read()):
        ms += int(m.group(1)); rounds += int(m.group(2))
    return ms / rounds if rounds else None


groups = [g for g in GROUPS if rnd(g[0], f"{g[1]}_a0")]
fig, ax = plt.subplots(figsize=(2.3 * len(groups) + 2, 4.6))
x = np.arange(len(groups)); wd = 0.8 / len(STAGES)
for k, (pat, lab, col) in enumerate(STAGES):
    xs = x + (k - (len(STAGES) - 1) / 2) * wd
    for xi, (model, p, q, _) in zip(xs, groups):
        base, v = rnd(model, f"{p}_a0"), rnd(model, pat.format(p=p, q=q))
        if v is None:
            continue
        ax.bar(xi, v / base, wd, color=col, label=lab if xi == xs[0] else None)
        ax.text(xi, v / base, "" if k == 0 else f"{(v / base - 1) * 100:+.0f}%", ha="center", va="bottom", fontsize=7)
ax.axhline(1, ls="--", c="k", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([g[3] for g in groups], fontsize=8.5)
ax.set_ylabel("Round latency (x none)"); ax.set_ylim(0, 1.15); ax.grid(axis="y", alpha=0.3)
h, l = ax.get_legend_handles_labels()
seen = {}
for hh, ll in zip(h, l):
    seen.setdefault(ll, hh)
ax.legend(seen.values(), seen.keys(), ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13), frameon=False)
ax.set_title("SM8650 board, same memory per group, GSM8K prompt 1", fontsize=10, pad=28)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(OUT)
