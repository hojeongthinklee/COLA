"""Round-latency ablation as step lines, SM8650 board (2026-11-10): x = components added in the chosen order (none ->
+layer placement -> +clFlush -> +S*, ours with the default read), y = round latency / none's at the same memory, one line
per memory point (Low = knee, Half, Full = all streamed), one panel per model. 4B: the one-prompt runs of
scripts/host/plot_ablation_order.py; 8B: the GSM8K ten-prompt runs (abl10{k,h,m}_*, 2026-11-10) where present, else one prompt.
    python scripts/host/plot_ablation_steps.py <out.png>
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
OUT = sys.argv[1]
STAGES = [("{p}_a0", "None"), ("{q}_b1", "+Placement"), ("{p}_a2", "+clFlush"), ("{p}_a3", "+B*")]
POINTS = [("abl1", "ablo1", "abl10k", "Low", "#08519c", "o"), ("ablh1", "ablho1", "abl10h", "Half", "#3182bd", "s"),
          ("ablm1", "ablmo1", "abl10m", "Full", "#9ecae1", "^")]   # one-prompt tags (p, q), ten-prompt tag
MODELS = [("4b", "Qwen3-4B", {"Low": "10/36", "Half": "18/36", "Full": "36/36"}),
          ("8b", "Llama-3.1-8B", {"Low": "7/32", "Half": "16/32", "Full": "32/32"})]


def rnd(model, tag):
    p = os.path.join(R, f"final_{model}_8650", f"{tag}_gsm8k", "run.log")
    if not os.path.exists(p):
        return None
    ms = rounds = 0
    for m in re.finditer(r"DFTree\s*:\s*\d+ tok in (\d+) ms .*?rounds=(\d+)", open(p, errors="replace").read()):
        ms += int(m.group(1)); rounds += int(m.group(2))
    return ms / rounds if rounds else None


fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, (model, mname, n) in zip(axes, MODELS):
    nprompt = set()
    for p, q, t10, pt, col, mk in POINTS:
        v = [rnd(model, s.format(p=t10, q=t10)) for s, _ in STAGES]
        nprompt.add(10 if None not in v else 1)
        if None in v:
            v = [rnd(model, s.format(p=p, q=q)) for s, _ in STAGES]
        if None in v:
            continue
        y = [x / v[0] for x in v]
        ax.plot(range(len(y)), y, marker=mk, color=col, lw=2, label=f"{pt} ({n[pt]} layers)")
        for i, yy in enumerate(y[1:], 1):
            ax.annotate(f"{(yy - 1) * 100:+.0f}%", (i, yy), textcoords="offset points", xytext=(0, -13 if mk == "o" else 7),
                        ha="center", fontsize=7.5, color=col)
    ax.set_xticks(range(len(STAGES))); ax.set_xticklabels([l for _, l in STAGES], fontsize=9)
    ax.axhline(1, ls="--", c="k", lw=0.7); ax.grid(alpha=0.3); ax.set_title(f"{mname} (GSM8K, {'/'.join(map(str, sorted(nprompt)))} prompt(s))", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
axes[0].set_ylabel("Round latency (x none, same memory)"); axes[0].set_ylim(0.6, 1.05)
fig.suptitle("SM8650 board, components added one at a time at the same memory", fontsize=10.5)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(OUT)
