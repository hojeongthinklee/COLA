"""B* same-memory sweep, eval10 GSM8K 1-10, Qwen3-4B and Llama-3.1-8B, SM8650 board (2026-11-11).
Reads results/bstar_8650/multi/summary.json (scripts/host/bstar_multi_summary.py). Round = prompt-weighted mean of
draft + verify + commit. Predicted B* = max(2, ceil(W/r)): 4B 74.7/20.7 (11-11), 8B 101.1/39.1 (README, 10-29).
Usage: python scripts/host/plot_bstar_multi.py [out.png]"""
import json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(H, "..", "..", "results", "bstar_8650", "multi", "summary.json")))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "docs", "bstar_multi_8650.png")
MODELS = [("4b", "Qwen3-4B (knee budget B4 + 10 layers, 2,934 MB)", 74.7, 20.7),
          ("8b", "Llama-3.1-8B (knee budget B3 + 7 layers, 5,015 MB)", 101.1, 39.1)]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (m, title, W, r) in zip(axes, MODELS):
    pts = sorted((int(k.split("_B")[1]), v) for k, v in S.items() if k.startswith(m + "_"))
    Bs = [b for b, _ in pts]; ys = [v["round"] for _, v in pts]
    bstar = max(2, math.ceil(W / r)); best = min(ys)
    ax.axvspan(bstar - 0.25, bstar + 0.25, color="#1f77b4", alpha=0.08, lw=0)
    ax.plot(Bs, ys, color="#1f77b4", lw=2, marker="o", ms=7)
    for (b, v), y in zip(pts, ys):
        d = (y / best - 1) * 100
        ax.annotate(f"{y:.0f} ms" + ("" if abs(d) < 0.05 else f"\n({d:+.1f} %)"), (b, y), xytext=(0, 9),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8,
                    color="#1f77b4" if b == bstar else "#333")
    lo = min(ys)
    ax.text(bstar, lo * 0.955, f"predicted B* = ceil({W:.1f}/{r:.1f}) = {bstar}", ha="center", fontsize=8, color="#1f77b4")
    ax.set_xticks(Bs, [f"{b}\n+{v['N']} layers" for b, v in pts], fontsize=8)
    ax.set_xlim(min(Bs) - 0.4, max(Bs) + 0.4)
    ax.set_ylim(lo * 0.94, max(ys) * 1.1)
    ax.set_title(title, fontsize=9, loc="left")
    ax.set_xlabel("streaming buffers B (+ streamed layers, same memory)", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("round latency (ms)", fontsize=9)
fig.suptitle("Same-memory buffer sweep at the knee, SM8650 board, GSM8K 10 prompts (identical outputs, no GPU cap)",
             fontsize=9.5, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT, dpi=160)
print(OUT)
