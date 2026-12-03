"""B* same-memory sweeps at long inputs (LongBench-E), Qwen3-4B, SM8650 board (2026-11-11). One panel per input, memory fixed
at the knee of the predicted B* (buffer +1 <-> streamed layer +1, paper placement). Round = draft + verify + commit.
First-order model max(T_c, N*T_f + max(0, T_gap - (B-1)*T_f)) with the paper-procedure values in results/bstar_8650/ctx.
(ctxsweep_gov_N12, memory B5 + 12 layers = N_hat of the B=2 idle, is compute-bound for every B and kept as data only.)
Usage: python scripts/host/plot_bstar_ctx.py [out.png]"""
import os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(H, "..", "..", "results", "bstar_8650")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "docs", "bstar_ctx_8650.png")
# (directory, title, T_c, T_f, T_gap, predicted B*)
INPUTS = [("ctxsweep_gov_N15", "gov_report (3,518-token input), memory B5 + 15 layers", 330.7, 21.2, 97.0, 5),
          ("ctxsweep_qas_N21", "qasper (6,969-token input), memory B6 + 21 layers", 458.7, 21.2, 118.3, 6)]


def load(d):
    pts = []
    for l in open(os.path.join(R, d, "out.txt")):
        m = re.match(r"B(\d+)_N(\d+) rc=0 .*draft=([0-9.]+).*verify=([0-9.]+) commit=([0-9.]+)", l)
        if m:
            pts.append((int(m.group(1)), int(m.group(2)), float(m.group(3)) + float(m.group(4)) + float(m.group(5))))
    return pts


panels = [(p, load(p[0])) for p in INPUTS if os.path.exists(os.path.join(R, p[0], "out.txt"))]
fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.9), squeeze=False)
for ax, ((d, title, tc, tf, tg, bs), pts) in zip(axes[0], panels):
    B = [p[0] for p in pts]; y = [p[2] for p in pts]
    model = [max(tc, n * tf + max(0.0, tg - (b - 1) * tf)) for b, n, _ in pts]
    base = dict((p[0], p[2]) for p in pts)[bs]
    ax.axvspan(bs - 0.25, bs + 0.25, color="#1f77b4", alpha=0.08, lw=0)
    ax.plot(B, model, color="#999", lw=1.2, ls="--", marker="o", ms=4, mfc="white", label="first-order model")
    ax.plot(B, y, color="#1f77b4", lw=2, marker="o", ms=7, label="measured")
    for b, n, v in pts:
        ax.annotate(f"{v:.0f}" + ("" if b == bs else f"\n({(v / base - 1) * 100:+.1f} %)"), (b, v), xytext=(0, 8),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color="#1f77b4" if b == bs else "#333")
    ax.text(bs, min(min(y), min(model)) * 0.985, f"predicted B* = 1 + floor({tg:.1f} / {tf:.1f}) = {bs}",
            ha="center", va="top", fontsize=7.5, color="#1f77b4")
    ax.set_xticks(B, [f"{b}\n+{n}" for b, n, _ in pts], fontsize=8)
    ax.set_xlim(min(B) - 0.4, max(B) + 0.4)
    lo = min(min(y), min(model)); hi = max(max(y), max(model))
    ax.set_ylim(lo * 0.965, hi * 1.06)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xlabel("streaming buffers B (+ streamed layers, same memory)", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0][0].set_ylabel("round latency (ms)", fontsize=9)
axes[0][0].legend(fontsize=7.5, frameon=False, loc="upper left")
fig.suptitle("Qwen3-4B, LongBench-E long inputs, SM8650: same-memory buffer sweep at the knee of the predicted B*",
             fontsize=9.5, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT, dpi=160)
print(OUT, [(p[0][0], [(b, round(v, 1)) for b, _, v in p[1]]) for p in panels])
