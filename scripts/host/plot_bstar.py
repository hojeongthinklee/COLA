"""B* same-memory sweep figure (2026-11-11): round latency vs streaming buffers B at the knee budget (B4 + 10 layers),
Qwen3-4B + DFlash, SM8650 board, GSM8K #1, 128 tokens, 3 MiB window, PREFLUSH. Reads results/bstar_8650.
Round = draft + verify + commit from the harness phase/round line. First-order model: max(T_c, N*r + max(0, W-(B-1)r)).
Usage: python scripts/host/plot_bstar.py [out.png]"""
import math, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "bstar_8650")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "bstar_8650.png")


def rnd(line):
    m = re.search(r"draft=([0-9.]+).*verify=([0-9.]+) commit=([0-9.]+)", line)
    return sum(map(float, m.groups()))


pred = {l.split()[0]: l for l in open(os.path.join(R, "predict", "out.txt")) if " rc=" in l}
Tc = rnd(pred["res"])
r, W = 20.7, 74.7          # scripts/host/w_from_reads.py: s2_n36_tl (r, read-bound), s2_n12_tl (W near the knee)
Bstar = max(2, math.ceil(W / r))
pts = []
for l in open(os.path.join(R, "sweep_N10", "out.txt")):
    m = re.match(r"B(\d+) N(\d+) rc=0", l)
    if m:
        pts.append((int(m.group(1)), int(m.group(2)), rnd(l)))
B = [p[0] for p in pts]; meas = [p[2] for p in pts]
model = [max(Tc, n * r + max(0.0, W - (b - 1) * r)) for b, n, _ in pts]
base = dict((p[0], p[2]) for p in pts)[Bstar]

fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.axhline(Tc, color="#888", lw=0.9, ls=":")
ax.text(6.25, Tc - 1.5, f"all resident {Tc:.0f} ms", fontsize=8, color="#555", ha="right", va="top")
ax.plot(B, model, color="#999", lw=1.2, ls="--", marker="o", ms=4, mfc="white", label="first-order model")
ax.plot(B, meas, color="#1f77b4", lw=2, marker="o", ms=7, label="measured")
for b, n, v in pts:
    d = (v / base - 1) * 100
    ax.annotate(f"{v:.0f} ms" + ("" if b == Bstar else f"\n({d:+.1f} %)"), (b, v), xytext=(0, 9), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, color="#1f77b4" if b == Bstar else "#333")
ax.axvspan(Bstar - 0.25, Bstar + 0.25, color="#1f77b4", alpha=0.08, lw=0)
ax.text(Bstar, 199.5, f"B* = ceil(W/r) = ceil({W:.1f}/{r:.1f}) = {Bstar}", ha="center", fontsize=8, color="#1f77b4")
ax.set_xticks(B, [f"{b}\n+{n} layers" for b, n, _ in pts], fontsize=8)
ax.set_xlabel("streaming buffers B (+ streamed layers at the same memory)", fontsize=9)
ax.set_ylabel("round latency (ms)", fontsize=9)
ax.set_ylim(195, max(meas) * 1.08)
ax.set_xlim(1.6, 6.4)
ax.tick_params(axis="y", labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", alpha=0.25, lw=0.5)
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("Qwen3-4B, SM8650: same-memory buffer sweep at the knee (B4 + 10 layers)", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(OUT, dpi=160)
print(OUT, f"T_c {Tc:.1f}", [(b, round(v, 1), round(mo, 1)) for (b, _, v), mo in zip(pts, model)])
