"""Five-prompt B* sweeps at long inputs, Qwen3-4B, SM8650 board (2026-11-11): mean round latency over the four length-matched
LongBench v1 prompts plus the LongBench-E prompt at the same memory (scripts/host/bstar_v1_summary.py layout), one panel per task,
each prompt as a thin grey line. Round per prompt = draft + verify + commit; mean = plain mean over prompts.
Usage: python scripts/host/plot_bstar_v1.py [out.png]"""
import glob, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from bstar_v1_summary import R, blocks   # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "docs", "bstar_v1_8650.png")
# (title, v1 dirs, LongBench-E dirs, predicted B*, prompts per point)
PANELS = [("gov_report ~4k, memory B5 + 15 layers\n(LongBench v1 x4: 3,878-4,182 tok; LongBench-E: 3,518 tok)",
           ["v1sweep_gov", "v1sweep_gov_b8"], ["ctxsweep_gov_N15", "ctxsweep_gov15_b8"], 5, 5),
          ("qasper ~8k, memory B6 + 24 layers (measured 8k knee)\n(LongBench v1 x4: 7,971-8,182 tok; KV-restore runs)",
           ["ctxsweep_qas24kv_1", "ctxsweep_qas24kv_2", "ctxsweep_qas24kv_3", "ctxsweep_qas24kv_4"], [], 6, 4)]


def collect(v1, e):   # prompt identity = (folder kind, index), so configs from different folders line up
    per = {}
    for d in v1 + e:
        # single-prompt folders per prompt (ctxsweep_qas24kv_<i>): the folder itself is the prompt identity
        kind = "E" if d in e else (d if re.search(r"_\d+$", d) else "v1")
        for f in glob.glob(os.path.join(R, d, "B*_N*.log")):
            b, n = map(int, re.match(r"B(\d+)_N(\d+)\.log", os.path.basename(f)).groups())
            for k, x in enumerate(blocks(f)):
                per.setdefault((b, n), []).append((kind, k, x["rnd"]))
    return per


panels = []
for title, v1, e, bs, need in PANELS:
    per = collect(v1, e)
    full = {k: v for k, v in per.items() if len(v) == need}
    if any(b == bs for b, _ in full):   # a panel only once its predicted B* has every prompt
        panels.append((title, full, bs, need))
fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 3.9), squeeze=False)
for ax, (title, per, bs, need) in zip(axes[0], panels):
    keys = sorted(per)
    B = [b for b, _ in keys]
    mean = [sum(r for *_, r in per[k]) / need for k in keys]
    base = mean[B.index(bs)]
    ids = sorted({(d, k) for k in keys for d, k, _ in per[k]})
    for d, k in ids:
        ys = [next(r for dd, kk, r in per[key] if (dd, kk) == (d, k)) for key in keys]
        ax.plot(B, ys, color="#bbb", lw=0.8, zorder=1)
    ax.axvspan(bs - 0.25, bs + 0.25, color="#1f77b4", alpha=0.08, lw=0)
    ax.plot(B, mean, color="#1f77b4", lw=2.2, marker="o", ms=7, zorder=3, label=f"mean of {need} prompts")
    for b, y in zip(B, mean):
        ax.annotate(f"{y:.0f}" + ("" if b == bs else f"\n({(y / base - 1) * 100:+.1f} %)"), (b, y), xytext=(0, 8),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color="#1f77b4" if b == bs else "#333")
    ax.plot([], [], color="#bbb", lw=0.8, label="each prompt")
    ax.set_xticks(B, [f"{b}\n+{n}" for b, n in keys], fontsize=8)
    ax.set_xlim(min(B) - 0.4, max(B) + 0.4)
    allv = [r for k in keys for *_, r in per[k]]
    ax.set_ylim(min(allv) * 0.97, max(allv) * 1.06)
    ax.set_title(title, fontsize=8, loc="left")
    ax.set_xlabel("streaming buffers B (+ streamed layers, same memory); shaded = predicted B*", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0][0].set_ylabel("round latency (ms)", fontsize=9)
axes[0][0].legend(fontsize=7.5, frameon=False, loc="upper left")
fig.suptitle("Qwen3-4B, SM8650: same-memory buffer sweep at long inputs\nlength-matched prompts per task (gov ~4k: 5, qasper ~8k: 4)",
             fontsize=9.5, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(OUT, dpi=160)
print(OUT, [(t[:12], [(b, round(sum(r for *_, r in p[(b, n)]) / k, 1)) for b, n in sorted(p)]) for t, p, _, k in panels])
