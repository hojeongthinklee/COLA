"""Final memory-budget results (2026-10-27): one figure with the three datasets side by side, and per-dataset tables
written into README.md between <!-- final:<model>:start --> and <!-- final:<model>:end -->.
Usage: python scripts/host/plot_final.py <results dir, e.g. results/final_4b_8650> <model label> <model key 4b|8b>
Each run dir <tag>_<dataset>/summary.txt (run_final_one.sh): header with peak_pg_MB, then per prompt
"=== PROMPT", "COOL ...", and a DFTree (spec) or AR line. tok/s is reported two ways: total tokens / total decode time
(main) and the mean of per-prompt tok/s; acceptance is pooled over rounds (sum accept*rounds / sum rounds).
"""
import os
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, label, key = sys.argv[1], sys.argv[2], sys.argv[3]
DATASETS = ["gsm8k", "humaneval", "mtbench"]
TITLES = {"gsm8k": "GSM8K", "humaneval": "HumanEval", "mtbench": "MT-Bench (turn 1)"}


def steady_peak(csv_path, skip_s=60, drop_mb=20):
    """Decoding memory: the kgsl peak after the load-time reserve has gone. Right after the context is created the
    target compute buffer is reserved at its worst case (4B resident +158 MB, 8B +210 MB) and shrinks on the first
    real graph, which runs only after the first prompt's cooling wait. (2026-10-30) The reserve ends at the first sample
    that falls more than drop_mb below the early peak; the result is the peak after it. If no such drop is seen (no
    reserve plateau), the peak after skip_s samples is used, as before. The old fixed 60 s cut missed four 8B runs
    whose first wait was 40-56 s (reserve until 63-78 s)."""
    vals = [int(l.split(",")[1]) for l in open(csv_path, encoding="utf-8").readlines()[1:] if "," in l]
    mb = [v / 1048576 for v in vals]
    head = mb[:180]
    peak_i = max(range(len(head)), key=lambda i: head[i]) if head else 0
    for i in range(peak_i + 1, len(mb) - 10):
        # a drop to a still-loaded level (>= 80 % of the peak) that lasts = the reserve shrinking; the last samples are
        # the process releasing its memory at exit (streaming runs have no reserve plateau, their peak is the steady one)
        if 0.8 * mb[peak_i] <= mb[i] < mb[peak_i] - drop_mb and max(mb[i:i + 10]) < mb[peak_i] - drop_mb:
            return int(max(mb[i:]))
    tail = mb[skip_s:] or mb
    return int(max(tail))


def load(path):
    head = open(path, encoding="utf-8").readline()
    mem_all = int(re.search(r"peak_pg_MB=(\d+)", head).group(1))
    csv_path = os.path.join(os.path.dirname(path), "mem.csv")
    mem = steady_peak(csv_path) if os.path.isfile(csv_path) else mem_all
    rc = int(re.search(r"rc=(\d+)", head).group(1))
    toks = ms = 0.0
    per, acc_w, rounds = [], 0.0, 0
    waits = []
    for line in open(path, encoding="utf-8"):
        m = re.match(r"(?:DFTree|AR)\s*:\s*(\d+) tok in (\d+) ms = ([0-9.]+) tok/s(?:.*rounds=(\d+) mean_accept=([0-9.]+))?", line)
        if m:
            toks += int(m.group(1)); ms += int(m.group(2)); per.append(float(m.group(3)))
            if m.group(4):
                acc_w += int(m.group(4)) * float(m.group(5)); rounds += int(m.group(4))
        m = re.match(r"COOL waited_s=(\d+)", line)
        if m:
            waits.append(int(m.group(1)))
    if not per:
        return None
    return dict(mem=mem, mem_all=mem_all, rc=rc, n=len(per), toks=toks, ms=ms, tps=toks / ms * 1000.0, tps_mean=sum(per) / len(per),
                acc=(acc_w / rounds) if rounds else None, wait=sum(waits))


runs = {}
for d in sorted(os.listdir(root)):
    p = os.path.join(root, d, "summary.txt")
    m = re.match(r"(.+)_(gsm8k|humaneval|mtbench)$", d)
    if m and os.path.isfile(p) and os.path.isfile(os.path.join(root, d, "DONE")):
        r = load(p)
        if r:
            runs[(m.group(1), m.group(2))] = r


NQ = max(r["n"] for r in runs.values())   # prompts per run: 30 for the 4B (eval30), 10 for the 8B (eval10)


# Lever (the paper's own system), tok/s supplied by the user, at the budget "all target layers streamed, 2 slots":
# x = the ours all-layers point minus (S* - 2) slots, one slot = one streamed layer's memory (slope of the ours curve
# over its last four points). scripts/host/lever_paper_points.json; absent = no marker.
LEVER_PAPER = {}
_lp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lever_paper_points.json")
if os.path.isfile(_lp):
    import json
    LEVER_PAPER = json.load(open(_lp, encoding="utf-8")).get(key, {})
S_STAR = {"4b": 4, "8b": 3}.get(key, 2)


def lever_paper_point(ds):
    if ds not in LEVER_PAPER:
        return None
    pts = sorted((r["mem"], int(re.match(r"N(\d+)_", t).group(1))) for (t, d), r in runs.items()
                 if d == ds and re.match(r"N\d+_ours$", t))
    if len(pts) < 2:
        return None
    (m_lo, n_hi), (m_next, n_next) = pts[0], pts[1]            # all-layers point and the one before it
    per_layer = (m_next - m_lo) / (n_hi - n_next)
    return (m_lo - (S_STAR - 2) * per_layer, LEVER_PAPER[ds])


def series(ds, kind):
    pts = []
    for (tag, d), r in runs.items():
        if d != ds:
            continue
        m = re.match(r"N(\d+)_" + kind + "$", tag)
        if m:
            pts.append((r["mem"], r["tps"], int(m.group(1))))
    return sorted(pts, reverse=True)


fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=False)
for ax, ds in zip(axes, DATASETS):
    spec = runs.get(("res_spec", ds)); ar = runs.get(("res_ar", ds))
    for kind, color, marker, lab in [("ours", "#d62728", "o", "Ours (S*, PREFLUSH, 3 MiB window)"),
                                     ("lever", "#7f7f7f", "x", "Lever+DFlash (front-contiguous, 2 slots)")]:
        pts = sorted(series(ds, kind), reverse=True)   # streamed points only; the all-resident stars stand alone
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", marker=marker, color=color, ms=5, lw=1.5, label=lab)
        if kind == "ours":
            for mem, tps, n in pts:
                if n:
                    ax.annotate(str(n), (mem, tps), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color=color)
    flex = [(r["mem"], r["tps"]) for (tag, d), r in runs.items() if d == ds and tag.startswith("flex_")]
    if flex:
        flex.sort(reverse=True)
        ax.plot([p[0] for p in flex], [p[1] for p in flex], ":", marker="D", color="#2ca02c", ms=6, lw=1.5,
                label="FlexInfer-style AR (window 3)")
    lp = lever_paper_point(ds)
    if lp:
        ax.plot([lp[0]], [lp[1]], "v", color="#9467bd", ms=9, mec="black", label="Lever (paper; all layers streamed, 2 slots)")
    if spec:
        ax.plot([spec["mem"]], [spec["tps"]], "*", color="black", ms=12, label="all resident (spec)")
    if ar:
        ax.plot([ar["mem"]], [ar["tps"]], "*", color="#1f77b4", ms=12, mec="black", label="all resident (AR)")
    ax.set_title(f"{label} - {TITLES[ds]}" + (f"  (accept {spec['acc']:.2f})" if spec and spec["acc"] else ""), fontsize=10)
    ax.set_xlabel("GPU memory (MB, kgsl peak)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel(f"tok/s (total tokens / total decode time, {NQ} prompts)")
axes[0].legend(fontsize=7, loc="upper left")
fig.tight_layout()
png = f"results/final_{key}.png"
fig.savefig(png, dpi=150)


def pooled(tag):
    """One configuration over all three datasets: total tokens / total decode time, memory = mean of the three."""
    rs = [runs[(tag, d)] for d in DATASETS if (tag, d) in runs]
    if len(rs) != len(DATASETS):
        return None
    return dict(mem=sum(r["mem"] for r in rs) / len(rs), tps=sum(r["toks"] for r in rs) / sum(r["ms"] for r in rs) * 1000.0)


tags = sorted({t for (t, _) in runs})
fig2, ax = plt.subplots(figsize=(6.4, 4.6))
for kind, color, marker, lab in [("ours", "#d62728", "o", "Ours (S*, PREFLUSH, 3 MiB window)"),
                                 ("lever", "#7f7f7f", "x", "Lever+DFlash (front-contiguous, 2 slots)")]:
    pts = sorted(((pooled(t)["mem"], pooled(t)["tps"], int(re.match(r"N(\d+)_", t).group(1)))
                  for t in tags if re.match(r"N\d+_" + kind + "$", t) and pooled(t)), reverse=True)
    if pts:
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", marker=marker, color=color, ms=5, lw=1.5, label=lab)
    if kind == "ours":
        for mem, tps, n in pts:
            ax.annotate(str(n), (mem, tps), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color=color)
flex = sorted(((pooled(t)["mem"], pooled(t)["tps"]) for t in tags if t.startswith("flex_") and pooled(t)), reverse=True)
if flex:
    ax.plot([p[0] for p in flex], [p[1] for p in flex], ":", marker="D", color="#2ca02c", ms=6, lw=1.5, label="FlexInfer-style AR (window 3)")
_lps = [(lever_paper_point(d), d) for d in DATASETS]
if all(p for p, _ in _lps):
    # pooled like the measured curves: total tokens / total time, the tokens taken from the ours all-layers run
    tok = {d: runs[[t for (t, dd) in runs if dd == d and re.match(r"N\d+_ours$", t)][0], d]["toks"] for d in DATASETS}
    tps = sum(tok.values()) / sum(tok[d] / p[1] for p, d in _lps)
    ax.plot([sum(p[0] for p, _ in _lps) / 3], [tps], "v", color="#9467bd", ms=9, mec="black", label="Lever (paper; all layers streamed, 2 slots)")
for t, color, mec, lab in [("res_spec", "black", "black", "all resident (spec)"), ("res_ar", "#1f77b4", "black", "all resident (AR)")]:
    r = pooled(t)
    if r:
        ax.plot([r["mem"]], [r["tps"]], "*", color=color, mec=mec, ms=12, label=lab)
ax.set_title(f"{label} - GSM8K + HumanEval + MT-Bench ({NQ} prompts each, {3 * NQ} total)", fontsize=10)
ax.set_xlabel("GPU memory (MB, kgsl peak, mean of the three datasets)")
ax.set_ylabel("tok/s (total tokens / total decode time)")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc="upper left")
fig2.tight_layout()
png_all = f"results/final_{key}_all.png"
fig2.savefig(png_all, dpi=150)


def interp(pts, x):
    """tok/s of a (mem, tps) curve at memory x by linear interpolation; None outside its range."""
    pts = sorted(pts)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 != x0 else y0
    return None


md = [f"<!-- final:{key}:start -->", "", f"![{label} final]({png})", "",
      f"All three datasets combined (90 questions: total tokens / total decoding time, memory is the mean over the three datasets):", "", f"![{label} final, all datasets]({png_all})", ""]
done = sum(1 for k in runs)
md.append(f"{done} runs completed. tok/s = total tokens over {NQ} questions / total decoding time (in parentheses: mean of per-question tok/s). Acceptance = summed over rounds. "
          "Memory = max kgsl during decoding (excluding the interval right after load where the compute buffer is reserved at worst-case size and then shrinks at the first graph — 4B +158 MB, 8B +210 MB; the overall max is in summary.txt).")
md.append("")
for ds in DATASETS:
    if not any(d == ds for (_, d) in runs):
        continue
    spec = runs.get(("res_spec", ds)); ar = runs.get(("res_ar", ds))
    md.append(f"**{TITLES[ds]}**" + (f" — acceptance {spec['acc']:.2f}" if spec and spec["acc"] else ""))
    md.append("")
    md.append("| ours streamed layers | ours memory | ours | Lever+DFlash (memory) | ours / Lever |")
    md.append("|---:|---:|---:|---:|---:|")
    if spec:
        md.append(f"| fully resident | {spec['mem']:,} MB | {spec['tps']:.2f} ({spec['tps_mean']:.2f}) | | |")
    for mem, tps, n in sorted(series(ds, "ours"), key=lambda p: p[2]):
        o = runs[(f"N{n}_ours", ds)]; l = runs.get((f"N{n}_lever", ds))
        lv = f"{l['tps']:.2f} ({l['mem']:,})" if l else ""
        ratio = f"{(o['tps'] / l['tps'] - 1) * 100:+.0f} %" if l else ""
        md.append(f"| {n} | {o['mem']:,} | {o['tps']:.2f} ({o['tps_mean']:.2f}) | {lv} | {ratio} |")
    md.append("")
    ours_curve = [(p[0], p[1]) for p in series(ds, "ours")] + ([(spec["mem"], spec["tps"])] if spec else [])
    rows = []
    if ar:
        rows.append(("AR fully resident", ar))
    for (tag, d), r in sorted(runs.items()):
        if d == ds and tag.startswith("flex_"):
            rows.append(({"flex_ffnres": "FlexInfer-style: all FFN resident (attention streamed)", "flex_ffn1kvq": "FlexInfer-style: gate·Q·K·V resident (O·up·down streamed)"}.get(tag, tag), r))
    if rows:
        md.append("| AR config | memory | AR | ours at same memory (interpolated) | ours / AR |")
        md.append("|---|---:|---:|---:|---:|")
        for name, r in rows:
            o = interp(ours_curve, r["mem"])
            md.append(f"| {name} | {r['mem']:,} MB | {r['tps']:.2f} ({r['tps_mean']:.2f}) | "
                      + (f"{o:.2f} | {o / r['tps']:.2f}x |" if o else "out of range | |"))
        md.append("")
md.append(f"<!-- final:{key}:end -->")
block = "\n".join(md)

readme = open("README.md", encoding="utf-8").read()
start, end = f"<!-- final:{key}:start -->", f"<!-- final:{key}:end -->"
if start in readme:
    a = readme.index(start); b = readme.index(end) + len(end)
    readme = readme[:a] + block + readme[b:]
else:
    anchor = "## Memory budget curve (Llama-3.1-8B)"
    title = f"## Main experiment — {label}, eval30 30 questions × 3 datasets (SM8650, 2026-10-27~)\n\n"
    title += ("Setup: optimized library + current harness, max 128 tokens / stop at EOG, draft resident (n_ubatch 32), wait until skin < 40 °C before each question.\n"
              "ours = S*, PREFLUSH, 3 MiB window, evenly spaced / Lever+DFlash = contiguous from the front, 2 slots / FlexInfer-style AR = same tensors resident in every layer, window 3.\n"
              "Scripts `scripts/host/run_final_list.sh`·`run_final_one.sh`·`run_final_prep.sh`, figures/tables `scripts/host/plot_final.py`, results "
              f"`{root}/`.\n\n")
    readme = readme.replace(anchor, title + block + "\n\n" + anchor, 1)
open("README.md", "w", encoding="utf-8", newline="").write(readme)
print(png, done, "runs")
