"""App latency vs LLM cost per reader, 18 streamed layers on SM8650 (2026-10-30). One group per app op:
  (a) app latency / no-LLM latency (mean of the op's runs),
  (b) LLM round latency over the op phase / old reader's,
  (c) LLM flash read bandwidth over the op phase / old reader's.
LLM numbers come from the whole op phase of each condition (first op start -> last op end; the timeline is cut at its
last logged event, see scripts/host/app18_llm_bw.py). Usage: python scripts/host/plot_app18.py [4b|8b] [out.png]
8b: Llama-3.1-8B + DFlash, all 32 layers streamed, 3 slots (its S*), result folders with an "_8b" suffix.
"""
import csv
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
APPS = [("Messenger\ncold launch", "app18_msg_8650+app18_msg_none2_8650", "launch"),
        ("Messenger\nchat open", "app18_msg_8650+app18_msg_none2_8650", "open"),
("Gallery\ncold launch", "app18_gallery_8650+app18_gallery_pw1_8650+app18_gallery_pw2_8650", "gallery"),   # 4B: +2 sessions (11-09, none/idle/win3)
        ("Whisper (small)\nmodel load", "app18_whisper_small_8650", "whisper"), ("STK\ncold start", "app18_sstart_8650", "sstart"),
        # STK track load (11-09): tap -> race scene from screen recordings (scripts/host/stk_track_phases.py), without the fixed
        # ~5 s pre-race countdown; the 4B none/full/win3 and none/res/idle/seq1 sessions pooled
        ("STK\ntrack load", "stk_trackload_rec_8650+stk_trackload_rec2_8650", "track"), ("Genshin\nlaunch to title", "app18_genshin_8650", "genshin")]   # (label, result dir, op kind)
MODEL = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("4b", "8b") else "4b"
ARGS = [a for a in sys.argv[1:] if a not in ("4b", "8b")]
if MODEL == "8b":
    APPS = [(lab, sub.replace("_8650", "_8b_8650"), k) for lab, sub, k in APPS]
# apps whose results are not in yet are left out (figures drawn while a run is in progress)
APPS = [a for a in APPS if os.path.exists(os.path.join(R, a[1].split("+")[0], "ops.csv"))]
APPS = [(lab, "+".join(s for s in sub.split("+") if os.path.exists(os.path.join(R, s, "ops.csv"))), k) for lab, sub, k in APPS]
TITLE = {"4b": "SM8650 board, Qwen3-4B + DFlash\n18 of 36 layers streamed, 4 slots, 3 runs per op",
         "8b": "SM8650 board, Llama-3.1-8B + DFlash\nall 32 layers streamed, 3 slots, 3 runs per op"}[MODEL]
CONDS = [("res", "No flash", "#9e9e9e"), ("full", "Default", "#d62728"), ("idle", "Priority", "#ff7f0e"),
         ("seq1", "Sequential", "#2ca02c"), ("win3", "Ours (3 MiB window)", "#1f77b4")]
MIB_PER_MB_SI = 1.048576   # 2**20 / 1e6
LAYER_MB = 54.1   # MiB: the runtime's "MB" is 2**20 bytes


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


lat, rnd, bw = {}, {}, {}
absl, base_ms = {}, {}   # absolute mean latency (ms) per (app, cond), no-LLM mean per app
for label, sub, kind in APPS:
    # sub may join several result folders with "+" (extra runs of the same op): app latencies are pooled, the LLM's
    # per-session round latency and bandwidth averaged
    vals, llms = {}, {}
    for s in sub.split("+"):
        d = os.path.join(R, s)
        ops = list(csv.DictReader(open(os.path.join(d, "ops.csv"))))
        if os.path.exists(os.path.join(d, "latency.csv")):   # written by scripts/host/app18_summary.py (run_app18.sh results)
            for r in csv.DictReader(open(os.path.join(d, "latency.csv"))):
                # an op counts only if the LLM was alive before and after it (none: no LLM)
                alive = r["cond"] == "none" or (r["llm_before"] == "1" and r["llm_after"] == "1")
                if r["kind"] == kind and r["latency_ms"] != "NA" and alive:
                    vals.setdefault(r["cond"], []).append(float(r["latency_ms"]))
        else:                                                # run_app18_msg.sh results
            # the first launch of a block is the slowest (helper processes started anew); in the no-LLM block, which ran
            # first after an idle board, it skewed the baseline, so its first op is dropped (an extra no-LLM block,
            # app18_msg_none2_*, adds one more run, again without its first op)
            for o in ops:
                if o["kind"] == kind and not (o["cond"] == "none" and o["i"] == "1"):
                    vals.setdefault(o["cond"], []).append(int(o["total_ms"]))
        for c, _, _ in CONDS:
            if os.path.exists(os.path.join(d, f"llm_{c}.log")):   # extra no-LLM folders have no LLM
                llms.setdefault(c, []).append(llm_phase(d, c, ops))
    base = np.mean(vals["none"])
    for c, _, _ in CONDS:
        lat[label, c] = np.mean(vals[c]) / base
        absl[label, c] = np.mean(vals[c])
        rnd[label, c] = np.mean([x[0] for x in llms[c]])
        bw[label, c] = np.mean([x[1] for x in llms[c]])
    base_ms[label] = base
    for v in (rnd, bw):
        f = v[label, "full"]
        for c, _, _ in CONDS:
            v[label, c] /= f

fig, axes = plt.subplots(3, 1, figsize=(max(5, 2.2 * len(APPS) + 3), 8), sharex=True)
x = np.arange(len(APPS)); wd = 0.8 / len(CONDS)
for ax, val, ylab, fmt in [(axes[0], lat, "App latency\n(x no-LLM)", "{:.2f}x"),
                           (axes[1], rnd, "LLM round latency\n(x Default)", "{:.2f}"),
                           (axes[2], bw, "LLM flash read bandwidth\n(x Default)", "{:.2f}")]:
    for k, (c, name, col) in enumerate(CONDS):
        v = [val[a[0], c] for a in APPS]
        b = ax.bar(x + (k - (len(CONDS) - 1) / 2) * wd, v, wd, color=col, label=name)
        for bb, vv in zip(b, v):
            ax.annotate(fmt.format(vv), (bb.get_x() + bb.get_width() / 2, vv), textcoords="offset points", xytext=(0, 2),
                        ha="center", fontsize=7)
    ax.set_ylabel(ylab, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
axes[0].axhline(1, color="k", lw=0.8, ls="--")
axes[1].axhline(1, color="k", lw=0.8, ls="--")
axes[2].axhline(1, color="k", lw=0.8, ls="--")
axes[0].set_ylim(0, max(lat.values()) * 1.18)
axes[1].set_ylim(0, max(rnd.values()) * 1.18)
axes[2].set_ylim(0, max(bw.values()) * 1.18)
axes[0].legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.suptitle(TITLE, fontsize=9)
axes[2].set_xticks(x); axes[2].set_xticklabels([a[0] for a in APPS])
fig.tight_layout()
out = ARGS[0] if ARGS else os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs",
                                        "app18_8650.png" if MODEL == "4b" else "app18_8b_8650.png")
fig.savefig(out, dpi=150)
print(out)

# combined: app latency as bars (left axis), LLM round latency and read bandwidth as markers on each bar (right axis)
fig, ax = plt.subplots(figsize=(max(5, 2.2 * len(APPS) + 3), 4.2))
ax2 = ax.twinx()
for k, (c, name, col) in enumerate(CONDS):
    xs = x + (k - (len(CONDS) - 1) / 2) * wd
    v = [lat[a[0], c] for a in APPS]
    b = ax.bar(xs, v, wd, color=col, label=name)
    for bb, vv in zip(b, v):
        ax.annotate(f"{vv:.2f}x", (bb.get_x() + bb.get_width() / 2, vv), textcoords="offset points", xytext=(0, 2),
                    ha="center", fontsize=7)
    ax2.plot(xs - wd * 0.2, [rnd[a[0], c] for a in APPS], "D", color="k", ms=6, label="LLM round latency" if k == 0 else None)
    if c != "res":
        ax2.plot(xs + wd * 0.2, [bw[a[0], c] for a in APPS], "o", mfc="white", mec="k", ms=7, mew=1.5,
                 label="LLM flash read bandwidth" if c == "full" else None)
ax.axhline(1, color="k", lw=0.8, ls="--")
ax.set_ylim(0, max(lat.values()) * 1.15)
ax2.set_ylim(0, 1.6)
ax.set_ylabel("App latency (x no-LLM), bars", fontsize=9)
ax2.set_ylabel("LLM, markers (x Default)", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels([a[0] for a in APPS])
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.suptitle(TITLE, fontsize=9)
fig.tight_layout()
out2 = out.replace(".png", "_combined.png")
fig.savefig(out2, dpi=150)
print(out2)

# per-app panels, each on its own absolute scale: app latency (top; dashed = no LLM, label = added time over no LLM),
# LLM round latency x Default (bottom)
n = len(APPS)
fig, axes = plt.subplots(2, n, figsize=(1.9 * n + 1, 5.2), gridspec_kw={"height_ratios": [3, 1.4]})
axes = np.array(axes).reshape(2, n)
xs = np.arange(len(CONDS))
for j, (label, _, _) in enumerate(APPS):
    ax, bx = axes[0, j], axes[1, j]
    sec = max(absl[label, c] for c, _, _ in CONDS) >= 2000
    f, unit = (1000.0, "s") if sec else (1.0, "ms")
    v = [absl[label, c] / f for c, _, _ in CONDS]
    ax.bar(xs, v, 0.8, color=[col for _, _, col in CONDS])
    ax.axhline(base_ms[label] / f, color="k", lw=0.8, ls="--")
    for x, (c, _, _), vv in zip(xs, CONDS, v):
        add = (absl[label, c] - base_ms[label]) / f
        ax.annotate(f"+{add:.1f}" if sec else f"+{add:.0f}", (x, vv), textcoords="offset points", xytext=(0, 2),
                    ha="center", fontsize=6)
    ax.set_ylim(0, max(v) * 1.15)
    ax.set_title(label.replace("\n", " "), fontsize=8)
    ax.set_ylabel(f"App latency ({unit})" if j == 0 else unit, fontsize=8)
    ax.set_xticks([]); ax.tick_params(labelsize=7); ax.grid(axis="y", alpha=0.3)
    r = [rnd[label, c] for c, _, _ in CONDS]
    bx.bar(xs, r, 0.8, color=[col for _, _, col in CONDS])
    bx.axhline(1, color="k", lw=0.8, ls="--")
    for x, rr in zip(xs, r):
        bx.annotate(f"{rr:.2f}", (x, rr), textcoords="offset points", xytext=(0, 1), ha="center", fontsize=5.5)
    bx.set_ylim(0, 1.75); bx.set_xticks([]); bx.tick_params(labelsize=7); bx.grid(axis="y", alpha=0.3)
    if j == 0:
        bx.set_ylabel("LLM round\n(x Default)", fontsize=8)
handles = [plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in CONDS]
fig.legend(handles, [nm for _, nm, _ in CONDS], ncol=len(CONDS), fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 0.93), frameon=False)
fig.suptitle(TITLE + "  (dashed: no LLM; numbers: added time over no LLM)", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.88))
out3 = out.replace(".png", "_abs.png")
fig.savefig(out3, dpi=150)
print(out3)

# one chart: added latency over no LLM, as a fraction of the Default reader's added latency (Default = 1), one shared
# scale for all apps; each bar is labelled with its absolute added time (s from 1 s up, else ms);
# LLM round latency (x Default) as markers
xa = np.arange(len(APPS))
def _fmt(a, ms):   # seconds from 1 s up, ms below
    return f"{ms / 1000:+.1f}s" if abs(ms) >= 1000 else f"{ms:+.0f}"
fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(APPS) + 2), 4.2))
ax2 = ax.twinx()
for k, (c, name, col) in enumerate(CONDS):
    xk = xa + (k - (len(CONDS) - 1) / 2) * wd
    v = [(absl[a[0], c] - base_ms[a[0]]) / (absl[a[0], "full"] - base_ms[a[0]]) for a in APPS]
    b = ax.bar(xk, v, wd, color=col, label=name)
    for a, bb, vv in zip(APPS, b, v):
        ax.annotate(_fmt(a, absl[a[0], c] - base_ms[a[0]]), (bb.get_x() + bb.get_width() / 2, max(vv, 0)),
                    textcoords="offset points", xytext=(0, 2), ha="center", fontsize=5.5)
# LLM flash read bandwidth (x Default) of the streaming readers, one line per app across its bars (No flash reads nothing)
for j, a in enumerate(APPS):
    ks = [k for k, (c, _, _) in enumerate(CONDS) if c != "res"]
    ax2.plot([xa[j] + (k - (len(CONDS) - 1) / 2) * wd for k in ks], [bw[a[0], CONDS[k][0]] for k in ks], "-o", color="k",
             lw=1, ms=3.5, label="LLM flash read bandwidth (x Default)" if j == 0 else None)
ax.axhline(0, color="k", lw=0.8)
ax.set_ylim(min(0, ax.get_ylim()[0]), 1.15)
ax2.set_ylim(0, 1.15)
ax.set_ylabel("Added app latency\n(fraction of Default's)", fontsize=9)
ax2.set_ylabel("LLM flash read bandwidth (x Default), lines", fontsize=8)
ax.set_xticks(xa)
ax.set_xticklabels([f"{a[0]}\n(no LLM {base_ms[a[0]] / 1000:.1f} s)" if base_ms[a[0]] >= 1000
                    else f"{a[0]}\n(no LLM {base_ms[a[0]]:.0f} ms)" for a in APPS], fontsize=7)
ax.text(0.0, -0.32, "Bar labels: added latency over no LLM (ms; s where marked)", transform=ax.transAxes, fontsize=7)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.suptitle(TITLE, fontsize=9)
fig.tight_layout()
out4 = out.replace(".png", "_added.png")
fig.savefig(out4, dpi=150)
print(out4)

# variant: total app latency / the Default reader's (Default = 1), bar labels = absolute latency, short dashed line per app
# = no LLM; LLM flash read bandwidth (x Default) as lines on the right axis
fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(APPS) + 2), 4.2))
ax2 = ax.twinx()
for k, (c, name, col) in enumerate(CONDS):
    xk = xa + (k - (len(CONDS) - 1) / 2) * wd
    v = [absl[a[0], c] / absl[a[0], "full"] for a in APPS]
    b = ax.bar(xk, v, wd, color=col, label=name)
    for a, bb, vv in zip(APPS, b, v):
        ms = absl[a[0], c]
        ax.annotate(f"{ms / 1000:.1f}s" if ms >= 1000 else f"{ms:.0f}", (bb.get_x() + bb.get_width() / 2, vv),
                    textcoords="offset points", xytext=(0, 2), ha="center", fontsize=5.5)
for j, a in enumerate(APPS):
    y0 = base_ms[a[0]] / absl[a[0], "full"]
    ax.plot([xa[j] - 0.45, xa[j] + 0.45], [y0, y0], "k--", lw=0.9, label="No LLM" if j == 0 else None)
    ks = [k for k, (c, _, _) in enumerate(CONDS) if c != "res"]
    ax2.plot([xa[j] + (k - (len(CONDS) - 1) / 2) * wd for k in ks], [bw[a[0], CONDS[k][0]] for k in ks], "-o", color="k",
             lw=1, ms=3.5, label="LLM flash read bandwidth (x Default)" if j == 0 else None)
ax.set_ylim(0, 1.15); ax2.set_ylim(0, 1.15)
ax.set_ylabel("App latency (x Default)", fontsize=9)
ax2.set_ylabel("LLM flash read bandwidth (x Default), lines", fontsize=8)
ax.set_xticks(xa); ax.set_xticklabels([a[0] for a in APPS], fontsize=7)
ax.text(0.0, -0.25, "Bar labels: app latency (ms; s where marked)", transform=ax.transAxes, fontsize=7)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.suptitle(TITLE, fontsize=9)
fig.tight_layout()
out5 = out.replace(".png", "_norm.png")
fig.savefig(out5, dpi=150)
print(out5)

# added version with a broken y axis: the lower panel magnifies 0..~0.4 (No flash / Priority / Sequential / Ours), the upper
# strip only shows the tops of the Default bars (= 1); LLM flash read bandwidth lines on the lower panel's right axis
fr = {(a[0], c): (absl[a[0], c] - base_ms[a[0]]) / (absl[a[0], "full"] - base_ms[a[0]]) for a in APPS for c, _, _ in CONDS}
hi = max(v for (a, c), v in fr.items() if c != "full")
lo = min(0.0, min(fr.values()))
fig, (axt, axb) = plt.subplots(2, 1, sharex=True, figsize=(max(6, 1.6 * len(APPS) + 2), 4.6),
                               gridspec_kw={"height_ratios": [2, 3], "hspace": 0.06})
axr = axt.twinx()   # bandwidth lines in the upper panel, above the Default bar tops
for k, (c, name, col) in enumerate(CONDS):
    xk = xa + (k - (len(CONDS) - 1) / 2) * wd
    v = [fr[a[0], c] for a in APPS]
    for axx in (axt, axb):
        axx.bar(xk, v, wd, color=col, label=name if axx is axb else None)
    for a, xx, vv in zip(APPS, xk, v):
        if c == "full":   # inside the bar (the bandwidth line starts at its top)
            axt.text(xx, 0.82, _fmt(a, absl[a[0], c] - base_ms[a[0]]), ha="center", va="bottom", rotation=90,
                     color="white", fontsize=6)
        else:
            axb.annotate(_fmt(a, absl[a[0], c] - base_ms[a[0]]), (xx, max(vv, 0)), textcoords="offset points",
                         xytext=(0, 2), ha="center", fontsize=5.5)
for j, a in enumerate(APPS):
    ks = [k for k, (c, _, _) in enumerate(CONDS) if c != "res"]
    axr.plot([xa[j] + (k - (len(CONDS) - 1) / 2) * wd for k in ks], [bw[a[0], CONDS[k][0]] for k in ks], "-o", color="k",
             lw=1, ms=3.5, label="LLM flash read bandwidth (x Default)" if j == 0 else None)
# lower panel: 0..0.4 (everything but Default); upper panel: 0.8..1 (Default tops) with the bandwidth lines (0.6..1)
axt.set_ylim(0.8, 1.05); axb.set_ylim(lo - 0.01, max(0.4, hi * 1.12)); axr.set_ylim(0.55, 1.05)
axr.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0]); axr.tick_params(labelsize=7)
axt.spines["bottom"].set_visible(False); axb.spines["top"].set_visible(False)
axt.tick_params(bottom=False, labelsize=7); axb.tick_params(labelsize=7)
axb.axhline(0, color="k", lw=0.8)
for axx, y in ((axt, 0), (axb, 1)):   # break marks
    axx.plot([-0.008, 0.008], [y - 0.03, y + 0.03], transform=axx.transAxes, color="k", lw=0.8, clip_on=False)
    axx.plot([0.992, 1.008], [y - 0.03, y + 0.03], transform=axx.transAxes, color="k", lw=0.8, clip_on=False)
axb.set_ylabel("Added app latency (fraction of Default's)", fontsize=9)
axb.yaxis.set_label_coords(-0.045, 0.6)
axr.set_ylabel("LLM flash read bandwidth\n(x Default), lines", fontsize=8)
axb.set_xticks(xa)
axb.set_xticklabels([f"{a[0]}\n(no LLM {base_ms[a[0]] / 1000:.1f} s)" if base_ms[a[0]] >= 1000
                     else f"{a[0]}\n(no LLM {base_ms[a[0]]:.0f} ms)" for a in APPS], fontsize=7)
axb.text(0.0, -0.3, "Bar labels: added latency over no LLM (ms; s where marked). Axis broken between the Default bars (= 1) and the rest.",
         transform=axb.transAxes, fontsize=7)
h1, l1 = axb.get_legend_handles_labels(); h2, l2 = axr.get_legend_handles_labels()
axt.legend(h1 + h2, l1 + l2, fontsize=7, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.05), frameon=False)
fig.suptitle(TITLE, fontsize=9, y=1.02)
out6 = out.replace(".png", "_added_broken.png")
fig.savefig(out6, dpi=150, bbox_inches="tight")
print(out6)
