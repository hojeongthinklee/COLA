"""SuperTuxKart track load from screen recordings (2026-11-09): tap "Start Race" -> first in-race frame (pure load).
The old metric (tap -> race start from the in-race timer, scripts/host/app18_summary.py) also holds the game's fixed pre-race
intro and Ready/Set/Go countdown (~5.04 s), and under No flash, where the game drops to ~35 fps, its timer runs ~4 %
slow, which inflated that metric by 0.25-0.32 s. Recordings come from run_app18_paced.py with REC=1 (rec_<cond>_<i>.mp4,
from 2 s before the tap). The tap's place in the video: the screenshot's timer value located on the video's timer line
(OCR of the timer every 0.2 s, linear fit against the frame times), minus the screenshot's delay after the tap.
Writes <dir>/latency.csv (as app18_summary.py, latency = pure load) and prints the phases per run.
Usage: python scripts/host/stk_track_phases.py <result dir>
"""
import contextlib
import csv
import importlib.util
import io
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TPL = os.path.join(HERE, "stk_timer_tpl.npz")
_s = importlib.util.spec_from_file_location("stk_timer_ocr", os.path.join(HERE, "stk_timer_ocr.py"))
ocr = importlib.util.module_from_spec(_s); _s.loader.exec_module(ocr)


def read(path):
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        ocr.read(TPL, [path])
    v = b.getvalue().split()
    return None if len(v) < 2 or v[-1] == "NA" else float(v[-1])


d = sys.argv[1]
tmp = os.path.join(d, "_frame.png")
rows, res = [], {}
for o in csv.DictReader(open(os.path.join(d, "ops.csv"))):
    r = f"{o['cond']}_{o['i']}"
    cap = cv2.VideoCapture(os.path.join(d, f"rec_{r}.mp4"))
    race = None; pts = []; last = -1e9; nr = 0
    shot = cv2.resize(cv2.imread(os.path.join(d, f"track_{r}.png")), (240, 108)).astype(float)
    best = (1e9, None)   # video frame closest to the screenshot (anchor when its timer is not running yet)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC)
        e = np.abs(cv2.resize(f, (240, 108)).astype(float) - shot).mean()
        if e < best[0]:
            best = (e, t)
        # the track menu is bright (mean ~159), the checkered loading screen ~104, the race scene < 90; the loading
        # screen is not always recorded (Default: no new frame while it shows)
        if race is None and t > 500 and f.mean() < 90:
            race = t
        if race is not None:
            nr += 1
            if t - last >= 200:
                last = t; cv2.imwrite(tmp, f); v = read(tmp)
                if v and v > 0.05:
                    pts.append((t, v * 1000))
    ts = int(o["value"].split("@")[1]); m0 = int(o["mono0"]); st = read(os.path.join(d, f"track_{r}.png"))
    a = b0 = None
    if len(pts) >= 5:
        p = np.array(pts); a, b0 = np.polyfit(p[:, 0], p[:, 1], 1)
    # tap on the video clock: via the timer line when the screenshot shows the timer, else (8B Default: still in the
    # countdown 12 s after the tap) via the video frame matching the screenshot
    tap_frame = best[1] - (ts - m0)
    tap = (st * 1000 - b0) / a - (ts - m0) if st is not None and a is not None else tap_frame
    load = race - tap
    rows.append((o["kind"], o["cond"], o["i"], round(load), o["llm_before"], o["llm_after"]))
    res.setdefault(o["cond"], []).append(load)
    extra = (f"intro+countdown {-b0 / a - race:.0f}  timer rate {a:.3f}  in-race fps {nr / ((p[-1, 0] - race) / 1000):.0f}"
             if a is not None else "timer not running in the video")
    print(f"{r}: load {load:.0f}  (frame-match anchor {race - tap_frame:.0f}, diff {best[0]:.1f})  "
          f"old metric {ts - m0 - st * 1000 if st is not None else float('nan'):.0f}  {extra}")
os.remove(tmp)
with open(os.path.join(d, "latency.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["kind", "cond", "i", "latency_ms", "llm_before", "llm_after"]); w.writerows(rows)
base = np.mean(res["none"])
for c, v in res.items():
    print(f"{c:5s} load {np.mean(v):.0f} ms ({np.mean(v) / base:.2f}x)")
