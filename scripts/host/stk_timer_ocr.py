"""Read SuperTuxKart's in-race timer (top right, "mm:ss.mmm", white digits with a black outline) from 2400x1080 screenshots.

Digits are the white connected components of the timer crop whose height is close to the tallest one (the ':' and '.' dots are
dropped by height), sorted left to right; each is resized to 16x24 and matched to per-digit mean templates built from labelled
screenshots. Expects 7 digits (mm ss mmm).
Usage:
  python scripts/host/stk_timer_ocr.py build <templates.npz> <img>=<mm:ss.mmm> ...   (labels, e.g. c1.png=00:01.167)
  python scripts/host/stk_timer_ocr.py read  <templates.npz> <img> ...              (prints "<img> <seconds>" or "<img> NA")
"""
import sys
import cv2
import numpy as np

CROP = (2000, 10, 2400, 90)   # x0, y0, x1, y1


def digits(path):
    im = cv2.imread(path)
    if im is None or im.shape[1] != 2400:
        return None
    x0, y0, x1, y1 = CROP
    c = im[y0:y1, x0:x1]
    white = ((c[:, :, 0] > 200) & (c[:, :, 1] > 200) & (c[:, :, 2] > 200)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white, 8)
    comps = [st[k] for k in range(1, n) if st[k][4] > 20]
    if not comps:
        return None
    hmax = max(s[3] for s in comps)
    comps = sorted([s for s in comps if s[3] > 0.7 * hmax], key=lambda s: s[0])
    out = []
    for x, y, w, h, _ in comps:
        g = cv2.resize(white[y:y + h, x:x + w].astype(np.float32), (16, 24), interpolation=cv2.INTER_AREA)
        out.append(g.flatten())
    return out


def build(dst, pairs):
    acc = {d: [] for d in "0123456789"}
    for p in pairs:
        path, lab = p.split("=")
        ds = digits(path); lab = lab.replace(":", "").replace(".", "")
        if ds is None or len(ds) != len(lab):
            print("skip", path, None if ds is None else len(ds)); continue
        for g, ch in zip(ds, lab):
            acc[ch].append(g)
    missing = [d for d in acc if not acc[d]]
    if missing:
        print("missing digits", missing)
    np.savez(dst, **{d: np.mean(v, axis=0) for d, v in acc.items() if v})


def read(tpl, paths):
    T = np.load(tpl)
    keys = sorted(T.files)
    M = np.stack([T[k] for k in keys])
    for p in paths:
        ds = digits(p)
        if ds is None or len(ds) != 7:
            print(p, "NA"); continue
        s = "".join(keys[int(np.argmin(((M - g) ** 2).sum(1)))] for g in ds)
        print(p, int(s[0:2]) * 60 + int(s[2:4]) + int(s[4:7]) / 1000)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3:])
    else:
        read(sys.argv[2], sys.argv[3:])
