"""Load time of a cold game start from a low-res screen recording (540x1200 portrait video; landscape games are letterboxed).

t_launch = first frame whose mean absolute difference from frame 0 (the home screen) exceeds LAUNCH_THR.
t_ready  = first frame after t_launch from which the menu region stays within READY_THR (mean absolute difference, 0-255) of the
           video's last frame for HOLD consecutive frames.
load = t_ready - t_launch. Regions (x0, y0, x1, y1 as fractions of the frame):
  mstart: Mindustry's menu button grid; sstart: SuperTuxKart's menu icon row inside the letterboxed landscape band.
Usage: python scripts/host/game_load_frames.py [--curve] <video> ...   (kind taken from the file name prefix)
"""
import sys
import cv2
import numpy as np

REGION = {"mstart": (0.27, 0.29, 0.73, 0.71), "sstart": (0.08, 0.50, 0.92, 0.55)}
LAUNCH_THR, READY_THR, HOLD = 8.0, 6.0, 5


def frames(path):
    c = cv2.VideoCapture(path)
    while True:
        ok, f = c.read()
        if not ok:
            return
        yield c.get(cv2.CAP_PROP_POS_MSEC), cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)


def analyse(path, curve=False):
    kind = path.replace("\\", "/").split("/")[-1].split("_")[0]
    fr = list(frames(path))
    if not fr:
        return None
    h, w = fr[0][1].shape
    x0, y0, x1, y1 = REGION[kind]
    r = (slice(int(y0 * h), int(y1 * h)), slice(int(x0 * w), int(x1 * w)))
    home, last = fr[0][1], fr[-1][1][r]
    t_launch = next((t for t, f in fr if np.abs(f - home).mean() > LAUNCH_THR), None)
    d = [(t, np.abs(f[r] - last).mean()) for t, f in fr]
    if curve:
        for t, v in d[::max(1, len(d) // 60)]:
            print(f"  {t:7.0f} {v:6.1f}")
    t_ready = None
    for k in range(len(d) - HOLD):
        if t_launch is not None and d[k][0] > t_launch and all(v < READY_THR for _, v in d[k:k + HOLD]):
            t_ready = d[k][0]; break
    if t_launch is None or t_ready is None:
        return None
    return t_launch, t_ready, t_ready - t_launch


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--curve"]
    for p in args:
        res = analyse(p, "--curve" in sys.argv)
        print(p, "NA" if res is None else "launch %.0f ready %.0f load_ms %.0f" % res)
