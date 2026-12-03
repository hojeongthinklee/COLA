#!/usr/bin/env python3
"""S25 Genshin Impact under the flash-streaming LLM (2026-10-22), laptop-side driver.

Per condition (NOLLM / RESIDENT / STREAM / WIN3): reboot (empties the page cache), optionally start the LLM app as a
foreground service that loads, prefills and then idles on LLAMA_WAIT_FILE, cool to skin < 33 C, then start decoding and
launch the game together:
  1. load: launch -> title ("START GAME") -> tap -> door ("TAP TO BEGIN") -> tap -> world (green HP bar), detected on raw
     screencaps (no PNG encoding, no screen recording);
  2. move: 40 s of joystick input (20 s forward, 20 s back) with SurfaceFlinger timestats on the game layer and
     /proc/diskstats reads; no screen capture during this phase.
    python genshin.py <out_dir> [COND ...]
"""
import os, re, subprocess, sys, time
import numpy as np
from PIL import Image

# DEV=board runs the same protocol on the SM8650 board: landscape 2400x1080, page cache dropped as root instead of a
# reboot (shared board), its own LLM configs, skin cool-down threshold 40 C (its idle skin sits higher than the S25's).
# The device is the one adb picks (ANDROID_SERIAL when several are attached); D = the device-side COLA_DIR.
BOARD = os.environ.get("DEV", "board") == "board"
S = os.environ.get("ANDROID_SERIAL", "")
ADB = ["adb"] + (["-s", S] if S else [])
D = os.environ.get("COLA_DIR", "/data/local/tmp/cola")
if BOARD:
    W = 2400; COOL = 40
    CFG = {"NOLLM": None, "RESIDENT": f"{D}/ll_res.txt", "STREAM": f"{D}/ll_stream.txt", "WIN3": f"{D}/ll_win3.txt"}
else:
    W = 2340; COOL = 33
    CFG = {"NOLLM": None, "RESIDENT": f"{D}/llm_cfg.txt", "STREAM": f"{D}/llm_stream_cfg.txt", "WIN3": f"{D}/llm_win3_cfg.txt"}
PKG = "cola.llmapp"
GO = f"/data/data/{PKG}/files/go"
GAME = "com.miHoYo.GenshinImpact"
X = W / 2340              # x scale of the coordinates below (measured on the S25)
JOY = (round(428 * X), 824)   # joystick centre
JOY_R = 170               # full deflection
TAP_TITLE = (round(1170 * X), 500)
TAP_DOOR = (round(1170 * X), 990)


def sh(cmd, timeout=120):
    return subprocess.run(ADB + ["shell", cmd], capture_output=True, text=True, timeout=timeout).stdout


def shot():
    raw = subprocess.run(ADB + ["exec-out", "screencap"], capture_output=True, timeout=30).stdout
    w, h = np.frombuffer(raw[:8], dtype=np.uint32)
    hdr = len(raw) - int(w) * int(h) * 4
    return np.frombuffer(raw[hdr:], dtype=np.uint8).reshape(int(h), int(w), 4)[:, :, :3]


def state(f):
    h, w = f.shape[:2]
    if h > w:
        return "portrait"
    g = f.mean(axis=2)
    hp = f[int(h * .912):int(h * .925), int(w * .43):int(w * .57)].astype(int)
    if ((hp[:, :, 1] > 150) & (hp[:, :, 0] < 170) & (hp[:, :, 2] < 120)).mean() > .3:
        return "world"
    # white HoYoverse splash (bright and nearly flat; the daytime title is bright too but std ~50) / black app-icon splash
    if (g.mean() > 200 and g.std() < 30) or (g < 15).mean() > .5:
        return "other"
    # fixed UI elements instead of brightness (the daytime sky is as bright as the text):
    # door = the settings gear on the right (white disc with a dark glyph), absent on the title and loading screens
    ge = g[int(h * .54):int(h * .60), int(w * .895):int(w * .925)]
    if (ge > 220).mean() > .3 and (ge < 100).mean() > .1:
        return "door"
    # title = the dark server box ("America") with white text under START GAME
    sb = g[int(h * .78):int(h * .83), int(w * .42):int(w * .58)]
    if sb.mean() < 120 and .01 < (sb > 200).mean() < .2:
        return "title"
    return "other"


def skin():
    t = sh("dumpsys thermalservice | sed -n '/Current temperatures from HAL/,/cooling devices/p' | grep -i mName=skin | head -1")
    m = re.search(r"mValue=([0-9.]+)", t)
    return float(m.group(1)) if m else None


def disk_read_sectors():
    tot = 0
    for line in sh("cat /proc/diskstats").splitlines():
        p = line.split()
        if len(p) > 6 and re.fullmatch(r"sd[a-z]", p[2]):
            tot += int(p[5])
    return tot


def game_read_MB():
    """Bytes the game process itself pulled from storage (/proc/<pid>/io read_bytes); needs root, so board only."""
    if not BOARD:
        return None
    m = re.search(r"read_bytes: (\d+)", sh(f"cat /proc/$(pidof {GAME} | cut -d' ' -f1)/io 2>/dev/null"))
    return round(int(m.group(1)) / 2**20) if m else None


def timestats_layer():
    out = sh("dumpsys SurfaceFlinger --timestats -dump", timeout=60)
    blocks = out.split("layerName = ")
    for b in blocks:
        if GAME in b.split("\n", 1)[0]:
            fps = re.search(r"averageFPS = ([0-9.]+)", b)
            hist = re.search(r"present2present histogram is as below:\n(.*)", b)
            tot = re.search(r"totalFrames = (\d+)", b)
            hv = {int(k): int(v) for k, v in re.findall(r"(\d+)ms=(\d+)", hist.group(1))}
            return float(fps.group(1)), int(tot.group(1)), hv
    return None


def pct(hv, q):
    n = sum(hv.values()); c = 0
    for k in sorted(hv):
        c += hv[k]
        if c >= q * n:
            return k
    return max(hv)


def wait_boot():
    subprocess.run(ADB + ["wait-for-device"])
    while sh("getprop sys.boot_completed").strip() != "1":
        time.sleep(5)


def run(cond, out, log):
    if BOARD:
        sh(f"am force-stop {GAME}; am force-stop {PKG}"); time.sleep(3)
        sh("sync; echo 3 > /proc/sys/vm/drop_caches"); time.sleep(5)
    else:
        subprocess.run(ADB + ["reboot"])
        time.sleep(20); wait_boot(); time.sleep(120)
    sh("svc power stayon usb; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; input keyevent KEYCODE_HOME")
    c = CFG[cond]
    if c:
        # the LLM loads and prefills, then idles on LLAMA_WAIT_FILE; decoding starts together with the game launch,
        # so its warm-up does not heat the device before the measurement
        sh(f"run-as {PKG} sh -c 'rm -f files/go files/run.log; (echo LLAMA_WAIT_FILE={GO}; cat {c}) > files/config.txt; touch files/fgs'")
        sh(f"am start -n {PKG}/cola.llmapp.LlmActivity >/dev/null")
        for _ in range(300):
            if "WAITING" in sh(f"run-as {PKG} sh -c 'grep -m1 WAITING files/run.log'"):
                break
            time.sleep(1)
        sh("input keyevent KEYCODE_HOME"); time.sleep(2)
    k = 0
    while k < 1800:
        s = skin()
        if s is not None and s < COOL:
            break
        time.sleep(20); k += 20
    s0 = skin(); gcap = sh("cat /sys/class/kgsl/kgsl-3d0/max_gpuclk").strip()
    r0 = disk_read_sectors()
    t0 = time.time()
    if c:
        sh(f"run-as {PKG} sh -c 'touch files/go'")
    sh(f"monkey -p {GAME} -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1")
    marks = {}; last = None; last_tap = {}
    while time.time() - t0 < 240:
        f = shot(); st = state(f); t = time.time() - t0
        if st != last:
            dmb = round((disk_read_sectors() - r0) * 512 / 2**20)
            log.write(f"  {cond} t={t:.2f} {st} disk_MB={dmb} game_MB={game_read_MB()}\n"); log.flush(); last = st
            Image.fromarray(f[::4, ::4]).save(os.path.join(out, f"st_{cond}_{t:05.1f}_{st}.png"))
        # first sighting is the mark; keep tapping every 3 s while the screen stays (a missed tap must not stall the run)
        if st in ("title", "door"):
            marks.setdefault(st, t)
            tap = "tap1" if st == "title" else "tap2"
            if t - last_tap.get(st, -9) > 3:
                time.sleep(1.0); sh("input tap %d %d" % (TAP_TITLE if st == "title" else TAP_DOOR))
                last_tap[st] = time.time() - t0; marks.setdefault(tap, last_tap[st])
        elif st == "world" and "title" in marks:
            marks["world"] = t; break
    r1 = disk_read_sectors()
    g1 = game_read_MB()
    res = {"cond": cond, "skin0": s0, "gpu_cap": gcap, **{k: round(v, 2) for k, v in marks.items()},
           "load_read_MB": round((r1 - r0) * 512 / 2**20), "load_game_MB": g1}
    MB = lambda a, b: round((b - a) * 512 / 2**20)
    if "world" in marks:
        time.sleep(5)                               # standing still in the world
        r2 = disk_read_sectors(); g2 = game_read_MB()
        res["still5_read_MB"] = MB(r1, r2); res["still5_game_MB"] = None if g1 is None else g2 - g1
        sh("dumpsys SurfaceFlinger --timestats -disable -clear >/dev/null; dumpsys SurfaceFlinger --timestats -enable >/dev/null")
        tm = time.time()
        x, y = JOY
        # WALK_FIRST=down walks toward the camera first (when the saved spawn faces a wall), then back
        d = 1 if os.environ.get("WALK_FIRST") == "down" else -1
        sh(f"input motionevent DOWN {x} {y}; input motionevent MOVE {x} {y + d * JOY_R // 2}; input motionevent MOVE {x} {y + d * JOY_R}")
        time.sleep(20)
        r2b = disk_read_sectors(); g2b = game_read_MB()
        sh(f"input motionevent MOVE {x} {y}; input motionevent MOVE {x} {y - d * JOY_R // 2}; input motionevent MOVE {x} {y - d * JOY_R}")
        time.sleep(20)
        sh(f"input motionevent UP {x} {y - d * JOY_R}")
        move_s = time.time() - tm
        ts = timestats_layer(); r3 = disk_read_sectors(); g3 = game_read_MB()
        sh("dumpsys SurfaceFlinger --timestats -disable >/dev/null")
        res["move_s"] = round(move_s, 1); res["move_read_MB"] = MB(r2, r3)
        res["fwd_read_MB"] = MB(r2, r2b); res["back_read_MB"] = MB(r2b, r3)
        if g1 is not None:
            res["fwd_game_MB"] = g2b - g2; res["back_game_MB"] = g3 - g2b
        if ts:
            fps, tot, hv = ts
            n = sum(hv.values())
            res.update(fps=fps, frames=tot, p50=pct(hv, .5), p99=pct(hv, .99), max=max(k for k, v in hv.items() if v),
                       missed_pct=round(100 * sum(v for k, v in hv.items() if k >= 50) / n, 2),
                       ge100=sum(v for k, v in hv.items() if k >= 100))
            with open(os.path.join(out, f"p2p_{cond}.txt"), "w") as f:
                f.write(" ".join(f"{k}ms={v}" for k, v in sorted(hv.items()) if v) + "\n")
    res["game_alive"] = bool(sh(f"pidof {GAME}").strip())
    res["skin1"] = skin()
    res["gpu_cap1"] = sh("cat /sys/class/kgsl/kgsl-3d0/max_gpuclk").strip()
    m = re.search(r"Thermal Status: (\d+)", sh("dumpsys thermalservice | head -5"))
    res["thermal_status1"] = int(m.group(1)) if m else None
    if c:
        prog = sh(f"run-as {PKG} sh -c 'grep ^PROG files/run.log'")
        open(os.path.join(out, f"prog_{cond}.txt"), "w").write(prog)
        res["llm_alive"] = bool(sh(f"pidof {PKG}").strip())
        sh(f"run-as {PKG} sh -c 'rm -f files/fgs'; am force-stop {PKG}")
    sh(f"am force-stop {GAME}")
    return res


def main():
    out = sys.argv[1]; conds = sys.argv[2:] or ["NOLLM", "RESIDENT", "STREAM", "WIN3"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "log.txt"), "a") as log, open(os.path.join(out, "results.txt"), "a") as rf:
        for cond in conds:
            log.write(f"=== {cond} {time.strftime('%T')}\n"); log.flush()
            r = run(cond, out, log)
            rf.write(repr(r) + "\n"); rf.flush(); print(r, flush=True)


if __name__ == "__main__":
    main()
