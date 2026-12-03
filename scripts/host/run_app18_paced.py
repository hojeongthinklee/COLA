#!/usr/bin/env python3
"""Laptop-driven 18-layer app runs with per-op cooling (2026-10-30), for the heavy ops that heat the board:
  genshin: Genshin Impact cold start, launch -> title ("START GAME"), detected on raw screencaps (genshin.state);
           before every run: force-stop, `am kill-all`, drop caches, 60 s (as in the earlier board Genshin runs)
  track  : SuperTuxKart Black Forest time-trial load (Start Race tap -> race start from the in-race timer of a screenshot
           ~12 s later, scripts/host/stk_timer_ocr.py; includes the countdown), menus navigated first, caches dropped before the tap
One LLM per condition (llm18.sh, same LLM as run_app18.sh), paused (LLAMA_PAUSE_FILE: weights and KV stay) during the
preparation and cool-down; before each op: skin < 40 C (sysfs skin-msm-therm), resume, 5 s settle, op, pause. So the LLM
decodes only around the ops and every op starts cool. ops.csv as in run_app18.sh plus the decode window of each op
(dmono0/dmono1, dwall0/dwall1 = resume .. pause), which scripts/host/plot_app18.py uses for the LLM numbers.
    DEV=board python run_app18_paced.py <genshin|track> <out_dir> [N=3] [COND ...]
"""
import os, subprocess, sys, time
os.environ["DEV"] = "board"
import genshin as g

APP, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 3
CONDS = sys.argv[4:] or ["none", "res", "full", "idle", "seq1", "win3"]
H = os.environ.get("COLA_DIR", "/data/local/tmp/cola")   # device-side COLA_DIR
REC = os.environ.get("REC") == "1"      # track only: record the screen around each tap
MODEL = os.environ.get("MODEL", "4b")   # 8b: Llama-3.1-8B, all 32 layers streamed, slots 3 (llm18.sh)
BO = f"{H}/app18/{APP}_paced" + ("" if MODEL == "4b" else f"_{MODEL}")
SP, SA = "org.supertuxkart.stk", "org.supertuxkart.stk/.SuperTuxKartActivity"
sh = g.sh
os.makedirs(OUT, exist_ok=True)


def skin():
    return int(sh("for z in /sys/class/thermal/thermal_zone*; do [ \"$(cat $z/type)\" = skin-msm-therm ] && cat $z/temp; done").split()[0])


def cool(lim=40000):
    for _ in range(90):
        if skin() < lim:
            return
        time.sleep(10)


def clocks():
    m, w = sh("awk '/^now at/{print int($3/1000000); exit}' /proc/timer_list; date +%s%3N").split()
    return int(m), int(w)


def llm(cmd, c):
    return sh(f"COLA_DIR={H} MODEL={MODEL} sh {H}/llm18.sh {cmd} {c} {BO}", timeout=300).strip()


def prep(c):
    if APP == "genshin":
        sh(f"am force-stop {g.GAME}; am kill-all; sync; echo 3 > /proc/sys/vm/drop_caches"); time.sleep(60)
    else:
        wake(); sh(f"am force-stop {SP}; am start -W -n {SA} >/dev/null 2>&1"); time.sleep(15)
        for x, y in ((768, 640), (2154, 908), (520, 744), (190, 810)):
            sh(f"input tap {x} {y}"); time.sleep(3)


def wake():   # the screen goes off during the 60 s prep wait and the cool-down
    sh("input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; input keyevent KEYCODE_HOME"); time.sleep(2)


def op(c, i, log):
    """Runs one measured op; returns (value, mono0, mono1, wall0, wall1)."""
    if APP == "genshin":
        rp = None
        if REC:   # 11-09: screen recording of the launch, to split it into splash / loading phases; stopped by PID at the title
            rp = sh(f"nohup screenrecord --time-limit 60 --bit-rate 8000000 {BO}/rec_{c}_{i}.mp4 >/dev/null 2>&1 & echo $!").strip()
            time.sleep(1)
        m0, w0 = clocks(); t0 = time.time()
        sh(f"monkey -p {g.GAME} -c android.intent.category.LAUNCHER 1 >/dev/null 2>&1")
        last = None; val = None
        while time.time() - t0 < 150:
            f = g.shot(); st = g.state(f); t = time.time() - t0
            if st != last:
                log.write(f"  {c} {i} t={t:.2f} {st}\n"); log.flush(); last = st
            if st == "title":
                val = round(1000 * t); break
        m1, w1 = clocks()
        if rp:
            time.sleep(1); sh(f"kill -INT {rp}"); time.sleep(2)
        sh(f"am force-stop {g.GAME}")
        return val, m0, m1, w0, w1
    sh("sync; echo 3 > /proc/sys/vm/drop_caches"); time.sleep(2)
    if REC:   # 11-09: screen recording around the tap, to time the countdown and check the in-race timer against real time
        sh(f"nohup screenrecord --time-limit 17 --bit-rate 8000000 {BO}/rec_{c}_{i}.mp4 >/dev/null 2>&1 &"); time.sleep(2)
    m0, w0 = clocks()
    sh("input tap 2004 940"); time.sleep(12)
    ts = sh(f"screencap -p /dev/null; awk '/^now at/{{print int($3/1000000); exit}}' /proc/timer_list; screencap -p {BO}/track_{c}_{i}.png").split()[0]
    if REC:
        time.sleep(5)
    m1, w1 = clocks()
    sh(f"am force-stop {SP}")
    return f"shot@{ts}", m0, int(ts), w0, w1


sh(f"mkdir -p {BO}; rm -f {BO}/*; svc power stayon usb; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard")
ops = open(os.path.join(OUT, "ops.csv"), "w")
ops.write("kind,cond,i,value,mono0,mono1,wall0,wall1,llm_before,llm_after,skin,dmono0,dmono1,dwall0,dwall1,gpu_cap\n")
log = open(os.path.join(OUT, "out.txt"), "a")
for c in CONDS:
    if c != "none":
        r = llm('start', c); log.write(f"{c} start: {r}\n"); log.flush()
        if "pid=" not in r:
            sys.exit(f"LLM did not start for {c}: {r!r}")
    for i in range(1, N + 1):
        prep(c)
        cool()
        if APP == "genshin":
            wake()
        s0 = skin(); cap = sh("cat /sys/class/kgsl/kgsl-3d0/thermal_pwrlevel").strip()
        if c != "none":
            llm("go" if i == 1 else "resume", c)
        dm0, dw0 = clocks()
        time.sleep(5)
        a0 = llm("alive", c) if c != "none" else "0"
        val, m0, m1, w0, w1 = op(c, i, log)
        a1 = llm("alive", c) if c != "none" else "0"
        if c != "none":
            llm("pause", c)
        dm1, dw1 = clocks()
        ops.write(f"{APP},{c},{i},{val},{m0},{m1},{w0},{w1},{a0},{a1},{s0},{dm0},{dm1},{dw0},{dw1},{cap}\n"); ops.flush()
        log.write(f"{c} {i} value={val} skin0={s0} gpu_cap0={cap} llm={a0}{a1}\n"); log.flush()
    if c != "none":
        log.write(f"{c} stop: {llm('stop', c)}\n"); log.flush()
ops.close()
subprocess.run(g.ADB + ["pull", f"{BO}/.", OUT], capture_output=True)
sh("input keyevent KEYCODE_HOME")
log.write("PACEDDONE\n"); log.close()
