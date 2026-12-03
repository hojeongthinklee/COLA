"""Five-prompt B* sweeps at long inputs (2026-11-11): four length-matched LongBench v1 prompts (multi-prompt logs in
results/bstar_8650/v1sweep_<task>[_b8]/B<b>_N<n>.log) plus the LongBench-E prompt measured at the same memory
(results/bstar_8650/ctxsweep_<gov_N15|qas_N21>[_b8]/B<b>_N<n>.log). Round per prompt = draft + verify + commit; the
averages are the plain mean over prompts (each prompt one equal-weight sample) and the round-weighted mean.
Usage: python scripts/host/bstar_v1_summary.py [gov|qas]"""
import glob, os, re, sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "bstar_8650")
TASKS = {"gov": (["v1sweep_gov", "v1sweep_gov_b8"], ["ctxsweep_gov_N15", "ctxsweep_gov15_b8"], 5),
         # qasper ~8k at the measured 8k knee B6 + 24 layers, KV-restore single runs per prompt (v1sweep_qas = B6 + 22, flat)
         "qas": (["ctxsweep_qas24kv_1", "ctxsweep_qas24kv_2", "ctxsweep_qas24kv_3", "ctxsweep_qas24kv_4"], [], 6)}


def blocks(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    parts = txt.split("=== PROMPT")[1:] or [txt]
    out = []
    for p in parts:
        n = re.search(r"prompt: (\d+) tokens", p)
        t = re.search(r"DFTree\s*: \d+ tok in \d+ ms.*rounds=(\d+) mean_accept=([0-9.]+)", p)
        f = re.search(r"draft=([0-9.]+).*verify=([0-9.]+) commit=([0-9.]+)", p)
        if n and t and f:
            out.append(dict(tok=int(n.group(1)), rounds=int(t.group(1)), acc=float(t.group(2)),
                            rnd=sum(map(float, f.groups()))))
    return out


for task in ((sys.argv[1:] or ["gov", "qas"]) if __name__ == "__main__" else []):
    v1dirs, edirs, bstar = TASKS[task]
    per = {}
    for d in v1dirs + edirs:
        for f in glob.glob(os.path.join(R, d, "B*_N*.log")):
            m = re.match(r"B(\d+)_N(\d+)\.log", os.path.basename(f))
            b, n = int(m.group(1)), int(m.group(2))
            src = "E" if d in edirs else "v1"
            for x in blocks(f):
                per.setdefault((b, n), []).append(dict(x, src=src))
    if not per:
        continue
    print(f"\n{task}: predicted B* = {bstar}")
    base4 = base5 = None
    rows = []
    for (b, n), xs in sorted(per.items()):
        v1 = [x for x in xs if x["src"] == "v1"]
        m4 = sum(x["rnd"] for x in v1) / len(v1) if v1 else None
        m5 = sum(x["rnd"] for x in xs) / len(xs)
        rows.append((b, n, xs, m4, m5))
        if b == bstar:
            base4, base5 = m4, m5
    for b, n, xs, m4, m5 in rows:
        p4 = f"{m4:7.1f} ({(m4 / base4 - 1) * 100:+5.1f} %)" if m4 and base4 else "      -          "
        p5 = f"{m5:7.1f} ({(m5 / base5 - 1) * 100:+5.1f} %)" if base5 and len(xs) == len(per[(bstar, n - b + bstar)]) else f"{m5:7.1f} (n={len(xs)})"
        each = " ".join(f"{x['rnd']:.0f}" for x in xs)
        print(f"B{b} + {n:2d}  v1 x{sum(x['src'] == 'v1' for x in xs)} mean {p4} | all {len(xs)} mean {p5} | per prompt {each}")
