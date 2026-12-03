"""B* 10-prompt sweep summary (2026-11-11): results/bstar_8650/multi/<model>_B<b>_N<n>/{summary.txt,mem.csv}.
Per configuration: round = sum over prompts of (draft + verify + commit) x rounds / total rounds; tok/s = total tokens /
total decode time. Checks that every configuration of a model produced the same rounds / accept per prompt (same output),
and reports the kgsl peak and the highest GPU thermal power level seen. Usage: python scripts/host/bstar_multi_summary.py"""
import csv, glob, os, re, json

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "bstar_8650", "multi")
out = {}
for d in sorted(glob.glob(os.path.join(R, "*_B*_N*"))):
    m = re.match(r"(\w+)_B(\d+)_N(\d+)", os.path.basename(d))
    if not m or not os.path.exists(os.path.join(d, "DONE")):
        continue
    model, b, n = m.group(1), int(m.group(2)), int(m.group(3))
    txt = open(os.path.join(d, "summary.txt"), encoding="utf-8", errors="replace").read()
    peak = int(re.search(r"peak_pg_MB=(\d+)", txt).group(1))
    prompts = []
    for blk in txt.split("=== PROMPT")[1:]:
        t = re.search(r"DFTree\s*: (\d+) tok in (\d+) ms.*rounds=(\d+) mean_accept=([0-9.]+)", blk)
        p = re.search(r"draft=([0-9.]+).*verify=([0-9.]+) commit=([0-9.]+)", blk)
        if t and p:
            prompts.append(dict(tok=int(t.group(1)), ms=int(t.group(2)), rounds=int(t.group(3)), acc=float(t.group(4)),
                                rnd=sum(map(float, p.groups()))))
    lvl = max(int(r["thermal_pwrlevel"]) for r in csv.DictReader(open(os.path.join(d, "mem.csv"))))
    tr = sum(x["rounds"] for x in prompts)
    out[model, b] = dict(N=n, peak=peak, prompts=len(prompts), lvl=lvl,
                         round=sum(x["rnd"] * x["rounds"] for x in prompts) / tr,
                         tps=sum(x["tok"] for x in prompts) / (sum(x["ms"] for x in prompts) / 1000),
                         sig=[(x["rounds"], x["acc"]) for x in prompts])
for model in ("4b", "8b"):
    rows = sorted((b, v) for (mm, b), v in out.items() if mm == model)
    if not rows:
        continue
    best = min(v["round"] for _, v in rows)
    same = len({json.dumps(v["sig"]) for _, v in rows}) == 1
    print(f"\n{model}: same output across configs = {same}")
    print("B  N   prompts peak_MB gpu_lvl  round_ms  vs_best   tok/s")
    for b, v in rows:
        print(f"{b}  {v['N']:<3} {v['prompts']:>7} {v['peak']:>7} {v['lvl']:>7}  {v['round']:8.1f}  {100 * (v['round'] / best - 1):+6.1f} %  {v['tps']:6.2f}")
json.dump({f"{m}_B{b}": v for (m, b), v in out.items()}, open(os.path.join(R, "summary.json"), "w"), indent=1)
