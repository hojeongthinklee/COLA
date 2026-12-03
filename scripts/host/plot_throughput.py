"""Throughput against measured memory, one figure per model and dataset, from the accepted runs of run_throughput.py.

  python plot_throughput.py [results/throughput] [out dir]

Reads results/throughput/plans/*.json and batch/results/<case id>/metrics.json. One point per plan and method:
  throughput = 1000 * sum(tokens) / sum(decode ms)        memory = max over the prompts of the peak kgsl allocation
The resident and FlexInfer runs do not depend on the memory budget, so each appears once. Points of a plan that is not
complete are drawn hollow with the number of prompts they hold. Writes <model>_<dataset>.png and points.csv.
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from env import REPO

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else REPO/'results/throughput'
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT/'figures'
STYLE = dict(ours=('COLA', '#2a78d6', 'o-'), lever_dflash=('Lever + DFlash', '#eb6834', 's-'),
             resident_spec=('All resident, DFlash', '#1baf7a', '*'), resident_ar=('All resident, AR', '#52514e', 'D'),
             flex_ffn=('FlexInfer-style (attn resident)', '#6250d6', '^'), flex_gate_qkv=('FlexInfer-style (gate, QKV resident)', '#e87ba4', 'v'))

points = {}
for path in sorted((ROOT/'plans').glob('*.json')):
    plan = json.loads(path.read_text(encoding='utf-8'))
    groups = {}
    for row in plan['runs']:
        m = ROOT/'batch/results'/row['id']/'metrics.json'
        if not m.exists(): continue
        v = json.loads(m.read_text(encoding='utf-8'))
        if not v['valid'] or v['correctness'] != 'identical to same-mode resident': continue
        groups.setdefault((plan['model'], row['dataset'], row['method']), []).append(v)
    for (model, ds, method), values in groups.items():
        shared = method.startswith(('resident_', 'flex_'))
        key = (model, ds, method, None if shared else plan['streamed'])
        entry = dict(model=model, dataset=ds, method=method, N=None if shared else plan['streamed'], slots=plan['slots'],
                     prompts=len(values), planned=plan['count'], tokens=sum(v['tokens'] for v in values),
                     decode_ms=sum(v['elapsed_ms'] for v in values),
                     tok_s=1000*sum(v['tokens'] for v in values)/sum(v['elapsed_ms'] for v in values),
                     memory_MiB=max(v['decode_peak_kgsl_MiB'] for v in values))
        if key not in points or entry['prompts'] > points[key]['prompts']: points[key] = entry
if not points: sys.exit('No accepted runs under '+str(ROOT))
OUT.mkdir(parents=True, exist_ok=True)
rows = sorted(points.values(), key=lambda r: (r['model'], r['dataset'], r['method'], r['N'] or 0))
with (OUT/'points.csv').open('w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
for model, ds in sorted({(r['model'], r['dataset']) for r in rows}):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for method, (label, color, fmt) in STYLE.items():
        sel = sorted((r for r in rows if (r['model'], r['dataset'], r['method']) == (model, ds, method)), key=lambda r: r['memory_MiB'])
        if not sel: continue
        ax.plot([r['memory_MiB'] for r in sel], [r['tok_s'] for r in sel], fmt, color=color, label=label, lw=2, ms=7)
        for r in sel:
            if r['prompts'] < r['planned']:
                ax.plot(r['memory_MiB'], r['tok_s'], 'o', ms=11, mfc='none', mec=color)
                ax.annotate(f"{r['prompts']}/{r['planned']}", (r['memory_MiB'], r['tok_s']), xytext=(0, 9), textcoords='offset points', ha='center', fontsize=7)
            elif r['N'] is not None:
                ax.annotate(f"N={r['N']}", (r['memory_MiB'], r['tok_s']), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=7, color='#52514e')
    ax.set_xlabel('Peak GPU memory during decode (MiB, kgsl)'); ax.set_ylabel('Throughput (tok/s)')
    ax.set_title(f'Galaxy S25, {model.upper()}, {ds}: tokens / decode time over the prompts of each point', loc='left', fontsize=10)
    ax.grid(alpha=.25); ax.set_ylim(bottom=0)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT/f'{model}_{ds}.png', dpi=160); plt.close(fig)
    print(OUT/f'{model}_{ds}.png')
