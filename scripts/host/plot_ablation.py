"""Round-latency ablation figure from run_ablation.py's results.json: normalized to `none` at each memory point.

  python plot_ablation.py results/ablation_4b        # writes ablation.png and ablation.csv there
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]).resolve()
data = json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
rows = {(r['point'], r['stage']): r for r in data}
points = [('low', 'Low (7/36)'), ('half', 'Half (18/36)'), ('full', 'Full (36/36)')]
stages = [('none', 'None', '#b3b2ab'), ('placement', '+Placement', '#9ec5f4'), ('coord', '+Coord.', '#5598e7'), ('bstar', '+B*', '#1c5cab')]
if len(data) != 12 or not all(r['valid'] and r['complete'] and r.get('same_workload', True) for r in data):
    raise ValueError('Ablation data are incomplete or invalid; see results.json')
prompts = len(data[0]['prompts'])

fig, ax = plt.subplots(figsize=(8.6, 4.4))
height = 0.18
for index, (point, label) in enumerate(points):
    base = rows[point, 'none']['round_ms']
    center = (2-index)*1.08
    for j, (stage, legend, color) in enumerate(stages):
        row = rows[point, stage]
        y = center + (1.5-j)*height
        ratio = row['round_ms']/base
        ax.barh(y, ratio, height=height*0.9, color=color, label=legend if index == 0 else None)
        caption = f"{row['round_ms']:.1f} ms" if stage == 'none' else f"-{100*(1-ratio):.1f}%"
        ax.text(ratio+0.012, y, caption, va='center', ha='left', fontsize=8)
ax.set_yticks([2.16, 1.08, 0], [p[1] for p in points])
ax.set_xlim(0, 1.29)
ax.set_xlabel('Round latency, normalized to None at the same memory')
ax.axvline(1, color='0.4', linestyle='--', linewidth=0.8)
ax.grid(axis='x', alpha=0.18); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.14), frameon=False)
ax.set_title(f'Galaxy S25, Qwen3-4B, GSM8K prompts 1-{prompts}', pad=25)
fig.text(0.5, 0.01, 'B* = 3; before B* two buffers and one more resident layer (same resident layers + buffers).', ha='center', fontsize=8, color='0.35')
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig(ROOT/'ablation.png', dpi=180)
with (ROOT/'ablation.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(('point', 'stage', 'streamed_layers', 'resident_layers', 'slots', 'preflush', 'round_ms', 'normalized_round_latency', 'reduction_percent'))
    for point, _ in points:
        base = rows[point, 'none']['round_ms']
        for stage, _, _ in stages:
            r = rows[point, stage]
            writer.writerow((point, stage, len(r['layers']), r['resident_layers'], r['slots'], r['preflush'], round(r['round_ms'], 3),
                             round(r['round_ms']/base, 4), None if stage == 'none' else round(r['reduction_percent'], 2)))
print(ROOT/'ablation.png')
