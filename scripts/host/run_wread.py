"""In-flight read window on the Galaxy S25: read bandwidth and decode speed of windowed readers against one pread per layer.

  python run_wread.py --out results/wread_k                         # single k1s1 k2s1 k3s1 k4s1 single, three blocks
  python run_wread.py --out results/wread_k --readers k2s1 k4s1 k2s2 --blocks 1
  python run_wread.py --out results/wread_k --report                # table from the pulled runs

Reader `kKsS` = K pieces of S MiB in flight; `single` = one pread per layer. Qwen3-4B, all 36 layers streamed, 4 slots,
PREFLUSH, GSM8K prompt 1, exactly 128 tokens, no other app running, ascending piece order (COLA_WIN_ORDER is not used:
this measures the window size). Every block is `single, readers..., single`; a block counts only if the two `single`
runs agree within 2 % in read time. Per reader:
  read_bw   median over layers of (bracketing singles' median read time of the layer / this reader's)
  tok_s     decode throughput relative to the mean of the bracketing singles
The read-bandwidth criterion is >= 98 % in every block. Uses scripts/device/run_one.sh with the flash-read timeline;
needs `run_throughput.py deploy` and the 4B cache (`run_throughput.py prep`).
This sweep sees only the LLM side. What a window does to other apps' reads is measured by run_seqtest.py.
"""
import argparse
import csv
import hashlib
import json
import re
import statistics as st
import time
from pathlib import Path

from run_throughput import BASE, EMPTY_ENV, Campaign, Phone, preflight
from env import CONFIG
from tp_cases import CAPS, MODELS, save

LAYERS = MODELS['4b']['layers']
GATE = dict(COLA_TIMELINE=1, **CONFIG['gates']['wread'])     # config.json; as measured: skin < 28 C, CPU < 33 C


def parse(d):
    log = (d/'run.log').read_text(encoding='utf-8', errors='replace')
    times = {p: (int(e)*1000000, int(m)) for p, e, m in re.findall(r'MEASURE_DECODE_(BEGIN|END) epoch_ms=(\d+) mono_us=(\d+)', log)}
    if set(times) != {'BEGIN', 'END'}: raise ValueError('Missing decode markers')
    rows = [r.split() for r in (d/'therm.txt').read_text().splitlines()[1:]]
    during = [r for r in rows if len(r) >= 8 and times['BEGIN'][0] <= int(r[0]) <= times['END'][0]]
    if not during: raise ValueError('No decode thermal samples')
    df = re.search(r'DFTree\s+: (\d+) tok in ([\d.]+) ms = ([\d.]+) tok/s\s+\| budget=(\d+) rounds=(\d+) mean_accept=([\d.]+)', log)
    output = re.search(r'OUTPUT_LIMIT requested=(\d+) emitted=(\d+) computed=(\d+)', log)
    toks = re.search(r'^TOKENS: ([\d ]+)', log, re.M)
    if not all([df, output, toks]): raise ValueError('Missing final output')
    ids = list(map(int, toks[1].split()))
    if int(df[1]) != 128 or len(ids) != 128 or output.groups()[:2] != ('128', '128'): raise ValueError('Not exactly 128 emitted tokens')
    # Only reads inside the decode interval: prefill and the cooling wait are excluded.
    per = {}
    for row in csv.reader((d/'timeline.csv').open()):
        if len(row) == 4 and row[0] == 'wread':
            layer, a, b = map(int, row[1:])
            if times['BEGIN'][1] <= a < b <= times['END'][1]: per.setdefault(str(layer), []).append((b-a)/1000)
    if set(per) != set(map(str, range(LAYERS))) or min(map(len, per.values())) < 3:
        raise ValueError('Missing decode read samples for one or more layers')
    reasons = []
    epoch_ms = (times['END'][0]-times['BEGIN'][0])/1000000; mono_ms = (times['END'][1]-times['BEGIN'][1])/1000
    if abs(epoch_ms-mono_ms) > max(100, mono_ms*.01): reasons.append('wall_and_monotonic_time_disagree_possible_suspend')
    if any('mWakefulness=Awake' not in (d/name).read_text() for name in ['screen_before.txt', 'screen_after.txt']): reasons.append('device_not_awake')
    caps = [r for r in during if list(map(int, r[2:5])) != CAPS]
    if caps: reasons.append('clock_cap_in_decode')
    return dict(tag=d.name, valid=not reasons, rejected_reasons=reasons, computed_tokens=int(output[3]), elapsed_ms=float(df[2]),
                tok_s=128000/float(df[2]), rounds=int(df[5]), decode_cap_samples=len(caps), skin_max_C=max(float(r[1]) for r in during),
                tokens_sha256=hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest(), tokens_ids=ids,
                round_tokens=[int(n) for n in re.findall(r'^RND .*tok=(\d+)', log, re.M)],
                per_layer_read_median_ms={l: st.median(v) for l, v in per.items()})


def compare_block(values):
    before, after = values[0], values[-1]
    layers = list(map(str, range(LAYERS)))
    def rr(v): return v['per_layer_read_median_ms']
    drift = st.median(rr(after)[l]/rr(before)[l] for l in layers)-1
    ref = {l: st.mean([rr(before)[l], rr(after)[l]]) for l in layers}
    ref_tps = st.mean([before['tok_s'], after['tok_s']])
    rows = [dict(reader=v['reader'], tag=v['tag'], read_bw_ratio=st.median(ref[l]/rr(v)[l] for l in layers),
                 tok_s=v['tok_s'], tok_s_ratio=v['tok_s']/ref_tps) for v in values[1:-1]]
    return dict(single_read_time_drift_ratio=drift, single_tok_s_drift_ratio=after['tok_s']/before['tok_s']-1,
                valid=abs(drift) <= .02, comparisons=rows)


def table(out):
    campaign = json.loads((out/'campaign.json').read_text())
    readers = list(dict.fromkeys(c['reader'] for b in campaign['blocks'] for c in b['comparisons']))
    print(f"{'reader':8s} {'window MiB':>10s} {'read BW % (per block)':>28s} {'tok/s % (per block)':>26s}  all blocks >= 98 %")
    for r in readers:
        obs = [c for b in campaign['blocks'] if b['valid'] for c in b['comparisons'] if c['reader'] == r]
        k, s = map(int, re.fullmatch(r'k(\d+)s(\d+)', r).groups())
        bw = ' / '.join('%.1f' % (100*c['read_bw_ratio']) for c in obs); tps = ' / '.join('%.1f' % (100*c['tok_s_ratio']) for c in obs)
        print(f"{r:8s} {k*s:>10d} {bw:>28s} {tps:>26s}  {bool(obs) and min(c['read_bw_ratio'] for c in obs) >= .98}")
    for i, b in enumerate(campaign['blocks'], 1):
        print(f"block {i}: single drift read {100*b['single_read_time_drift_ratio']:+.1f} % decode {100*b['single_tok_s_drift_ratio']:+.1f} %  valid={b['valid']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--readers', nargs='+', default=['k1s1', 'k2s1', 'k3s1', 'k4s1'])
    p.add_argument('--blocks', type=int, default=3)
    p.add_argument('--report', action='store_true')
    a = p.parse_args(); out = a.out.resolve()
    if a.report: table(out); return
    if any(not re.fullmatch(r'k\d+s\d+', r) for r in a.readers): p.error('readers are kKsS')
    out.mkdir(parents=True, exist_ok=True)
    phone = Phone(); campaign = dict(readers=a.readers, gate=GATE, blocks=[], complete=False); reference = None
    with Campaign(phone, 'wread'):
        preflight(phone, dict(model='4b'))
        if not phone.exists(BASE+'/cache/4b/full/READY.json'): raise ValueError('Missing transformed-weight cache (run_throughput.py prep)')
        for block in range(1, a.blocks+1):
            order = a.readers if block % 2 else a.readers[::-1]
            values = []
            for position, reader in enumerate(['single', *order, 'single'], 1):
                tag = f'{out.name}_b{block}_p{position}_{reader}'; d = out/tag; remote = BASE+'/results/'+tag
                if not (d/'metrics.json').exists():
                    if phone.exists(remote): raise RuntimeError('Earlier attempt on the phone; inspect and remove it: '+remote)
                    if any(out.glob('*/metrics.json')): time.sleep(45)        # rest between independent runs
                    k, s = (0, 0) if reader == 'single' else map(int, re.fullmatch(r'k(\d+)s(\d+)', reader).groups())
                    print('RUN '+tag, flush=True)
                    result = phone.shell(*EMPTY_ENV, *[f'{key}={v}' for key, v in GATE.items()], 'sh', BASE+'/run_one.sh', tag, '4b', 'spec',
                                         '0-35', 4, 1, k, s, '-', '-', 'full', 'gsm8k', 1, 128, 'measure', check=False)
                    d.mkdir(parents=True, exist_ok=True); phone.adb('pull', remote+'/.', d, check=False)
                    if result.returncode: raise RuntimeError(f'{tag} exited {result.returncode}: {result.stdout[-500:]} {result.stderr[-500:]}')
                    v = parse(d); v.update(block=block, position=position, reader=reader); save(d/'metrics.json', v)
                v = json.loads((d/'metrics.json').read_text())
                if not v['valid']: raise RuntimeError(f'{tag} rejected: {v["rejected_reasons"]}')
                reference = reference or v
                if (reference['tokens_ids'], reference['round_tokens'], reference['computed_tokens']) != (v['tokens_ids'], v['round_tokens'], v['computed_tokens']):
                    raise ValueError('Different generated tokens or accepted rounds; the runs are not comparable')
                values.append(v)
            campaign['blocks'].append(compare_block(values)); save(out/'campaign.json', campaign)
        campaign['complete'] = True; save(out/'campaign.json', campaign)
    table(out)


if __name__ == '__main__': main()
