"""Round-latency ablation on the Galaxy S25 (Qwen3-4B, GSM8K): components added one at a time at the same memory.

  python run_ablation.py preview
  python run_ablation.py run --count 10 --out results/ablation_4b      # --count 1 for a one-prompt pilot
  python run_ablation.py report --out results/ablation_4b
  python plot_ablation.py results/ablation_4b

Three memory points (Low = the knee, 7 of 36 layers streamed; Half = 18; Full = 36) x four stages:
  none       back-contiguous layers, 2 slots, no PREFLUSH
  placement  interleaved layers, 2 slots
  coord      + PREFLUSH (flash and GPU coordination)
  bstar      + B* = 3 slots and one more streamed layer (same resident layers + slots)
Every stage reads with the default reader (one pread per layer); the read window is not part of this ablation.
Uses the batch harness and scripts/device/run_batch.sh (one model load per configuration, decode gate per prompt,
stop at EOG or 128 tokens). Needs `run_throughput.py deploy` and the 4B cache (`run_throughput.py prep`).
Metric: sum(decode ms) / sum(rounds). A stage is valid only if it produced the same tokens and rounds as `none`.
"""
import argparse
import json
import re
import shlex
from pathlib import Path

from env import CONFIG
from run_throughput import BASE, EMPTY_ENV, Campaign, Phone, preflight, pull_batch
from tp_cases import CAPS, MODELS, PROMPTS, digest, save

REMOTE = BASE+'/ablation'
STAGES = ('none', 'placement', 'coord', 'bstar')
GATE = dict(COLA_BATCH_ROOT=REMOTE, COLA_EOG_STOP=1, COLA_SAMPLE_S=1, **CONFIG['gates']['ablation'])   # config.json; decode starts at skin <= 29.0 C


def plan(count=1):
    # Placement before B* as in the board ablation; the B* stage uses the throughput curve's evenly spaced set.
    placed = {7: [2,8,14,20,26,32],
              18: [1,3,5,7,9,11,13,15,18,20,22,24,26,28,30,32,34],
              36: list(range(15)) + list(range(16,36))}
    configs = []
    for point, n in [('low',7), ('half',18), ('full',36)]:
        for stage in STAGES:
            slots = 3 if stage == 'bstar' else 2
            streamed = n - (3 - slots)
            layers = ([(2*i+1)*36//(2*n) for i in range(n)] if stage == 'bstar'
                      else list(range(36-streamed,36)) if stage == 'none' else placed[n])
            assert len(layers) == streamed and len(set(layers)) == streamed
            resident = 36 - streamed
            assert resident + slots == 36 - n + 3
            configs.append(dict(point=point, stage=stage, layers=layers, slots=slots,
                                resident_layers=resident, layer_capacity=resident+slots,
                                preflush=int(stage in ('coord','bstar')),
                                reader='basic_pread', prompts=list(range(1,count+1))))
    return dict(model='Qwen3-4B', bstar=3, knee=7, half=18, full=36, skin_start_max_C=29, gpu_start_max_C=40,
                metric='sum(decode_ms) / sum(rounds)', configs=configs)


def report(root):
    manifest=json.loads((root/'manifest.json').read_text())
    caps=(CAPS[2],CAPS[0],CAPS[1])
    rows=[]
    for config in manifest['plan']['configs']:
        key=config['point']+'_'+config['stage']
        dest=root/key
        cases=[]
        for folder in sorted((dest/'cases').glob('*')):
            if not (folder/'FINISHED').exists(): continue
            log=(folder/'run.log').read_text(errors='replace')
            matches=re.findall(r'DFTree\s*:\s*(\d+) tok in ([\d.]+) ms .*?rounds=(\d+)',log)
            if len(matches)!=1: raise ValueError('Expected exactly one decode: '+str(folder))
            tokens,ms,rounds=matches[0]
            edges=[l.split() for l in (folder/'thermal_edges.txt').read_text().splitlines()]
            if len(edges)!=2: raise ValueError('Missing thermal boundaries')
            start,end=int(edges[0][1]),int(edges[1][1])
            samples=[l.split() for l in (folder/'therm.txt').read_text().splitlines()[1:]]
            during=[r for r in samples if len(r)==10 and start<=int(r[0])<=end]
            cap=any(int(r[4])<caps[0] or int(r[2])<caps[1] or int(r[3])<caps[2] for r in during)
            cap=cap or any(int(r[6])<caps[1] or int(r[7])<caps[0] for r in edges)
            cfg=(folder/'config.txt').read_text()
            if 'LLAMA_NO_EOG_STOP=' in cfg: raise ValueError('EOG setting mismatch')
            if re.search(r'^GGML_OPENCL_STREAM_(INFLIGHT|PIECE)=',cfg,re.M):
                raise ValueError('Window reader is not part of this ablation')
            output=re.findall(r'^TOKENS.*$',log,re.M)
            cases.append(dict(id=folder.name,tokens=int(tokens),decode_ms=float(ms),rounds=int(rounds),
                              cap_observed=cap,decode_start=edges[0],decode_end=edges[1],
                              decode_samples=len(during),token_lines=output,
                              decode_peak_kgsl_MiB=max((int(r[5])/1048576 for r in during),default=None),
                              decode_skin_max_C=max((float(r[1]) for r in during),default=None),
                              decode_gpu_max_C=max((int(r[9])/1000 for r in during),default=None),
                              valid=not cap and bool(during) and bool(output) and float(edges[0][2])<=29 and int(edges[0][4])<=40000))
        complete=len(cases)==len(config['prompts']) and (dest/'FINISHED').exists()
        rows.append(dict(**config,cases=cases,complete=complete,
                         valid=complete and all(c['valid'] for c in cases),
                         round_ms=sum(c['decode_ms'] for c in cases)/sum(c['rounds'] for c in cases) if cases else None))
    for row in rows:
        base=next(x for x in rows if x['point']==row['point'] and x['stage']=='none')
        row['reduction_percent']=100*(1-row['round_ms']/base['round_ms']) if row['round_ms'] and base['round_ms'] else None
        if row['complete'] and base['complete']:
            ref={c['id'].rsplit('_p',1)[1]:c for c in base['cases']}
            row['same_workload']=all(c['token_lines']==ref[c['id'].rsplit('_p',1)[1]]['token_lines'] and c['rounds']==ref[c['id'].rsplit('_p',1)[1]]['rounds'] for c in row['cases'])
            row['valid']=row['valid'] and row['same_workload']
    save(root/'results.json',rows)
    return rows


def run(count, root, phone):
    root.mkdir(parents=True,exist_ok=False)
    spec=plan(count)
    with Campaign(phone,'ablation'):
        dep,provenance=preflight(phone,dict(model='4b'))
        if not phone.exists(BASE+'/cache/4b/full/READY.json'): raise ValueError('Missing transformed-weight cache (run_throughput.py prep)')
        prompts=[f'{PROMPTS}/gsm8k/gsm8k_{i}.txt' for i in range(1,count+1)]
        hashes=phone.hashes([MODELS['4b']['target'],MODELS['4b']['draft']]+prompts)
        save(root/'manifest.json',dict(plan=spec,hashes={**dep['hashes'],**hashes},gate=GATE,device_script_sha256=digest(Path(__file__).parents[1]/'device/run_batch.sh'),
                                      execution='one model load per configuration; stop at EOG or 128 tokens'))
        phone.shell('mkdir','-p',REMOTE+'/runs')
        try:
            for cfg in spec['configs']:
                key=cfg['point']+'_'+cfg['stage']; tag=root.name+'_'+key
                dest=root/key; dest.mkdir()
                remote=REMOTE+'/runs/'+tag
                if phone.exists(remote): raise ValueError('Remote run already exists: '+remote)
                env=dict(model='4b',mode='spec',layers=','.join(map(str,cfg['layers'])),slots=cfg['slots'],
                         pf=cfg['preflush'],k=0,piece=0,order='-',suffix='-',cache='full')
                (dest/'runtime.env').write_text(''.join(f'{k}={shlex.quote(str(v))}\n' for k,v in env.items()),encoding='utf-8',newline='\n')
                (dest/'prompts.txt').write_text(''.join(p+'\n' for p in prompts),encoding='utf-8',newline='\n')
                (dest/'cases.txt').write_text(''.join(f'{key}_p{i}|gsm8k|{i}\n' for i in cfg['prompts']),encoding='utf-8',newline='\n')
                phone.shell('mkdir','-p',remote)
                for name in ('runtime.env','prompts.txt','cases.txt'): phone.adb('push',dest/name,remote+'/'+name)
                save(root/'status.json',dict(stage='running',condition=key,remote=remote))
                print('RUN '+key,flush=True)
                result=phone.shell(*EMPTY_ENV,*[f'{k}={v}' for k,v in GATE.items()],'sh',BASE+'/run_batch.sh',tag,timeout=18000,check=False)
                pull_batch(phone,remote,dest)
                (dest/'controller_output.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
                rows=report(root)
                if result.returncode or not next(r for r in rows if r['point']==cfg['point'] and r['stage']==cfg['stage'])['valid']:
                    raise ValueError('Condition failed validation: '+key)
                if (root/'STOP_AFTER_CURRENT').exists():
                    save(root/'status.json',dict(stage='stopped_after_current',condition=key)); return
            save(root/'status.json',dict(stage='complete',count=count))
        except BaseException as exc:
            save(root/'status.json',dict(stage='failed',error=str(exc))); raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action',choices=['preview','run','report'])
    p.add_argument('--out',type=Path); p.add_argument('--count',type=int,default=10)
    a=p.parse_args()
    if a.action=='preview': print(json.dumps(plan(a.count),indent=2))
    elif not a.out: p.error(a.action+' requires --out')
    elif a.action=='report': print(json.dumps([{k:r[k] for k in ('point','stage','round_ms','reduction_percent','valid')} for r in report(a.out.resolve())],indent=2))
    else: run(a.count,a.out.resolve(),Phone())
