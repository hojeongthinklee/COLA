"""Throughput experiment: checks one run (configuration actually applied, exact token count, clocks, temperatures,
unchanged cache) and aggregates the accepted runs of a plan."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from tp_cases import CAPS, RESULTS, load_plan, save, validate_case

CAPS = tuple(CAPS)                               # config.json: cpu_nominal_kHz, gpu_nominal_Hz

def parse(directory, row, hashes, allow_decode_clock_cap=False, allow_cpu_clock_cap=False,
          required_wakefulness='Awake'):
    validate_case(row)
    if required_wakefulness not in ('Awake','Dozing'):
        raise ValueError('Unknown required wakefulness')
    d = Path(directory)
    if not (d/'FINISHED').exists():
        raise ValueError('Incomplete run')
    log = (d/'run.log').read_text(encoding='utf-8', errors='replace')
    if re.search(r'^(FAIL|STOPPED)', log, re.M):
        raise ValueError('Failed or interrupted output')
    streaming = re.findall(r'weight streaming enabled: (\d+) layers, (\d+) slots', log)
    expected_stream = [(str(len(row['layers'])), str(row['slots']))] if row['layers'] else []
    if streaming != expected_stream:
        raise ValueError('Actual streaming layer/slot count differs')
    times = re.findall(r'MEASURE_DECODE_(BEGIN|END) epoch_ms=(\d+) mono_us=(\d+)', log)
    if len(times) != 2 or [t[0] for t in times] != ['BEGIN', 'END']:
        raise ValueError('Expected one measured decode interval')
    start, end = [(int(t[1])*1000000, int(t[2])) for t in times]
    if end[0] <= start[0] or end[1] <= start[1]:
        raise ValueError('Invalid decode interval')
    pattern = r'^(AR|DFTree)\s+: (\d+) tok in ([\d.]+) ms = ([\d.]+) tok/s'
    outputs = re.findall(pattern, log, re.M)
    if len(outputs) != 1 or outputs[0][0] != ('AR' if row['mode']=='ar' else 'DFTree'):
        raise ValueError('Wrong mode or multiple outputs')
    _, count, elapsed, _ = outputs[0]
    limits = re.findall(r'OUTPUT_LIMIT requested=(\d+) emitted=(\d+) computed=(\d+)', log)
    ids = re.findall(r'^TOKENS: ([\d ]+)$', log, re.M)
    if len(limits) != 1 or len(ids) != 1:
        raise ValueError('Missing output count or IDs')
    tokens = list(map(int, ids[0].split()))
    wanted = row['tokens']
    requested, emitted, computed = map(int, limits[0])
    ms = float(elapsed)
    mono_ms = (end[1]-start[1])/1000
    if ms <= 0 or abs(ms-mono_ms) > max(10, ms*.01):
        raise ValueError('Summary and decode clocks disagree')
    config = (d/'config.txt').read_text(encoding='utf-8')
    env = dict(line.split('=', 1) for line in config.splitlines()
               if re.match(r'^(LLAMA_|GGML_OPENCL_|LD_LIBRARY_PATH=)', line))
    actual = {Path(name).name:h for h,name in re.findall(r'^([0-9a-f]{64})\s+(\S+)$', config, re.M)}
    eog_stop='LLAMA_NO_EOG_STOP' not in env          # COLA_EOG_STOP=1 runs stop at the first EOG token
    if eog_stop:
        if (requested!=wanted or not 1<=emitted<=wanted or int(count)!=emitted
                or len(tokens)!=emitted or computed<emitted):
            raise ValueError('Incorrect EOG-stop emitted token count')
        eog_ids={int(v) for v in re.findall(r'print_info: EOG token\s+=\s+(\d+)',log)}
        if not eog_ids:
            raise ValueError('EOG token IDs are absent from the model log')
        first_eog=next((i for i,v in enumerate(tokens,1) if v in eog_ids),None)
        if (emitted<wanted and first_eog!=emitted) or (first_eog is not None and first_eog!=emitted):
            raise ValueError('Output did not stop at its first EOG token')
    elif (int(count), requested, emitted, len(tokens)) != (wanted,)*4 or computed < emitted:
        raise ValueError('Incorrect emitted token count')
    expected = {'LLAMA_NO_EOG_STOP':None if eog_stop else '1', 'LLAMA_DRAFT_NUBATCH':'32',
                'LLAMA_NCTX':'2048', 'LLAMA_NCTX_DRAFT':'2048',
                'GGML_OPENCL_STREAM_INFLIGHT': str(row['workers']) if row['workers'] else None,
                'GGML_OPENCL_STREAM_PIECE': str(row['piece_MiB']) if row['workers'] else None,
                'GGML_OPENCL_STREAM_ORDER': row['order'] if row['workers'] and row['order']!='-' else None,
                'GGML_OPENCL_STREAM_SLOTS': str(row['slots']) if row['layers'] else None,
                'GGML_OPENCL_STREAM_LAYERS': ','.join(map(str,row['layers'])) if row['layers'] else None,
                'GGML_OPENCL_STREAM_SUFFIX': row['suffix'] if row['suffix'] != '-' else None,
                'GGML_OPENCL_STREAM_PREFLUSH':'1' if row['preflush'] else None,
                'LLAMA_AR_ONLY':'1' if row['mode']=='ar' else None,
                'GGML_OPENCL_Q6K_GEMM':'0' if row['mode']=='ar' else '1',
                'GGML_OPENCL_TRANS_WEIGHT_MAX_ELEMS':'1000000000' if row['mode']=='spec' else None}
    for key, value in expected.items():
        if env.get(key) != value:
            raise ValueError('Configuration mismatch: ' + key)
    for key in ('GGML_OPENCL_STREAM_TIMELINE', 'GGML_OPENCL_STREAM_CACHE_BUFFERED', 'GGML_OPENCL_PROFILE'):
        if key in env:
            raise ValueError('Unexpected profiling or buffered-read switch: ' + key)
    for name, h in hashes.items():
        if actual.get(name) != h:
            raise ValueError('Hash mismatch: ' + name)
    minimum_battery=60                               # scripts/device/config.sh: COLA_MIN_BATTERY
    batch='LLAMA_BATCH_CONTROL' in env
    wrapper='run_batch.sh' if batch else 'run_one.sh'
    require_unplugged=False                          # the charger state is recorded, not required
    if batch:
        if not env.get('LLAMA_PROMPTS'):
            raise ValueError('Missing multiprompt controller configuration')
        if not (0 <= log.find('BATCH_PROMPT_BEGIN ') < log.find('MEASURE_DECODE_BEGIN') <
                log.find('MEASURE_DECODE_END') < log.find('BATCH_PROMPT_END ')):
            raise ValueError('Invalid multiprompt decode boundaries')
    if row['layers'] and row['phase']=='measure':
        before = list(d.glob('before_*.header'))
        if not before or any(not (d/('after_'+p.name[7:])).exists() or
                             p.read_bytes() != (d/('after_'+p.name[7:])).read_bytes() for p in before):
            raise ValueError('Missing or changed transform-cache header')
    raw = [line.split() for line in (d/'therm.txt').read_text().splitlines()[1:]]
    during = [r for r in raw if len(r)>=8 and start[0] <= int(r[0]) <= end[0]]
    if not during:
        raise ValueError('No decode thermal samples')
    caps = sum(tuple(map(int,r[2:5])) != CAPS for r in during)
    cpu_caps = sum(tuple(map(int,r[2:4])) != CAPS[:2] for r in during)
    gpu_caps = sum(int(r[4]) != CAPS[2] for r in during)
    reasons = []
    if allow_cpu_clock_cap:
        if gpu_caps: reasons.append('sampled_decode_gpu_clock_cap')
    elif caps and not allow_decode_clock_cap: reasons.append('sampled_decode_clock_cap')
    epoch_ms = (end[0]-start[0])/1000000
    if abs(epoch_ms-mono_ms) > max(100, mono_ms*.01): reasons.append('possible_suspend')
    for name in ('screen_before.txt', 'screen_after.txt'):
        if 'mWakefulness='+required_wakefulness not in (d/name).read_text():
            reasons.append(name+':wrong_wakefulness')
    levels, charging = [], []
    for name in ('battery_before.txt', 'battery_after.txt'):
        text = (d/name).read_text()
        level = re.search(r'level: (\d+)', text)
        plugged = 'powered: true' in text
        charging.append(plugged)
        if (require_unplugged and plugged) or not level or int(level[1]) < minimum_battery:
            reasons.append(name+(':charger_or_low_battery' if require_unplugged else ':low_or_unknown_battery'))
        if level: levels.append(int(level[1]))
    rounds = re.search(r'rounds=(\d+) mean_accept=([\d.]+)', log)
    result=dict(case=row, valid=not reasons, rejected_reasons=reasons, tokens=emitted,
                required_wakefulness=required_wakefulness,
                computed_tokens=computed, elapsed_ms=ms, tok_s=emitted*1000/ms,
                decode_cap_samples=caps, decode_samples=len(during),
                decode_clock_cap_accepted=bool(caps and allow_decode_clock_cap),
                decode_cpu_cap_samples=cpu_caps, decode_gpu_cap_samples=gpu_caps,
                decode_cpu_cap_accepted=bool(cpu_caps and allow_cpu_clock_cap),
                decode_peak_kgsl_MiB=max(int(r[5]) for r in during)/1048576,
                skin_max_C=max(float(r[1]) for r in during), battery_levels=levels,
                tokens_ids=tokens, tokens_sha256=hashlib.sha256(','.join(map(str,tokens)).encode()).hexdigest(),
                rounds=int(rounds[1]) if rounds else None,
                mean_accept=float(rounds[2]) if rounds else None,
                correctness='pending same-mode resident reference', phase=row['phase'])
    if (d/'thermal_edges.txt').exists() and any(len(r)>=10 for r in during):
        edges=[line.split() for line in (d/'thermal_edges.txt').read_text().splitlines()]
        if len(edges)!=2 or [r[0] for r in edges]!=['decode_start','decode_end'] or any(len(r)!=8 for r in edges):
            raise ValueError('Missing decode thermal edges')
        result['thermal_edges']={r[0]:dict(epoch_ns=int(r[1]),skin_C=float(r[2]),
            cpu_mC=int(r[3]),gpu_mC=int(r[4]),battery_deciC=int(r[5]),
            cpu0_max_kHz=int(r[6]),gpu_max_Hz=int(r[7])) for r in edges}
        result['decode_cpu_peak_mC']=max(int(r[8]) for r in during)
        result['decode_gpu_peak_mC']=max(int(r[9]) for r in during)
    result['battery_policy']=dict(wrapper=wrapper,minimum_percent=minimum_battery,charger_policy='recorded only')
    result['charging_observed']=charging
    return result

def compare_tokens(result, reference):
    # GPU AR and speculative GEMM may diverge near ties. Require same-mode equality
    # for streaming correctness; never conceal an AR/spec numerical difference.
    if result['case']['mode'] != reference['case']['mode']:
        raise ValueError('Use a resident reference of the same mode')
    if result['tokens_ids'] != reference['tokens_ids']:
        result['valid'] = False
        result['rejected_reasons'].append('tokens_differ_from_same_mode_resident')
        result['correctness'] = 'failed'
    else:
        result['correctness'] = 'identical to same-mode resident'
    return result

def aggregate(plan, results):
    groups, missing = {}, []
    cross_mode = []
    for row in plan['runs']:
        path = results/row['id']/'metrics.json'
        if not path.exists():
            missing.append(row['id']); continue
        m = json.loads(path.read_text(encoding='utf-8'))
        if m['case'] != row or not m['valid'] or m['correctness'] != 'identical to same-mode resident':
            raise ValueError('Unvalidated result: ' + row['id'])
        groups.setdefault((row['model'],row['method'],row['dataset']),[]).append(m)
    rows = []
    for (model,method,ds), values in groups.items():
        rows.append(dict(model=model,method=method,dataset=ds,prompts=len(values),
                    complete=len(values)==plan['count'],
                    tok_s=sum(v['tokens'] for v in values)*1000/sum(v['elapsed_ms'] for v in values),
                    decode_peak_kgsl_MiB=max(v['decode_peak_kgsl_MiB'] for v in values)))
    for ds in plan['datasets']:
        for i in range(1,plan['count']+1):
            refs = {}
            for mode in ('spec','ar'):
                row = next(r for r in plan['runs'] if r['method']=='resident_'+mode and r['dataset']==ds and r['prompt']==i)
                path = results/row['id']/'metrics.json'
                if path.exists(): refs[mode]=json.loads(path.read_text())['tokens_ids']
            if len(refs)==2:
                cross_mode.append(dict(dataset=ds,prompt=i,ar_spec_identical=refs['ar']==refs['spec']))
    return dict(complete=not missing, missing=missing, rows=rows, resident_ar_spec_tokens=cross_mode,
                memory_note='Global KGSL peak sampled strictly inside decode; not total physical RAM. Compare measured memory, not only nominal slots.',
                external_lever='Not measured on S25; excluded from these rows.')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--results',type=Path,default=RESULTS/'batch/results')
    args=parser.parse_args()
    report=aggregate(load_plan(args.plan),args.results)
    save(args.results/'summary.json',report)
    if report['rows']:
        with (args.results/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(report['rows'][0])); writer.writeheader(); writer.writerows(report['rows'])
    print(json.dumps(dict(complete=report['complete'],measured_groups=len(report['rows']),missing=len(report['missing']))))

if __name__ == '__main__': main()
