"""Throughput across memory budgets on the Galaxy S25 (shell harness, no app running).

  python run_throughput.py build                                    # harness binaries from tools/tree_spec_dflash.cpp
  python run_throughput.py deploy                                   # binaries, libraries and scripts/device/ to the phone
  python run_throughput.py plan  --model 4b --slots 3 --streamed 8 --datasets gsm8k --count 30 --plan P.json
  python run_throughput.py prep  --plan P.json                      # transformed-weight caches (once per model)
  python run_throughput.py run   --plan P.json [--methods ...] [--prompts ...]
  python run_throughput.py summarize --plan P.json
  python run_throughput.py curve --model 4b --slots 3 --streamed 6 7 8 10 12 16 20 24 28 32 36 --datasets gsm8k --count 30

A plan is one memory budget: `--streamed` layers streamed at `--slots` slots for COLA, and for every prompt the six
methods of tp_cases.py: resident_spec, resident_ar, ours (COLA), lever_dflash (back-contiguous layers, 2 slots, one
pread per layer), flex_ffn and flex_gate_qkv (FlexInfer-style per-tensor streaming, autoregressive). The resident and
FlexInfer runs do not depend on the budget and are shared between plans.
`run` loads the model once per method and dataset; for every prompt the harness prefills, the device script waits for
the decode-start gate (scripts/device/common.sh) and then 128 tokens are decoded. A run is accepted only if its tokens
equal the all-resident run of the same mode, no clock cap was sampled during decode and the cache did not change.
Throughput of a point = total tokens / total decode time; memory = peak kgsl allocation during decode.
Results: results/throughput/. `plan`, `summarize` and `preview` do not touch the phone.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from env import CONFIG, REPO, digest, ndk_tool
from tp_cases import BASE, BIN, DATASETS, METHODS, MODELS, PROMPTS, RESULTS, device_env, fingerprint, load_plan, make_plan, save
from tp_analyze import aggregate, compare_tokens, parse

PROTOCOL = 'fixed128_multi_prompt'
LOCAL_BIN = REPO/'llama.cpp/build-android-cl/bin'
DEVICE = REPO/'scripts/device'
ROOT = RESULTS/'batch'                       # multi-prompt runs: runs/<batch>/ raw, results/<case id>/ accepted
REMOTE = BASE+'/throughput'
HARNESS = ('tree_spec_dflash', 'tree_spec_dflash_batch')
LIBRARIES = ('libllama.so', 'libggml.so', 'libggml-base.so', 'libggml-cpu.so', 'libggml-opencl.so')
SCRIPTS = ('config.sh', 'common.sh', 'run_one.sh', 'run_batch.sh')
# Device scripts start with nothing inherited from the adb shell, plus the paths and limits of config.json.
EMPTY_ENV = ('env', '-i', 'PATH=/system/bin:/system/xbin:/vendor/bin', *device_env())


class Phone:
    def __init__(self, serial=None):
        self.serial = serial or CONFIG['serial']
        if not self.serial: raise ValueError('Set the phone serial in config.local.json or ANDROID_SERIAL')

    def adb(self, *args, check=True, timeout=2400):
        return subprocess.run(['adb', '-s', self.serial, *map(str, args)], check=check, timeout=timeout,
                              capture_output=True, text=True, encoding='utf-8', errors='replace')

    def shell(self, *args, **kw):
        return self.adb('shell', ' '.join(shlex.quote(str(x)) for x in args), **kw)

    def exists(self, path):
        return self.shell('test', '-e', path, check=False).returncode == 0

    def hashes(self, paths):
        output = self.shell('sha256sum', *paths).stdout
        return {line.split(None, 1)[1].strip(): line.split(None, 1)[0] for line in output.splitlines()}


# ---------------------------------------------------------------- build, deploy, preflight
def build():
    """The harness twice: single prompt, and several prompts per process (-DCOLA_BATCH). Needs the runtime libraries."""
    if not (LOCAL_BIN/'libllama.so').exists(): raise FileNotFoundError('Build the runtime first: '+str(LOCAL_BIN))
    src = REPO/'llama.cpp'
    for name, flags in zip(HARNESS, ([], ['-DCOLA_BATCH'])):
        subprocess.run([str(ndk_tool('clang++')), '--target=aarch64-linux-android31', '-std=c++17', '-O3', '-DNDEBUG', *flags,
                        '-I'+str(src/'include'), '-I'+str(src/'src'), '-I'+str(src/'ggml/include'), '-I'+str(REPO/'tools'),
                        str(REPO/'tools/tree_spec_dflash.cpp'), '-L'+str(LOCAL_BIN), '-lllama', '-lggml', '-lggml-base',
                        '-lggml-opencl', '-llog', '-ldl', '-static-libstdc++', '-Wl,--allow-shlib-undefined',
                        '-o', str(LOCAL_BIN/name)], check=True)
    omp = sorted(ndk_tool('clang++').parents[1].glob('lib/clang/*/lib/linux/aarch64/libomp.so'))
    if omp and b'libomp.so' in (LOCAL_BIN/'libggml-base.so').read_bytes():
        shutil.copyfile(omp[-1], LOCAL_BIN/'libomp.so')        # the runtime is built with OpenMP
    print('Built', ', '.join(HARNESS), 'in', LOCAL_BIN)


def bundle():
    files = {BIN+'/'+name: LOCAL_BIN/name for name in HARNESS+LIBRARIES}
    if (LOCAL_BIN/'libomp.so').exists(): files[BIN+'/libomp.so'] = LOCAL_BIN/'libomp.so'
    files.update({BASE+'/'+name: DEVICE/name for name in SCRIPTS})
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing: raise FileNotFoundError('Build first (README, "Build"): '+', '.join(missing))
    return files


def deploy(phone):
    files = bundle()
    if phone.exists(BASE+'/campaign.lock'): raise ValueError('Phone campaign lock exists')
    phone.shell('mkdir', '-p', BIN, BASE+'/results', REMOTE+'/runs')
    expected = {remote: digest(path) for remote, path in files.items()}
    for remote, path in files.items(): phone.adb('push', path, remote)
    phone.shell('chmod', '755', *[BIN+'/'+name for name in HARNESS])
    for name in SCRIPTS: phone.shell('sh', '-n', BASE+'/'+name)
    actual = phone.hashes(list(expected))
    if actual != expected: raise ValueError('Deployed file hash mismatch')
    save(RESULTS/'deployment.json', dict(base=BASE, serial=phone.serial, hashes=actual,
                                         note='Deployment only; no model execution or cache preparation.'))
    print('Deployed and verified; no inference executed.')


def preflight(phone, plan, require_ready=False):
    """The phone must hold exactly what was deployed and what is built locally; returns (deployment, provenance)."""
    path = RESULTS/'deployment.json'
    if not path.exists(): raise ValueError('Run deploy first')
    dep = json.loads(path.read_text())
    if {remote: digest(local) for remote, local in bundle().items()} != dep['hashes']:
        raise ValueError('Local build or scripts changed since deploy; deploy again')
    if phone.hashes(list(dep['hashes'])) != dep['hashes']: raise ValueError('Phone files differ from the deployment')
    model = MODELS[plan['model']]
    for required in [model['target'], model['draft']]:
        if not phone.exists(required): raise ValueError('Missing on the phone: '+required)
    provenance = dict(assets=fingerprint(dep['hashes']), models=phone.hashes([model['target'], model['draft']]), model=plan['model'])
    if require_ready:
        for cache in ('full', 'flex_ffn', 'flex_gate_qkv'):
            marker = f'{BASE}/cache/{plan["model"]}/{cache}/READY.json'
            if not phone.exists(marker) or json.loads(phone.shell('cat', marker).stdout) != provenance:
                raise ValueError('Cache prep missing/stale: '+cache)
    return dep, provenance


def prompt_path(row):
    return f'{PROMPTS}/{row["dataset"]}/{row["dataset"]}_{row["prompt"]}.txt'


def measurement_hashes(phone, dep, row, harness, wrapper):
    return {harness: dep['hashes'][BIN+'/'+harness], wrapper: dep['hashes'][BASE+'/'+wrapper],
            'libggml-opencl.so': dep['hashes'][BIN+'/libggml-opencl.so'], 'libllama.so': dep['hashes'][BIN+'/libllama.so'],
            Path(prompt_path(row)).name: phone.hashes([prompt_path(row)])[prompt_path(row)]}


def battery_hold_reason(status):
    """The charger is the user's business; only the battery floor blocks a run."""
    level = re.search(r'^\s*level:\s*(\d+)\s*$', status, re.M)
    if level is None: raise ValueError('Cannot read phone battery level')
    return 'recharge_before_next_run' if int(level.group(1)) <= 60 else None


class Campaign:
    """Local and phone lock, wake lock, STOP marker: one experiment at a time, cleaned up on every exit path."""
    def __init__(self, phone, name): self.phone, self.name = phone, name
    def __enter__(self):
        RESULTS.mkdir(parents=True, exist_ok=True)
        self.lock = RESULTS/'campaign.lock'
        with self.lock.open('x') as f: f.write(self.name)
        self.remote = self.wake = False
        try:
            p = self.phone
            p.shell('mkdir', BASE+'/campaign.lock'); self.remote = True
            running = p.shell('pidof', *HARNESS, CONFIG['package'], check=False).stdout.strip()
            if running: raise ValueError('Inference already running: '+running)
            if 'held=true' in p.shell('cmd', 'power', 'set-wakelock', 'list').stdout:
                raise ValueError('Another experiment owns a wake lock')
            if p.exists(BASE+'/STOP'): p.shell('rm', BASE+'/STOP')
            if 'held=true' not in p.shell('cmd', 'power', 'set-wakelock', 'acquire', 'SCREEN_BRIGHT_WAKE_LOCK').stdout:
                raise ValueError('Could not acquire wake lock')
            self.wake = True; p.shell('cmd', 'power', 'wakeup')
        except BaseException:
            self.__exit__(None, None, None); raise
        return self
    def __exit__(self, *exc):
        p = self.phone
        if self.remote:
            if exc and exc[0] is not None:          # interrupted: ask the device script to stop; never kill other processes
                p.shell('touch', BASE+'/STOP', check=False, timeout=15)
                stopped = True
                for _ in range(15):
                    if not p.shell('pidof', *HARNESS, check=False, timeout=15).stdout.strip(): break
                    time.sleep(1)
                else: stopped = False                   # still running: the marker stays so that it stops
                # Once nothing is left to stop, a marker left behind would make the next run (of any script) refuse to start.
                if stopped and not p.shell('pgrep', '-f', '[r]un_batch.sh|[r]un_one.sh', check=False, timeout=15).stdout.strip():
                    p.shell('rm', '-f', BASE+'/STOP', check=False, timeout=15)
            if self.wake: p.shell('cmd', 'power', 'set-wakelock', 'release', 'SCREEN_BRIGHT_WAKE_LOCK', check=False, timeout=15)
            p.shell('rmdir', BASE+'/campaign.lock', check=False, timeout=15)
        self.lock.unlink(missing_ok=True)


# ---------------------------------------------------------------- cache preparation (single-prompt runs, run_one.sh)
def prep(phone, plan):
    with Campaign(phone, 'prep'):
        dep, provenance = preflight(phone, plan)
        for row in plan['prep']:
            name = row['id']; remote = BASE+'/results/'+name; local = RESULTS/'prep'/name
            marker = f'{BASE}/cache/{row["model"]}/{row["cache"]}/READY.json'
            if phone.exists(marker) and json.loads(phone.shell('cat', marker).stdout) == provenance:
                print('cache ready: '+row['cache'], flush=True); continue
            if phone.exists(remote):
                # The output of a finished earlier preparation (another build or another device script was deployed
                # since) is replaced; an unfinished one is left for inspection.
                if not phone.exists(remote+'/FINISHED'):
                    raise ValueError('Unfinished earlier attempt on the phone; inspect and remove it: '+remote)
                phone.shell('rm', '-r', remote)
            if battery_hold_reason(phone.shell('dumpsys', 'battery').stdout):
                print(json.dumps(dict(complete=False, hold='recharge_before_next_run'))); return
            args = [name, row['model'], row['mode'], ','.join(map(str, row['layers'])) or 'none', row['slots'], row['preflush'],
                    row['workers'], row['piece_MiB'], row['order'], row['suffix'], row['cache'], row['dataset'], row['prompt'],
                    row['tokens'], row['phase']]
            print('PREP '+name, flush=True)
            result = phone.shell(*EMPTY_ENV, 'sh', BASE+'/run_one.sh', *args, check=False)
            local.mkdir(parents=True, exist_ok=True)
            phone.adb('pull', remote+'/.', local, check=False)
            if result.returncode: raise RuntimeError(f'{name} exited {result.returncode}: '+result.stderr[-500:])
            save(local/'case.json', row)
            metrics = parse(local, row, measurement_hashes(phone, dep, row, 'tree_spec_dflash', 'run_one.sh'))
            metrics['provenance'] = provenance; save(local/'metrics.json', metrics)
            if not metrics['valid']: raise ValueError('Rejected cache preparation: '+str(metrics['rejected_reasons']))
            save(local/'READY.json', provenance)
            phone.adb('push', local/'READY.json', marker)
            print(json.dumps(dict(id=name, cache=row['cache'], ready=True)), flush=True)


# ---------------------------------------------------------------- measured runs (several prompts per model load, run_batch.sh)
def extended_path(path):
    """Windows extended paths for the long per-case cache-header file names."""
    path = Path(path).resolve()
    return Path('\\\\?\\'+str(path)) if os.name == 'nt' else path


def pull_batch(phone, remote, directory, timeout=2400):
    """Keep adb's destination short enough for Windows cache-header paths."""
    with tempfile.TemporaryDirectory(prefix='s25_pull_') as staging:
        for attempt in range(3):
            result = phone.adb('pull', remote+'/.', staging, timeout=timeout, check=False)
            if result.returncode == 0: break
            if attempt == 2: raise RuntimeError('ADB pull failed: '+result.stderr.strip())
            time.sleep(1)
        shutil.copytree(staging, extended_path(directory), dirs_exist_ok=True)


def group_pending(plan, completed=()):
    groups = {}
    for row in plan['runs']:
        if row['id'] in completed: continue
        # Every model/context/reader setting is constant inside one process.
        key = (row['model'], row['dataset'], row['method'], row['mode'], tuple(row['layers']), row['slots'], row['preflush'],
               row['workers'], row['piece_MiB'], row['order'], row['suffix'], row['cache'], row['tokens'], row['context'])
        groups.setdefault(key, []).append(row)
    # Resident groups first: the streamed groups are checked against their tokens.
    return sorted(groups.values(), key=lambda g: (g[0]['dataset'], METHODS.index(g[0]['method'])))


def adopted(plan, provenance):
    done = set()
    for row in plan['runs']:
        path = ROOT/'results'/row['id']/'metrics.json'
        if not path.exists(): continue
        m = json.loads(path.read_text())
        if (m['case'] != row or m.get('provenance') != provenance or not m['valid'] or
                m['correctness'] != 'identical to same-mode resident'):
            raise ValueError(row['id']+' was measured with another build, device script or model file (or is invalid) and is '
                             'not mixed with new runs. Rename '+str(ROOT)+' to keep the old runs, then run again.')
        done.add(row['id'])
    return done


def import_completed(phone, directory, plan, dep, provenance):
    """Only complete prompts are accepted; an unfinished tail stays in the raw batch."""
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['provenance'] != provenance: raise ValueError('Batch provenance changed')
    wanted = {r['id']: r for r in plan['runs']}
    imported, rejected = [], []
    for index, row in enumerate(manifest['rows']):
        if row['id'] not in wanted: continue
        if wanted[row['id']] != row: raise ValueError('Batch case differs from plan')
        source = extended_path(directory/'cases'/row['id'])
        dest = extended_path(ROOT/'results'/row['id'])
        if (dest/'metrics.json').exists() or not (source/'FINISHED').exists() or (source/'rejected.json').exists(): continue
        try:
            m = parse(source, row, measurement_hashes(phone, dep, row, 'tree_spec_dflash_batch', 'run_batch.sh'))
        except ValueError as error:
            save(source/'rejected.json', dict(reason=str(error)))
            rejected.append((row['id'], str(error))); continue
        log = (source/'run.log').read_text(encoding='utf-8', errors='replace')
        begin = re.findall(r'^BATCH_PROMPT_BEGIN index=(\d+) prompt=(\S+)$', log, re.M)
        end = re.findall(r'^BATCH_PROMPT_END index=(\d+)$', log, re.M)
        if begin != [(str(index), prompt_path(row))] or end != [str(index)]:
            save(source/'rejected.json', dict(reason='Prompt identity/boundaries differ'))
            rejected.append((row['id'], 'Prompt identity/boundaries differ')); continue
        m['provenance'] = provenance
        m['execution'] = dict(protocol=PROTOCOL, batch=directory.name, index=index, raw_directory=str(source), prefill_reused=False)
        ref_row = next(r for r in plan['runs'] if r['dataset'] == row['dataset'] and r['prompt'] == row['prompt']
                       and r['method'] == 'resident_'+row['mode'])
        if ref_row['id'] == row['id']: ref = m
        else:
            ref = json.loads((ROOT/'results'/ref_row['id']/'metrics.json').read_text())
            if not ref['valid'] or ref['provenance'] != provenance: raise ValueError('Invalid resident reference')
        compare_tokens(m, ref)
        save(source/'metrics.json', m)
        if not m['valid']:
            save(source/'rejected.json', dict(reason=m['rejected_reasons']))
            rejected.append((row['id'], ', '.join(m['rejected_reasons']))); continue
        dest.mkdir(parents=True, exist_ok=True)
        # Write the accepted marker last; interrupted copies are recoverable.
        for file in source.iterdir():
            if file.is_file() and file.name != 'metrics.json': shutil.copyfile(file, dest/file.name)
        save(dest/'case.json', row); save(dest/'metrics.json', m)
        imported.append(row['id'])
        print(json.dumps(dict(id=row['id'], tok_s=m['tok_s'], batch=directory.name)), flush=True)
    if rejected:
        # The usual reason on this phone is a clock cap sampled during decode (the phone was warm): cool it, then the same
        # command measures only what is still missing.
        raise ValueError('Rejected runs (kept in the raw batch; run the same command again to retry them): '
                         + '; '.join(f'{name}: {reason}' for name, reason in rejected))
    return imported


def stage(rows, provenance):
    if len(group_pending({'runs': rows})) != 1: raise ValueError('Mixed configuration in batch')
    name = time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
    directory = ROOT/'runs'/name; directory.mkdir(parents=True)
    save(directory/'manifest.json', dict(protocol=PROTOCOL, rows=rows, provenance=provenance))
    row = rows[0]
    env = dict(model=row['model'], mode=row['mode'], layers=','.join(map(str, row['layers'])) or 'none', slots=row['slots'],
               pf=row['preflush'], k=row['workers'], piece=row['piece_MiB'], order=row['order'], suffix=row['suffix'], cache=row['cache'])
    (directory/'runtime.env').write_text(''.join(f'{k}={shlex.quote(str(v))}\n' for k, v in env.items()), encoding='utf-8', newline='\n')
    (directory/'prompts.txt').write_text(''.join(prompt_path(r)+'\n' for r in rows), encoding='utf-8', newline='\n')
    (directory/'cases.txt').write_text(''.join(f'{r["id"]}|{r["dataset"]}|{r["prompt"]}\n' for r in rows), encoding='utf-8', newline='\n')
    return directory


def execution_groups(plan, completed, methods=None, prompts=None):
    """Select work without dropping the resident rows needed for the token check."""
    selected = set(METHODS if methods is None else methods)
    if not selected or not selected <= set(METHODS): raise ValueError('Choose known methods')
    wanted = None if prompts is None else set(prompts)
    if wanted is not None and (not wanted or any(type(p) is not int or not 1 <= p <= plan['count'] for p in wanted)):
        raise ValueError('Choose prompt numbers within the plan')
    rows = [row for row in plan['runs'] if row['method'] in selected and (wanted is None or row['prompt'] in wanted)]
    scheduled = {row['id'] for row in rows}
    for row in rows:
        if row['id'] in completed: continue
        reference = next(r for r in plan['runs'] if r['dataset'] == row['dataset'] and r['prompt'] == row['prompt']
                         and r['method'] == 'resident_'+row['mode'])
        if reference['id'] not in completed and reference['id'] not in scheduled:
            raise ValueError('The selection needs an accepted resident reference first: '+reference['id'])
    return group_pending(dict(plan, runs=rows), completed)


def run(phone, plan, methods=None, prompts=None):
    selected = set(METHODS if methods is None else methods)
    with Campaign(phone, PROTOCOL):
        dep, provenance = preflight(phone, plan)
        needed = ({'full'} if selected & {'ours', 'lever_dflash'} else set()) | (selected & {'flex_ffn', 'flex_gate_qkv'})
        for cache in sorted(needed):
            marker = f'{BASE}/cache/{plan["model"]}/{cache}/READY.json'
            if not phone.exists(marker) or json.loads(phone.shell('cat', marker).stdout) != provenance:
                raise ValueError('Cache prep missing/stale (run prep): '+cache)
        for row in plan['runs']:
            if not phone.exists(prompt_path(row)): raise ValueError('Prompt missing on the phone: '+prompt_path(row))
        provenance = dict(protocol=PROTOCOL, **provenance)
        # Recover FINISHED prompts even if the host stopped before importing them.
        wanted = {row['id'] for row in plan['runs'] if row['method'] in selected and (prompts is None or row['prompt'] in prompts)}
        for manifest in sorted((ROOT/'runs').glob('*/manifest.json')):
            directory = manifest.parent; recorded = json.loads(manifest.read_text())
            if recorded['provenance'] != provenance: continue
            if not [r['id'] for r in recorded['rows'] if r['id'] in wanted and not (ROOT/'results'/r['id']/'metrics.json').exists()]: continue
            remote = REMOTE+'/runs/'+directory.name
            if phone.exists(remote): pull_batch(phone, remote, directory)
            import_completed(phone, directory, plan, dep, provenance)
        groups = execution_groups(plan, adopted(plan, provenance), selected, prompts)
        if not groups:
            print('All selected prompts already completed.')
        for rows in groups:
            if battery_hold_reason(phone.shell('dumpsys', 'battery').stdout):
                print(json.dumps(dict(complete=False, hold='recharge_before_next_run'))); return
            directory = stage(rows, provenance); remote = REMOTE+'/runs/'+directory.name
            phone.shell('mkdir', '-p', remote)
            for file in directory.iterdir(): phone.adb('push', file, remote+'/'+file.name)
            print(json.dumps(dict(batch=directory.name, method=rows[0]['method'], dataset=rows[0]['dataset'], prompts=len(rows))), flush=True)
            result = phone.shell(*EMPTY_ENV, 'sh', BASE+'/run_batch.sh', directory.name, check=False, timeout=72000)
            pull_batch(phone, remote, directory)
            import_completed(phone, directory, plan, dep, provenance)
            if result.returncode:
                if (directory/'HOLD').exists():
                    print('Battery hold; completed prompts saved. Run again with the same plan.'); return
                raise RuntimeError('Batch stopped; raw results kept: '+str(directory))
        report = aggregate(plan, ROOT/'results')
        save(ROOT/f'summary_{plan["model"]}_s{plan["slots"]}_n{plan["streamed"]}.json', report)
        print('Completed plan.' if report['complete'] else 'Plan not complete yet: '+str(len(report['missing']))+' runs missing.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['build', 'deploy', 'plan', 'preview', 'prep', 'run', 'summarize', 'curve'])
    p.add_argument('--model', choices=MODELS, default='4b')
    p.add_argument('--slots', type=int)
    p.add_argument('--streamed', type=int, nargs='+', help='streamed layers of COLA; curve takes several')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=['gsm8k'])
    p.add_argument('--count', type=int, default=1, help='prompts 1..count of every dataset')
    p.add_argument('--plan', type=Path)
    p.add_argument('--methods', nargs='+', choices=METHODS)
    p.add_argument('--prompts', nargs='+', type=int)
    args = p.parse_args()
    if args.action == 'build': build(); return
    if args.action == 'deploy': deploy(Phone()); return
    if args.action in ('plan', 'curve'):
        if args.slots is None or not args.streamed: p.error(args.action+' requires --slots and --streamed')
        if args.action == 'plan' and len(args.streamed) != 1: p.error('plan takes one --streamed value')
        plans = []
        for n in args.streamed:
            plan = make_plan(args.model, args.slots, n, args.datasets, args.count, 2)
            path = args.plan if args.action == 'plan' and args.plan else RESULTS/'plans'/f'{args.model}_s{args.slots}_n{n}_{"-".join(args.datasets)}_{args.count}.json'
            if path.exists() and load_plan(path) != plan: raise ValueError('Existing plan differs: '+str(path))
            save(path, plan); plans.append((path, plan))
            print(json.dumps(dict(path=str(path), measurements=len(plan['runs']), cache_prep=len(plan['prep']), phone_executed=False)))
        if args.action == 'curve':
            phone = Phone()
            for path, plan in plans:
                print('PLAN '+str(path), flush=True); run(phone, plan, args.methods, args.prompts)
        return
    if not args.plan: p.error(args.action+' requires --plan')
    plan = load_plan(args.plan)
    if args.action == 'preview':
        groups = group_pending(plan)
        print(json.dumps(dict(protocol=PROTOCOL, prompts=len(plan['runs']), model_loads=len(groups),
              groups=[dict(method=g[0]['method'], dataset=g[0]['dataset'], prompts=len(g)) for g in groups], phone_executed=False), indent=2))
    elif args.action == 'summarize':
        report = aggregate(plan, ROOT/'results')
        save(ROOT/f'summary_{plan["model"]}_s{plan["slots"]}_n{plan["streamed"]}.json', report)
        print(json.dumps(report, indent=2))
    elif args.action == 'prep': prep(Phone(), plan)
    else: run(Phone(), plan, args.methods, args.prompts)


if __name__ == '__main__': main()
