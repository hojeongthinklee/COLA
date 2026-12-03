"""Throughput experiment: the six methods as explicit run configurations, and the plan (run list) of one memory budget.
k (in-flight pieces) and S (streaming slots) are independent."""
from pathlib import Path
import hashlib
import json
import re

from env import CONFIG, REPO

BASE = CONFIG['cola_dir']                       # device directory (scripts/device/config.sh: COLA_DIR)
BIN = CONFIG['bin_dir']
PROMPTS = CONFIG['prompts_dir']                 # <dataset>/<dataset>_<n>.txt
RESULTS = REPO/'results/throughput'             # host-side copies of the device results
OURS = CONFIG['ours']                           # COLA read window: in-flight pieces, piece size, piece order
MODELS = {name: dict(layers=m['total_layers'], budget=m['budget'], target=m['target'], draft=m['draft'])
          for name, m in CONFIG['models'].items()}
DATASETS = ('gsm8k', 'humaneval', 'mtbench')
CAPS = [*CONFIG['cpu_nominal_kHz'], CONFIG['gpu_nominal_Hz']]      # nominal clock limits: little cores, big cores, GPU

def device_env():
    """Paths and limits the device scripts are started with. config.json is the one place to set them; the defaults in
    scripts/device/config.sh are used only when a device script is started by hand."""
    env = dict(COLA_DIR=BASE, COLA_BIN=BIN, COLA_CACHE=BASE+'/cache', COLA_PROMPTS=PROMPTS,
               COLA_CPU0_MAX=CAPS[0], COLA_CPU6_MAX=CAPS[1], COLA_GPU_MAX=CAPS[2])
    for name, m in MODELS.items():
        env.update({'COLA_MODEL_'+name.upper(): m['target'], 'COLA_DRAFT_'+name.upper(): m['draft'],
                    'COLA_BUDGET_'+name.upper(): m['budget']})
    return tuple(f'{key}={value}' for key, value in env.items())
METHODS = ('resident_spec', 'resident_ar', 'ours', 'lever_dflash', 'flex_ffn', 'flex_gate_qkv')

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]

def case(model, method, slots, streamed, dataset='gsm8k', prompt=1, phase='measure'):
    if model not in MODELS or method not in METHODS or dataset not in DATASETS:
        raise ValueError('Unknown model/method/dataset')
    total = MODELS[model]['layers']
    if not (2 <= slots <= total and slots <= streamed <= total and 1 <= prompt <= 30):
        raise ValueError('Require 2 <= slots <= streamed <= layers and prompt 1..30')
    if phase not in ('measure', 'prep'):
        raise ValueError('Unknown phase')
    mode, pf, k, s, order, suffix, cache = 'spec', 0, 0, 0, '-', '-', 'full'
    layers = []
    actual_slots = 0
    if method == 'ours':
        layers = [(2*i+1)*total//(2*streamed) for i in range(streamed)]
        actual_slots, pf, k, s, order = slots, 1, OURS['inflight'], OURS['piece_MiB'], OURS.get('order') or '-'
    elif method == 'lever_dflash':
        # Equal resident-layer-plus-slot capacity is only an initial memory match.
        count = streamed - slots + 2
        layers, actual_slots = list(range(total-count, total)), 2
    elif method.startswith('flex_'):
        mode, layers, actual_slots = 'ar', list(range(total)), 3
        suffix = 'attn' if method == 'flex_ffn' else 'attn_output,ffn_up,ffn_down'
        cache = method
    elif method == 'resident_ar':
        mode = 'ar'
    row = dict(model=model, method=method, dataset=dataset, prompt=prompt, phase=phase,
               mode=mode, layers=layers, slots=actual_slots, preflush=pf,
               workers=k, piece_MiB=s, order=order, suffix=suffix, cache=cache,
               tokens=16 if phase == 'prep' else 128, context=2048,
               ours_slots=slots, ours_streamed=streamed)
    row['id'] = f'{model}_{method}_s{actual_slots}_n{len(layers)}_{dataset}_{prompt}_{phase}_{fingerprint(row)}'
    return row

def validate_case(row):
    expected = case(row['model'], row['method'], row['ours_slots'], row['ours_streamed'],
                    row['dataset'], row['prompt'], row['phase'])
    if row != expected:
        raise ValueError('Case differs from method definition; regenerate the plan')

def make_plan(model, slots, streamed, datasets=DATASETS, count=1, version=1):
    if version not in (1, 2):
        raise ValueError('Unsupported plan version')
    if not 1 <= count <= 30 or not datasets or len(set(datasets)) != len(datasets):
        raise ValueError('Choose unique datasets and 1..30 prompts')
    # Version 2 shares resident and FlexInfer references across memory budgets.
    # Their runtime configuration does not depend on ours' slots or layer count.
    def planned_case(method, dataset, prompt, phase='measure'):
        if version == 2 and method in ('resident_spec', 'resident_ar', 'flex_ffn', 'flex_gate_qkv'):
            return case(model, method, 3, MODELS[model]['layers'], dataset, prompt, phase)
        return case(model, method, slots, streamed if phase == 'measure' else MODELS[model]['layers'],
                    dataset, prompt, phase)

    rows = [planned_case(m, ds, p)
            for ds in datasets for p in range(1, count+1) for m in METHODS]
    # Explicit prep actions, never performed by plan/deploy/preflight/run.
    prep = [planned_case(m, datasets[0], 1, 'prep')
            for m in ('ours', 'flex_ffn', 'flex_gate_qkv')]
    return dict(version=version, protocol='fixed128_cold_decode',
                model=model, slots=slots, streamed=streamed, datasets=list(datasets), count=count,
                external_reference=dict(method='Lever original', executable=False,
                    note='Upstream plot uses externally supplied board values; never S25 measurements.'),
                prep=prep, runs=rows)

def load_plan(path):
    p = json.loads(Path(path).read_text(encoding='utf-8'))
    if p != make_plan(p['model'], p['slots'], p['streamed'], p['datasets'], p['count'], p['version']):
        raise ValueError('Plan mismatch; use the plan command')
    return p

def identifier(value):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise ValueError('Invalid identifier')
    return value
