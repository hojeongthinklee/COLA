"""Read-only sensor capture from the PC during a run, across reboots: GPU clock cap, GPU zone temperatures, skin."""
import csv
import datetime
import json
import sys
import time
from pathlib import Path

from env import CONFIG
from protocol import read, save
from run_apps import Phone, temperatures


def main():
    root = Path(sys.argv[1]).resolve()
    cfg = CONFIG
    phone = Phone(cfg['serial'])
    sensors = [(f'/sys/class/thermal/thermal_zone{i}', f'gpuss-{i-23}') for i in range(23, 31)]
    cooling = [('/sys/class/thermal/cooling_device33', 'kgsl'),
               ('/sys/class/thermal/cooling_device40', 'gpu')]
    base = '/sys/class/kgsl/kgsl-3d0/'
    paths = [base+'max_gpuclk', base+'devfreq/cur_freq']
    def capture_command():
        return (clock+'; cat '+paths[0]+'; cat '+paths[1]+' 2>/dev/null || echo unavailable; '
                +'cat '+' '.join(paths[2:])+'; '+clock)
    paths += [p+'/temp' for p, _ in sensors]
    paths += [base+'thermal_pwrlevel', base+'max_pwrlevel']
    paths += [p+'/cur_state' for p, _ in cooling]
    columns = ['read_begin_mono_us', 'read_begin_wall_ms', 'gpu_max_Hz', 'gpu_current_Hz']
    columns += [n.replace('-', '_')+'_mC' for _, n in sensors]
    columns += ['thermal_pwrlevel', 'max_pwrlevel', 'kgsl_cooling_state', 'gpu_cooling_state',
                'read_end_mono_us', 'read_end_wall_ms']
    clock = cfg['remote']+'/clock'
    code = capture_command()
    save(root/'gpu_thermal_observer_manifest.json', dict(
        started_at=datetime.datetime.now().astimezone().isoformat(), sensors=dict(sensors),
        cooling_devices='Resolved by type on each connection; see gpu_thermal_sensor_mappings.jsonl', interval_s=1,
        raw_temperature_units='millidegrees Celsius', atomic_snapshot=False,
        note='Observer started by controller before first reboot. '
             'PC CSV only; same read-only sampling for all modes. Skin also in controller monitor.json.'))
    count, verified = 0, False
    existing = (root/'gpu_thermal_observer.csv').exists()
    include_model='model' in read(root/'status.json')
    prefix=['model','app','mode'] if include_model else ['app','mode']
    with (root/'gpu_thermal_observer.csv').open('a', newline='', encoding='utf-8') as f, \
            (root/'gpu_thermal_observer_errors.jsonl').open('a', encoding='utf-8') as errors:
        writer = csv.writer(f)
        if not existing:
            writer.writerow(prefix+columns+['skin_C'])
        f.flush()
        while True:
            try:
                state = read(root/'status.json')
            except (OSError, ValueError):
                # Atomic status replacement can briefly deny reads on Windows.
                # Keep sampling on the next tick instead of ending the observer.
                time.sleep(0.1)
                continue
            if state['stage'] in ('finished', 'failed', 'interrupted'):
                break
            try:
                if not verified:
                    types = phone.script('for p in /sys/class/thermal/cooling_device*; do '
                                         'echo "$p $(cat $p/type)"; done', timeout=5)
                    mapping = {line.split()[1]: line.split()[0] for line in types.splitlines()
                               if len(line.split()) == 2}
                    cooling = [(mapping[name], name) for name in ('kgsl', 'gpu')]
                    paths[-2:] = [p+'/cur_state' for p, _ in cooling]
                    code = capture_command()
                    for path, name in sensors+cooling:
                        if phone.cat(path+'/type') != name:
                            raise RuntimeError('Thermal sensor mapping changed: '+path)
                    with (root/'gpu_thermal_sensor_mappings.jsonl').open('a', encoding='utf-8') as mappings:
                        mappings.write(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),
                                                       sensors=dict(sensors), cooling_devices=dict(cooling)))+'\n')
                    verified = True
                fields = phone.script(code, timeout=5).split()
                values = [int(v) if v != 'unavailable' else None for v in fields]
                if len(values) != len(columns):
                    raise RuntimeError('Incomplete sensor read')
                skin = temperatures(phone)
                writer.writerow([state.get(k) for k in prefix]+values+[skin])
                f.flush()
                count += 1
            except Exception as e:
                verified = False
                errors.write(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),
                                             error=str(e)), ensure_ascii=False)+'\n')
                errors.flush()
            time.sleep(1)
    print('GPU_THERMAL_OBSERVER_SAMPLES='+str(count), flush=True)


if __name__ == '__main__':
    main()
