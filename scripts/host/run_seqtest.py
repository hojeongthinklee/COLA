"""Does a sequential weight stream make another app's small reads wait inside the UFS? Both sides are synthetic
(tools/ufsk2.cpp): no LLM, no GPU, no app.

  python run_seqtest.py --out results/seq_check --only nostream k1_seq k2_seq k2_shuffle --reps 1    # 3 min go / no-go
  python run_seqtest.py --out results/seq_a                       # the base conditions, 3 repetitions
  python run_seqtest.py --out results/seq_b --group cause2 --trace   # release trigger, CPU pinning, one stream or two
  python run_seqtest.py --out results/seq_c --group cause3 --trace   # edge of the in-flight size window
  python run_seqtest.py --out ... --dry                           # print the commands, touch nothing

One condition = start the stream reader on the phone (k threads reading the 8B transformed-weight cache with O_DIRECT,
like the runtime's reader), wait, run the probe reader (one 4 KiB read at a time from another file, each timed) for
--probe_s seconds, stop. Conditions run in a shuffled order inside each repetition; the phone must be at or below
--skin_max before each one (a fan shortens the waits a lot). The table counts probe reads over 5 ms.
Look at k2_seq against k1_seq / k2_shuffle / nostream first: if k2_seq shows no reads over 5 ms, this phone's storage
does not have the behaviour and the other conditions mean nothing.
--trace adds a kernel trace (perfetto, ufshcd_command) for the first repetition; trace_check.py reads it.
"""
import argparse, csv, json, random, re, statistics, subprocess, sys, time
from pathlib import Path

from env import CONFIG, HERE, PACKAGE, REPO, ndk_tool

REMOTE_BIN = CONFIG['remote']+'/ufsk2'
LLM_PACKAGE = PACKAGE
SEQ = CONFIG['seqtest']

SECOND_STREAM_FILE = SEQ['second_stream_file']     # any other large file; read as plain 117 MiB spans
# name -> (stream options or None or a list of them (one process each), probe options). Stream defaults: 1 MiB pieces, whole-layer barrier only.
CONDITIONS = {
    'nostream':      (None, {}),
    # controls: reader count, order untouched
    'k1_seq':        (dict(k=1), {}),
    'k2_seq':        (dict(k=2), {}),                      # the S25 stall condition
    'k3_seq':        (dict(k=3), {}),
    'k4_seq':        (dict(k=4), {}),
    # same k=2, same bytes, same piece size; only the address order inside a layer changes
    'k2_shuffle':    (dict(k=2, order='shuffle'), {}),     # no two consecutive pieces adjacent
    'k2_runs4':      (dict(k=2, order='runs', run_mib=4), {}),
    'k2_runs16':     (dict(k=2, order='runs', run_mib=16), {}),
    'k2_runs64':     (dict(k=2, order='runs', run_mib=64), {}),
    'k2_reverse':    (dict(k=2, order='reverse'), {}),     # contiguous but descending
    # same order (sequential), but all readers finish together every 8 MiB (in-flight drops to 0)
    'k2_chunk8':     (dict(k=2, chunk_mib=8), {}),
    'k2_chunk8_p200': (dict(k=2, chunk_mib=8, pause_us=200), {}),
    'k2_oddlayers':  (dict(k=2, layer_step=2), {}),        # address jump every layer
    # app side: the same stream, probe reads issued 2 or 4 at a time, or larger
    'k2_seq_b2':     (dict(k=2), dict(batch=2)),
    'k2_seq_b4':     (dict(k=2), dict(batch=4)),
    'k2_seq_16k':    (dict(k=2), dict(size_kib=16)),
    'k2_seq_buf':    (dict(k=2), dict(buffered=1)),        # page-cache path instead of O_DIRECT
    # ---- cause2: what exactly is the rule?
    # commands in flight or bytes in flight: same ascending order, other piece sizes / reader counts
    'k2_p512':       (dict(k=2, piece_kib=512), {}),
    'k4_p512':       (dict(k=4, piece_kib=512), {}),       # 2 MiB in flight like k2 x 1 MiB, but 4 commands
    'k8_p256':       (dict(k=8, piece_kib=256), {}),
    'k2_p2048':      (dict(k=2, piece_kib=2048), {}),
    'k2_p4096':      (dict(k=2, piece_kib=4096), {}),
    # host queue (MCQ maps CPUs to hardware queues) or device: pin the two stream threads and the probe thread
    'k2_cpu22_p4':   (dict(k=2, cpus='2,2'), dict(cpu=4)),
    'k2_cpu23_p4':   (dict(k=2, cpus='2,3'), dict(cpu=4)),
    'k2_cpu23_p2':   (dict(k=2, cpus='2,3'), dict(cpu=2)),
    'k2_cpu22_p2':   (dict(k=2, cpus='2,2'), dict(cpu=2)),
    # one sequential stream with 2 commands in flight, or 2 sequential commands of any kind
    'k2_split':      (dict(k=2, split=1), {}),             # each thread reads its own half of the layer in ascending order
    'k1_k1_2files':  ([dict(k=1), dict(k=1, file=SECOND_STREAM_FILE, span_mib=117, layers=7)], {}),
    # what releases a stuck read: a second 4 KiB read is issued this long after every probe read
    'k2_comp500':    (dict(k=2), dict(companion_us=500, dump=1)),
    'k2_comp2000':   (dict(k=2), dict(companion_us=2000, dump=1)),
    'k2_comp5000':   (dict(k=2), dict(companion_us=5000, dump=1)),
    # where the probe reads: inside the file the stream is reading, or ascending 4 KiB positions
    'k2_samefile':   (dict(k=2), dict(file='@stream')),
    'k2_probe_seq':  (dict(k=2), dict(seq=1)),
}
# ---- cause3: where is the edge of the size rule (commands in flight x bytes in flight)? name = k<readers>_p<piece KiB>
CAUSE3_GRID = [(2, 256), (4, 256), (5, 256), (6, 256), (4, 128), (8, 128), (3, 512), (5, 512), (6, 512), (3, 640), (3, 704), (4, 640), (2, 768), (2, 1536)]
for _k, _p in CAUSE3_GRID:
    CONDITIONS.setdefault(f'k{_k}_p{_p}', (dict(k=_k, piece_kib=_p), {}))
CAUSE3 = ['k2_seq', 'k3_seq'] + [f'k{k}_p{p}' for k, p in CAUSE3_GRID]
CAUSE2 = ['nostream', 'k2_seq', 'k2_shuffle', 'k2_p512', 'k4_p512', 'k8_p256', 'k2_p2048', 'k2_p4096', 'k2_cpu22_p4', 'k2_cpu23_p4', 'k2_cpu23_p2',
          'k2_cpu22_p2', 'k2_split', 'k1_k1_2files', 'k2_comp500', 'k2_comp2000', 'k2_comp5000', 'k2_samefile', 'k2_probe_seq']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--serial', default=CONFIG['serial'])
    ap.add_argument('--stream_file', default=SEQ['stream_file'])
    ap.add_argument('--probe_file', default=SEQ['probe_file'])
    ap.add_argument('--only', nargs='+', choices=list(CONDITIONS))
    ap.add_argument('--group', choices=['cause2', 'cause3'], help='cause2 = release trigger, CPU pinning, one stream or two, probe position; cause3 = edge of the in-flight size window')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--warm_s', type=float, default=5, help='stream runs this long before the probe starts')
    ap.add_argument('--probe_s', type=int, default=15)
    ap.add_argument('--gap_us', type=int, default=2000, help='pause between probe reads')
    ap.add_argument('--rest_s', type=float, default=15, help='idle time between conditions')
    ap.add_argument('--skin_max', type=float, default=36.0, help='wait until SKIN is at or below this before a condition')
    ap.add_argument('--trace', action='store_true', help='kernel trace during the probe (first --trace_reps repetitions)')
    ap.add_argument('--trace_reps', type=int, default=1)
    ap.add_argument('--seed', type=int, default=20261116)
    ap.add_argument('--stream_extra', default='', help='extra ufsk2 stream options, e.g. "--span_mib 117 --layers 32" for a plain file')
    ap.add_argument('--adb', default='adb', help='adb command (testing)')
    ap.add_argument('--dry', action='store_true')
    a = ap.parse_args()

    names = a.only or (CAUSE2 if a.group == 'cause2' else CAUSE3 if a.group == 'cause3' else list(CONDITIONS))
    adb = a.adb.split() + ['-s', a.serial]

    def sh(cmd, check=True, timeout=120):
        if a.dry:
            print('ADB>', cmd); return ''
        r = subprocess.run(adb + ['shell', cmd], capture_output=True, text=True, timeout=timeout)
        if check and r.returncode:
            raise RuntimeError(f'adb shell failed ({r.returncode}): {cmd}\n{r.stdout}\n{r.stderr}')
        return r.stdout

    def skin():
        if a.dry: return 0.0
        raw = sh('dumpsys thermalservice')
        cur = raw.split('Current temperatures from HAL')[-1].split('Current cooling')[0]
        v = re.findall(r'mValue=([0-9.]+)[^\n}]*mName=SKIN(?:[,}])', cur, re.I)
        return max(map(float, v)) if v else float('nan')

    def options(d):
        return ' '.join(f'--{k} {v}' for k, v in d.items() if k != 'file')

    binary = HERE / 'build/ufsk2'
    if not binary.exists() or binary.stat().st_mtime < (REPO/'tools/ufsk2.cpp').stat().st_mtime:
        binary.parent.mkdir(exist_ok=True)
        subprocess.run([str(ndk_tool('clang++')), '--target=aarch64-linux-android30', '-O2', '-std=c++17', '-Wall', '-Wextra',
                        '-static-libstdc++', str(REPO/'tools/ufsk2.cpp'), '-o', str(binary)], check=True)
    a.out.mkdir(parents=True, exist_ok=a.dry)

    # ---- preflight: never run next to the LLM APK or a harness campaign
    if not a.dry:
        if subprocess.run(adb + ['get-state'], capture_output=True, text=True).stdout.strip() != 'device':
            sys.exit('phone not connected')
        if sh(f'pidof {LLM_PACKAGE}', check=False).strip():
            sys.exit('LLM APK is running; stop it first')
        if sh('ls -d '+CONFIG['cola_dir']+'/campaign.lock 2>/dev/null', check=False).strip():
            sys.exit('a harness campaign lock exists on the phone')
        if sh('pidof ufsk2', check=False).strip():
            sys.exit('ufsk2 already running on the phone')
        for f in (a.stream_file, a.probe_file):
            if not sh(f'ls -l {f}', check=False).strip():
                sys.exit('missing on phone: ' + f)
        sh('mkdir -p '+CONFIG['remote'])
        subprocess.run(adb + ['push', str(binary), REMOTE_BIN], check=True, capture_output=True)
        sh(f'chmod 755 {REMOTE_BIN}')
    else:
        print('ADB> push', binary, REMOTE_BIN)
    stay = sh('settings get global stay_on_while_plugged_in', check=False).strip() or '0'
    sh('settings put global stay_on_while_plugged_in 3', check=False)
    sh('input keyevent KEYCODE_WAKEUP', check=False)
    meta = dict(args={k: str(v) for k, v in vars(a).items()}, conditions={n: CONDITIONS[n] for n in names},
                device=sh('getprop ro.product.model', check=False).strip(), started=time.strftime('%Y-%m-%d %H:%M:%S'),
                files={f: sh(f'ls -l {f}', check=False).strip() for f in (a.stream_file, a.probe_file)})
    if not a.dry:
        (a.out / 'plan.json').write_text(json.dumps(meta, indent=1))
        for src in (Path(__file__), REPO / 'tools/ufsk2.cpp'):
            (a.out / src.name).write_bytes(src.read_bytes())

    rows = []
    rng = random.Random(a.seed)
    try:
        for rep in range(1, a.reps + 1):
            order = names[:]
            rng.shuffle(order)
            if rep == 1 and 'k2_seq' in order:      # the positive control goes first once
                order.remove('k2_seq'); order.insert(0, 'k2_seq')
            for idx, name in enumerate(order):
                s_opt, p_opt = CONDITIONS[name]
                folder = a.out / f'r{rep}_{idx:02d}_{name}'
                if not a.dry: folder.mkdir()
                sh('input keyevent KEYCODE_WAKEUP', check=False)
                deadline = time.monotonic() + 600
                temp = skin()
                while not a.dry and temp > a.skin_max and time.monotonic() < deadline:
                    print(f'  cooling: SKIN {temp:.1f} > {a.skin_max}', flush=True); time.sleep(20); temp = skin()
                print(f'[r{rep} {idx + 1}/{len(order)}] {name}  SKIN {temp:.1f}', flush=True)
                row = dict(rep=rep, index=idx, name=name, skin_before_C=temp)

                streams = []          # (process, log file handle, log path, prefix for the summary columns)
                s_list = [] if s_opt is None else s_opt if isinstance(s_opt, list) else [s_opt]
                trace_on = a.trace and rep <= a.trace_reps
                total_s = int(a.warm_s + a.probe_s + (6 if trace_on else 3))
                for si, one in enumerate(s_list):
                    cmd = (f"{REMOTE_BIN} stream --file {one.get('file', a.stream_file)} --seconds {total_s} --seed {rep * 100 + idx} {options(one)} "
                           + ('' if 'file' in one else a.stream_extra))
                    if a.dry: print('ADB> (background)', cmd)
                    else:
                        path = folder / ('stream.txt' if si == 0 else f'stream{si + 1}.txt')
                        log = path.open('w')
                        streams.append((subprocess.Popen(adb + ['shell', cmd], stdout=log, stderr=subprocess.STDOUT), log, path, 'stream_' if si == 0 else f'stream{si + 1}_'))
                if streams:
                    t0 = time.monotonic()
                    while not all('STREAM_READY' in s[2].read_text(errors='replace') for s in streams):
                        if any(s[0].poll() is not None for s in streams) or time.monotonic() - t0 > 30:
                            raise RuntimeError('stream did not start: ' + ' | '.join(s[2].read_text(errors='replace') for s in streams))
                        time.sleep(0.2)
                    time.sleep(a.warm_s)
                if trace_on:
                    cfg = (HERE / 'kernel_probe_focused.pbtxt').read_text().replace('duration_ms: 4000', f'duration_ms: {(a.probe_s + 2) * 1000}')
                    if a.dry: print('ADB> perfetto', (a.probe_s + 2), 's')
                    else:
                        (folder / 'actual_kernel.pbtxt').write_text(cfg)
                        subprocess.run(adb + ['push', str(folder / 'actual_kernel.pbtxt'), '/data/misc/perfetto-configs/seqtest.pbtxt'], check=True, capture_output=True)
                        sh('perfetto --background --txt -c /data/misc/perfetto-configs/seqtest.pbtxt -o /data/misc/perfetto-traces/seqtest.pftrace')
                        time.sleep(1)
                p_all = dict(size_kib=4, batch=1, gap_us=a.gap_us); p_all.update(p_opt)
                probe_file = a.stream_file if p_all.get('file') == '@stream' else p_all.get('file', a.probe_file)
                cmd = f'{REMOTE_BIN} probe --file {probe_file} --seconds {a.probe_s} --seed {rep * 100 + idx} {options(p_all)}'
                out = sh(cmd, check=False, timeout=a.probe_s + 60)
                if not a.dry:
                    (folder / 'probe.txt').write_text(out)
                    m = re.search(r'PROBE_SUMMARY (.*)', out)
                    if not m: raise RuntimeError('probe failed: ' + out[-2000:])
                    row.update({k: float(v) for k, v in (kv.split('=') for kv in m.group(1).split())})
                for proc, log, path, prefix in streams:
                    proc.wait(timeout=total_s + 30); log.close()
                    text = path.read_text(errors='replace')
                    m = re.search(r'STREAM_SUMMARY (.*)', text)
                    if not m: raise RuntimeError('stream failed: ' + text[-2000:])
                    row.update({prefix + k: float(v) for k, v in (kv.split('=') for kv in m.group(1).split())})
                    pins = re.findall(r'PIN \S+ cpu=\d+ rc=(-?\d+)', text)
                    if any(x != '0' for x in pins): row['pin_failed'] = 1
                if trace_on and not a.dry:
                    time.sleep(3)
                    subprocess.run(adb + ['pull', '/data/misc/perfetto-traces/seqtest.pftrace', str(folder / 'kernel.pftrace')], check=True, capture_output=True)
                row['skin_after_C'] = skin()
                if not a.dry:
                    rows.append(row)
                    (folder / 'row.json').write_text(json.dumps(row, indent=1))
                    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('rep', 'index', 'name'), k))
                    with (a.out / 'summary.csv').open('w', newline='') as f:
                        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
                    print(f"    probe reads={row['reads']:.0f} median={row['median_ms']:.2f} p99={row['p99_ms']:.2f} max={row['max_ms']:.1f} ms  >5ms={row['gt5ms']:.0f} >20ms={row['gt20ms']:.0f}"
                          + (f"   stream {row['stream_GBs']:.2f} GB/s, pread median {row['stream_pread_ms_median']:.2f} ms" if s_opt is not None else '')
                          + (f"   primary >5ms={row['primary_gt5ms']:.0f}/{row['primary_reads']:.0f}" if 'companion_us' in p_opt else ''), flush=True)
                    if rep == 1 and name == 'k2_seq' and row['gt5ms'] == 0:
                        print('    !! k2_seq shows no read over 5 ms: the synthetic pair does not reproduce the stall (yet).', flush=True)
                time.sleep(0 if a.dry else a.rest_s)
    finally:
        sh('pkill ufsk2', check=False)
        sh(f'settings put global stay_on_while_plugged_in {stay}', check=False)

    if rows:
        print('\ncondition         reps  reads  >5ms(per rep)        >5ms %   p99 ms (median)  max ms   stream GB/s')
        for name in names:
            g = [r for r in rows if r['name'] == name]
            if not g: continue
            print(f"{name:16s} {len(g):4d} {statistics.mean(r['reads'] for r in g):7.0f}  {'/'.join(str(int(r['gt5ms'])) for r in g):20s}"
                  f" {100 * sum(r['gt5ms'] for r in g) / sum(r['reads'] for r in g):6.2f}   {statistics.median(r['p99_ms'] for r in g):8.2f}"
                  f"        {max(r['max_ms'] for r in g):6.1f}   {statistics.mean(r.get('stream_GBs', 0) for r in g):6.2f}")
        print('\nsaved:', a.out)


if __name__ == '__main__':
    main()
