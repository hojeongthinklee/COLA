"""Runs one block of app-latency trials (one app, one model, a list of read methods) with the LLM app.

Every trial gets a fresh reboot. The read method is written to the app's config.txt before the trial:
  none  no LLM            res   all layers resident        full  Default: one pread per layer
  idle  Priority: Default + IDLE I/O class                 seq1  Sequential: pieces one at a time
  ours  COLA window: `ours` in config.json (in-flight pieces x piece size, piece order)
"""
import argparse
import csv
import datetime
import copy
import json
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

import ioprio_check
import apk_trial as latency
from env import APK, CONFIG, HERE, PACKAGE, config, digest
from protocol import audit, read, save, trial_remote

r = latency.r
OURS = CONFIG['ours']
APPS = ['message_launch', 'message_open']
MODES = ['none', 'res', 'full', 'seq1', 'ours']
EXTRA_MODES = ['idle']
GATES = [CONFIG['trial_skin_gate_C']]     # one decode gate: a cell with a clock cap is kept and flagged, not measured again


def configuration(mode, model='4b', thread_audit=True, window_k=None):
    """Text of the app's config.txt for one read method. '@name' is a path inside the app's files directory."""
    window_k = OURS['inflight'] if window_k is None else window_k
    if mode not in MODES+EXTRA_MODES or mode == 'none':
        raise ValueError('No LLM configuration for '+mode)
    setup = read(HERE/'llm_setup.json')
    env = dict(setup['env'])
    m = CONFIG['models'][model]
    env['GGML_OPENCL_STREAM_CACHE_DIR'] = '@'+CONFIG['app_cache_dir'][model]
    env['GGML_OPENCL_STREAM_LAYERS'] = ','.join(str((2*i+1)*m['total_layers']//(2*m['streamed'])) for i in range(m['streamed']))
    env['GGML_OPENCL_STREAM_SLOTS'] = str(m['slots'])
    arguments = ['@'+Path(m['target']).name, '@'+Path(m['draft']).name, '99', '4000', str(m['budget']), '0', '0',
                 '@'+Path(CONFIG['prompt']).name, '1', '1', '1', '1']
    # The native code tests getenv presence: even '=0' ENABLES the audit.
    if thread_audit:
        env['LLAMA_IOPRIO_AUDIT'] = '1'
    if mode == 'idle':
        env['LLAMA_IOPRIO_IDLE'] = '1'
    if mode == 'res':
        env = {k: v for k, v in env.items() if not k.startswith('GGML_OPENCL_STREAM_')}
    if mode == 'seq1':
        env['GGML_OPENCL_STREAM_PIECE'] = '1'
    if mode == 'ours':
        if OURS.get('order'):
            env['GGML_OPENCL_STREAM_ORDER'] = OURS['order']
        env['GGML_OPENCL_STREAM_PIECE'] = str(OURS['piece_MiB'])
        env['GGML_OPENCL_STREAM_INFLIGHT'] = str(window_k)
    return '\n'.join([*(k+'='+v for k, v in env.items()),
                      *('arg '+v for v in arguments), 'iters 1'])+'\n'


def prepare(out, apps=APPS, modes=MODES, gates=GATES, model='4b', thread_audit=True, window_k=None, boot_settle_s=120):
    out.mkdir(parents=True, exist_ok=False)
    window_k = OURS['inflight'] if window_k is None else window_k
    if not APK.exists():
        raise RuntimeError('LLM app not built: '+str(APK)+' (tools/build_apks.sh)')
    build = dict(apk=str(APK), apk_sha256=digest(APK), package=PACKAGE)
    configs = {}
    for mode in MODES[1:]+[m for m in modes if m in EXTRA_MODES]:
        path = out/('config-'+mode+'.txt')
        path.write_text(configuration(mode,model,thread_audit,window_k), encoding='utf-8', newline='\n')
        configs[mode] = digest(path)
    manifest = dict(created=datetime.datetime.now().astimezone().isoformat(),
        apps=apps, modes=modes, model=model, repeats=1, temperature_gate_ladder_C=gates,
        thread_audit=thread_audit, window_k=window_k, piece_MiB=OURS['piece_MiB'], piece_order=OURS.get('order') or 'ascending',
        ioprio_verification='sampled readers' if thread_audit else 'worker setting only; per-reader audit disabled',
        cache_mode='reboot-cold', boot_settle_s=boot_settle_s, config_sha256=configs,
        apk_sha256=build['apk_sha256'], native_build=build,
        background_gate_version=latency.BACKGROUND_GATE_VERSION,
        llm_policy='Same APK, actual same-PID FGS, adj=200 and all threads blkio /low before preparation, decode and measured app action; sampled adj and low through measurement.',
        none_policy='No LLM process. Same reboot, preparation, cooling, 5 s settle and app action.',
        conditions=dict(res='Whole model resident, all STREAM options absent',
            full='18 odd layers streamed, S=3, whole-layer reader',
            seq1='Same 18 layers and S=3, 1 MiB sequential pieces',
            ours=f"Same 18 layers and S=3, {window_k} in-flight readers, {OURS['piece_MiB']} MiB pieces, order {OURS.get('order') or 'ascending'}",
            idle='Same reader as Default; LLAMA_IOPRIO_IDLE=1 on native worker before reader creation; require active reader class 3'),
        priority=('Explicit new native-IDLE remeasurement; same APK and Default whole-layer reader, only LLAMA_IOPRIO_IDLE=1 differs.' if 'idle' in modes else
                  'Unchanged historical reference only; historical gate <=27.5 C, adj=200 not recorded then. New 29 C measurements are not a matched thermal ablation.'),
        retry='GPU cap or Skin over gate after wake only; reboot for each attempt; no causal attribution from GPU cap alone.',
        timeline_cleanup='After closing the measured window, continue decoding up to 30 s until persisted wread timestamps cover the whole window, then stop. No native APK change.',
        controller_sha256={p.name: digest(p) for p in [Path(__file__), HERE/'apk_trial.py',
            HERE/'observe_thermal.py', HERE/'run_apps.py', HERE/'protocol.py']})
    manifest['model_configuration']=CONFIG['models'][model]
    if not thread_audit:
        manifest['conditions']['idle']='Default reader with native worker IDLE class 3 verified once; periodic reader audit disabled'
    if model=='8b':
        manifest['conditions']={k:v.replace('18 odd layers','32 layers').replace('18 layers','32 layers') for k,v in manifest['conditions'].items()}
    save(out/'manifest.json', manifest)
    sources=out/'controller_sources'
    sources.mkdir()
    for name in manifest['controller_sha256']:
        source=HERE/name
        (sources/name).write_bytes(source.read_bytes())
    return manifest


def no_llm_trial(p, cfg, child, app):
    session = child/app
    local = session/'trial_1'
    local.mkdir(parents=True)
    remote = trial_remote(cfg,app)
    row = dict(app=app, cond='apk_none', model='4b', repeat=1, valid=False,
               cache_mode='reboot-cold', llm_state='absent', llm_read_GBs=0,remote_run_directory=remote)
    mon = None
    try:
        row['boot_id'] = r.reboot(p, cfg, child)
        r.ensure_idle(p, cfg)
        if p.sh('pidof', PACKAGE, check=False).strip():
            raise RuntimeError('Unexpected LLM APK in no-LLM condition')
        p.sh('mkdir', '-p', remote)
        with r.screen_awake(p):
            r.prepare_app(p, cfg, app, local)
            row['skin_before_decode_C'] = latency.cool_screen_off(p, cfg, child)
            if not cfg.get('skip_temperature_gate') and r.temperatures(p) > cfg['decode_start_max_C']:
                raise RuntimeError(f"Skin exceeds {cfg['decode_start_max_C']} C after wake")
            mon = latency.Monitor(p, cfg, None)
            mon.thread.start()
            row['decode_start'] = p.stamp(cfg)
            time.sleep(cfg['settle_s'])
            r.status(child, 'measuring_no_llm', app=app)
            row.update(r.measure_app(p, cfg, app, local, remote))
            row['decode_end'] = p.stamp(cfg)
            row['valid'] = not p.sh('pidof', PACKAGE, check=False).strip()
    except Exception as e:
        row['error'] = str(e)
        r.status(child, 'trial_error', app=app, error=str(e))
    finally:
        if mon:
            mon.finish()
            save(session/'monitor.json', dict(samples=mon.rows, errors=mon.errors))
            if 'decode_end' in row:
                row['thermal'] = audit(mon.rows, row['decode_start'][0], row['decode_end'][0], cfg['gpu_nominal_Hz'])
                row['valid'] = row['valid'] and row['thermal']['valid']
        p.adb('pull', remote+'/.', session, check=False)
        if 'decode_end' in row:
            r.metrics(session, row)
            row['llm_read_GBs'] = 0.0
        save(local/'result.json', row)
    return row


def retry_thermal(row):
    caps = row.get('thermal', {}).get('gpu_max_Hz', [])
    return (any(cap < CONFIG['gpu_nominal_Hz'] for cap in caps)
            or ('Skin exceeds' in row.get('error', '') and 'after wake' in row['error']))


def metrics_complete(row):
    mode=row.get('mode')
    return (bool(row.get('valid')) and row.get('latency_ms') is not None
            and (mode=='none' or row.get('llm_round_ms') is not None)
            and row.get('llm_read_GBs') is not None
            and (mode in ('none','res') or row.get('timeline_covers_measurement') is True))


def write_summary(out, rows):
    save(out/'results.json', rows)
    keys = ['app', 'mode', 'attempt', 'skin_gate_C', 'valid', 'latency_ms',
            'llm_round_ms', 'llm_read_GBs', 'skin_before_decode_C', 'session_directory', 'error']
    with (out/'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def run(out, apps=APPS, modes=MODES, gates=GATES, resume=False, model='4b',
        config_overrides=None, verified_assets=None, external_observer=False, row_callback=None,
        thread_audit=True, window_k=None):
    window_k = OURS['inflight'] if window_k is None else window_k
    revision=out/('resume_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')) if resume else out
    manifest = prepare(revision, apps, modes, gates, model, thread_audit, window_k,
                       boot_settle_s=(config_overrides or {}).get('boot_settle_s',120))
    rows=read(out/'results.json') if resume else []
    if resume:
        original=read(out/'manifest.json')
        if original['apk_sha256']!=manifest['apk_sha256'] or original['config_sha256']!=manifest['config_sha256']:
            raise RuntimeError('Resume must preserve APK and condition configurations')
        save(revision/'results_before_resume.json', rows)
    cfg = config()
    cfg.update(boot_settle_s=120, background_ready_timeout_s=90)
    if config_overrides:cfg.update(copy.deepcopy(config_overrides))
    phone = r.Phone(cfg['serial'])
    r.ensure_idle(phone, cfg)
    lock = cfg['cola_dir']+'/campaign.lock'
    r.refuse_if_busy(phone, cfg, PACKAGE)
    r.status(out, 'preparing', apps=apps, modes=modes)
    save(revision/'device_conditions.json', dict(config=cfg,
        wifi_setting=phone.sh('settings', 'get', 'global', 'wifi_on'),
        default_sms=phone.sh('cmd', 'role', 'get-role-holders', 'android.app.role.SMS')))
    preflight = r.inspect(phone, cfg, model, apps)
    save(revision/'app_preflight.json', preflight)
    if not preflight['ready']:
        raise RuntimeError(r.why_not_ready(preflight))
    paths = phone.sh('pm', 'path', PACKAGE).splitlines()
    if len(paths) != 1 or not paths[0].startswith('package:'):
        raise RuntimeError('Missing expected APK')
    if phone.sh('sha256sum', paths[0][8:]).split()[0] != manifest['apk_sha256']:
        raise RuntimeError('Installed APK hash differs from pinned APK')
    if verified_assets is None:
        raise RuntimeError('Pass the app files verified by apk_assets.ensure')
    save(revision/'assets.json', verified_assets)
    # A freshly installed app has no config.txt yet; then there is nothing to put back at the end.
    had_config = latency.appsh(phone, 'test', '-f', 'files/config.txt', check=False, binary=True).returncode == 0
    # Byte for byte (exec-out): `adb shell` turns every \n into \r\n on a Windows host, and each save and restore would
    # add one more \r to every line of the app's configuration.
    saved_config = phone.adb('exec-out', 'run-as '+PACKAGE+' cat files/config.txt', binary=True).stdout if had_config else b''
    (revision/'original-config.txt').write_bytes(saved_config)
    owner = uuid.uuid4().hex
    phone.sh('mkdir', lock)
    phone.script('printf %s '+shlex.quote(owner)+' > '+shlex.quote(lock+'/owner'))
    original_reboot = r.reboot
    live = [None, None]
    thermal = None
    thermal_output = None

    def stop_capture():
        if live[0] is not None:
            live[0].terminate()
            try:
                live[0].wait(timeout=8)
            except subprocess.TimeoutExpired:
                live[0].kill()
                live[0].wait(timeout=8)
            live[1].close()
            live[:] = [None, None]

    def reboot_with_capture(p, settings, child):
        stop_capture()
        boot = original_reboot(p, settings, child)
        f = (child/'logcat.txt').open('wb')
        live[:] = [subprocess.Popen(['adb', '-s', cfg['serial'], 'logcat', '-T', '1',
            '-v', 'threadtime', 'LLMAPP:I', 'LLMAPP_FGS:I', 'AndroidRuntime:E', 'DEBUG:F', '*:S'],
            stdout=f, stderr=subprocess.STDOUT), f]
        return boot

    def upload(path):
        staged = cfg['remote']+'/llm_config.txt'
        phone.adb('push', path, staged)
        phone.script('cat '+shlex.quote(staged)+' | '+shlex.join(
            ['run-as', PACKAGE, 'tee', 'files/config.txt'])+' >/dev/null')
        if phone.sh('run-as', PACKAGE, 'sha256sum', 'files/config.txt').split()[0] != digest(path):
            raise RuntimeError('Uploaded APK configuration hash mismatch')

    try:
        r.reboot = reboot_with_capture
        if not external_observer:
            thermal_output = (out/'gpu_thermal_observer_stdout.txt').open('wb')
            thermal = subprocess.Popen([sys.executable, '-u', '-X', 'utf8',
                str(HERE/'observe_thermal.py'), str(out)], stdout=thermal_output, stderr=subprocess.STDOUT)
        for app in apps:
            for mode in modes:
                existing=[x for x in rows if x['app']==app and x['mode']==mode]
                if any(metrics_complete(x) for x in existing):
                    r.status(out,'retaining_completed_condition',app=app,mode=mode)
                    continue
                previous_attempt=max((x['attempt'] for x in existing), default=0)
                folders=list(out.glob(app+'_'+mode+'_attempt*'))
                previous_attempt=max([previous_attempt]+[int(x.name.rsplit('attempt',1)[1]) for x in folders])
                for retry, gate in enumerate(gates, 1):
                    attempt=previous_attempt+retry
                    if thermal is not None and thermal.poll() is not None:
                        raise RuntimeError('GPU sensor observer exited unexpectedly')
                    child = out/f'{app}_{mode}_attempt{attempt}'
                    child.mkdir()
                    settings = dict(cfg, skin_gate_C=gate-cfg.get('wake_margin_C',0), decode_start_max_C=gate,
                                    drain_stream_timeline=mode in ('full', 'seq1', 'ours', 'idle'),
                                    timeline_drain_timeout_s=cfg.get('timeline_drain_timeout_s',30),
                                    skip_temperature_gate=bool(cfg.get('skip_initial_temperature_gate')) and retry==1)
                    save(child/'config.json', settings)
                    if mode != 'none':
                        upload(out/f'config-{mode}.txt')
                    r.status(out, 'running', app=app, mode=mode, attempt=attempt,
                             skin_gate_C=gate, child_status=str(child/'status.json'), completed=len(rows))
                    row = no_llm_trial(phone, settings, child, app) if mode == 'none' else latency.trial(phone, settings, child, app)
                    stop_capture()
                    row.update(mode=mode, cond='apk_'+mode, attempt=attempt, skin_gate_C=gate,
                               model=model,
                               session_directory=str((child/app).relative_to(out)),
                               boot_settle_s=cfg['boot_settle_s'], priority_changed=mode=='idle',
                               controller_manifest=str((revision/'manifest.json').relative_to(out)))
                    if mode == 'res':
                        row['llm_read_GBs'] = 0.0
                        row['bandwidth_note'] = 'Resident weights: no streaming reads by design, not an observed UFS throughput.'
                    if mode != 'none':
                        if mode=='idle':
                            row['note']='Same background FGS/adj=200/low APK and full-layer reader as new Default; native worker IDLE flag enabled.'
                        native = (child/app/'llm.log').read_text(encoding='utf-8', errors='replace') if (child/app/'llm.log').exists() else ''
                        logs = (child/'logcat.txt').read_text(encoding='utf-8', errors='replace')
                        verification = ioprio_check.inspect_ioprio(native+'\n'+logs, 'idle' if mode=='idle' else 'default',
                            row.get('decode_start', [None])[0], row.get('decode_end', [None])[0])
                        row['ioprio'] = verification
                        if not verification['worker_setting_verified']:
                            row['valid'] = False
                            row.setdefault('error', 'Native ioprio setting was not verified')
                        verification['thread_audit_enabled']=thread_audit
                        if not thread_audit and ('IOPRIO_THREAD ' in logs or 'IOPRIO_THREAD ' in native):
                            row['valid']=False
                            row.setdefault('error','Thread audit unexpectedly enabled')
                        if mode=='idle' and thread_audit and not verification['verified']:
                            row['valid']=False
                            row.setdefault('error','IDLE active-reader class or sampled coverage was not verified')
                        row['runtime_policy'] = dict(configuration_sha256=manifest['config_sha256'][mode],
                            whole_resident=mode == 'res', window_k=window_k,
                            inflight_banner=f"capped in-flight reader: {window_k} threads x {OURS['piece_MiB']} MB pieces" in native,
                            order_banner=sorted(set(re.findall(r'piece order: (\w+)', native))))
                        if mode == 'ours' and not row['runtime_policy']['inflight_banner']:
                            row['valid'] = False
                            row.setdefault('error', f"Expected {window_k}-reader {OURS['piece_MiB']} MiB runtime banner missing")
                        wanted = [OURS['order']] if mode == 'ours' and OURS.get('order') else []
                        if row['runtime_policy']['order_banner'] != wanted:
                            row['valid'] = False
                            row.setdefault('error', 'Piece order not as configured: '+str(row['runtime_policy']['order_banner']))
                    if row_callback:row_callback(row,child/app,settings)
                    save(child/app/'trial_1/result.json', row)
                    rows.append(row)
                    write_summary(out, rows)
                    r.status(out, 'trial_finished', app=app, mode=mode, attempt=attempt,
                             valid=row['valid'], latency_ms=row.get('latency_ms'), completed=len(rows))
                    if row['valid'] or not retry_thermal(row):
                        break
        r.status(out, 'finished', attempts=len(rows), successful=sum(bool(x['valid']) for x in rows))
    except BaseException as e:
        r.status(out, 'interrupted' if isinstance(e, KeyboardInterrupt) else 'failed', error=str(e), completed=len(rows))
        raise
    finally:
        r.reboot = original_reboot
        stop_capture()
        try:
            phone.sh('am', 'force-stop', PACKAGE, check=False)
            if had_config: upload(revision/'original-config.txt')
            else: latency.appsh(phone, 'rm', '-f', 'files/config.txt', check=False)
        finally:
            if phone.cat(lock+'/owner') == owner:
                phone.sh('rm', lock+'/owner')
                phone.sh('rmdir', lock)
            if thermal is not None and thermal.poll() is None:
                try:
                    thermal.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    thermal.terminate()
                    thermal.wait(timeout=8)
            if thermal_output is not None:
                thermal_output.close()
