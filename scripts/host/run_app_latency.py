"""App latency on the Galaxy S25 with the LLM decoding in the background (LLM inside tools/llmapp).

  python run_app_latency.py prepare --out <short path> [--apps ...] [--models 4b 8b] [--modes ...] [--reps N]
  python run_app_latency.py run     --out <same path> --stage check|track|pilot|final
  python run_app_latency.py report  --out <same path>

prepare touches nothing on the phone: it writes the plan and the app configuration of every read method.
Stages:
  check   the cells selected at prepare time (--apps / --models / --modes / --reps); default = every app, both models,
          every read method, once
  track   SuperTuxKart track load, both models, six read methods, once
  pilot   every other app, both models, six read methods, once
  final   every app, both models, six read methods, three repetitions with different method orders (needs track and
          pilot to have passed with the same code)
Every cell reboots the phone (no root: this is how the page cache is emptied), waits, cools with the screen off to the
skin gate, and measures one app operation. A cell with a GPU clock cap is kept and flagged, not repeated.
Create <out>/STOP_AFTER_CURRENT to stop after the running cell.
"""
import argparse
import copy
import csv
import ctypes
import datetime
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import re

import suite_common as old
import apk_engine as engine
import apk_assets as assets_tool
import bandwidth_windows
from env import HERE, PACKAGE, config, digest
from protocol import read, save

r=engine.r
APPS=['stk_track','stk_start','message_launch','message_open','gallery','whisper','genshin']
MODELS=['4b','8b']
ORDERS=[['none','res','full','idle','seq1','ours'],
        ['ours','seq1','idle','full','res','none'],
        ['idle','seq1','ours','none','res','full']]
SOURCES=[Path(__file__),HERE/'env.py',HERE/'config.json',HERE/'llm_setup.json',HERE/'apk_engine.py',HERE/'apk_trial.py',HERE/'apk_assets.py',
         HERE/'ioprio_check.py',HERE/'suite_common.py',HERE/'bandwidth_windows.py',HERE/'observe_thermal.py',HERE/'report_app_latency.py',
         HERE/'run_apps.py',HERE/'visuals.py',HERE/'protocol.py']


def source_hashes():
    return {p.name:digest(p) for p in SOURCES}


def configuration():
    return config()


def jobs(stage,select=None):
    if stage=='check':
        s=select or {}
        apps=s.get('apps') or APPS;models=s.get('models') or MODELS;modes=s.get('modes') or ORDERS[0]
        return [dict(repetition=k+1,model=m,app=a,mode=c) for k in range(s.get('reps') or 1)
                for a in APPS if a in apps for m in MODELS if m in models for c in ORDERS[k%3] if c in modes]
    selected=['stk_track'] if stage=='track' else [a for a in APPS if a!='stk_track'] if stage=='pilot' else APPS
    return [dict(repetition=k+1,model=m,app=a,mode=c)
            for k in range(3 if stage=='final' else 1) for a in selected for m in MODELS for c in ORDERS[k]]


def prepare(out,select=None):
    old.validate_output_path(out/'final/r3')
    out.mkdir(parents=True,exist_ok=False)
    cfg=configuration()
    refs={a['reference']:digest(HERE/a['reference']) for a in cfg['apps'].values() if a.get('reference')}
    calibration=cfg['apps']['stk_track']['scene_model'];refs[calibration]=digest(HERE/calibration)
    for m in MODELS:
        for mode in ORDERS[0][1:]:
            path=out/'configs'/m/f'{mode}.txt';path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(engine.configuration(mode,m,thread_audit=False),encoding='utf-8',newline='\n')
    value=dict(version=1,created=datetime.datetime.now().astimezone().isoformat(),config=cfg,
        controller_sha256=source_hashes(),references=refs,ours=engine.OURS,package=PACKAGE,
        stage_jobs=dict({s:jobs(s) for s in ['track','pilot','final']},check=jobs('check',select)),
        native_thread_audit=False,priority_verification='one-time native IOPRIO_CONFIG, no per-reader-class claim',
        history_reuse=False,repeat_policy='Fresh reboot for every cell; final 3 rounds have different mode orders; pilots never counted toward final',
        cap_policy='Complete and retain capped trials with explicit flags; cap alone does not fail protocol validation',
        stages='check (selected cells) | track (12) -> pilot (72) -> final (252 fresh observations)',
        recording_policy='Wait for recorder readiness, 2 s pre-roll; phone-clock-relative SIGINT after 15 s track / 16 s start. Verify native video coverage with small transport/frame tolerance.')
    save(out/'plan.json',value)
    snap=out/'controller_sources';snap.mkdir()
    for p in SOURCES:(snap/p.name).write_bytes(p.read_bytes())
    save(out/'status.json',dict(stage='prepared',phone_touched=False))
    print(json.dumps(dict(out=str(out),phone_touched=False,stage_cells={s:len(v) for s,v in value['stage_jobs'].items()})))


def check_plan(out):
    value=read(out/'plan.json')
    if value['controller_sha256']!=source_hashes():
        raise RuntimeError('Controller changed after preparation; prepare a fresh output directory')
    if any(digest(HERE/p)!=h for p,h in value['references'].items()):
        raise RuntimeError('Reference/calibration changed after preparation')
    for m in MODELS:
        for mode in ORDERS[0][1:]:
            expected=engine.configuration(mode,m,False)
            if (out/'configs'/m/f'{mode}.txt').read_text(encoding='utf-8')!=expected:
                raise RuntimeError('Prepared APK configuration changed')
    return value


def gates(out,stage,value):
    required=['track','pilot'] if stage=='final' else []
    for name in required:
        path=out/name/'validation.json'
        if not path.exists():raise RuntimeError('Run and validate '+name+' before '+stage)
        v=read(path)
        if not v.get('passed') or v.get('controller_sha256')!=value['controller_sha256']:
            raise RuntimeError(name+' validation failed or belongs to different code; final run is blocked')


def status(root,stage,**kw):
    r.status(root,stage,**kw)


def observer(root):
    log=(root/'gpu_thermal_observer_stdout.log').open('wb')
    proc=subprocess.Popen([sys.executable,'-u','-X','utf8',str(HERE/'observe_thermal.py'),str(root)],stdout=log,stderr=subprocess.STDOUT)
    return proc,log


def stop_observer(proc,log):
    try:proc.wait(timeout=4)
    except subprocess.TimeoutExpired:proc.terminate();proc.wait(timeout=10)
    log.close()


def validate_rows(rows,expected):
    keys=[(x['repetition'],x['model'],x['app'],x['mode']) for x in rows]
    return len(rows)==expected and len(set(keys))==expected and all(x.get('protocol_valid_except_gpu') for x in rows)


def capture(root,rows,row,session,cfg,rep):
    if row['app']=='stk_track':
        # track load: bandwidth over tap -> first race frame, rounds over decode start -> first race frame
        try:old.track_window_metrics(root,row,session);old.track_load_caps(root,row)
        except Exception as error:
            row['valid']=False;row['metric_window_error']=str(error);row.setdefault('error',str(error))
    if row['mode']!='none' and (session/'llm.log').exists():
        native=(session/'llm.log').read_text(encoding='utf-8',errors='replace')
        row['reader_banner']=sorted(set(re.findall(r'capped in-flight reader: (\d+) threads x (\d+) MB',native)))
        row['order_banner']=sorted(set(re.findall(r'piece order: (\w+)',native)))
    supplemental=old.observer_audit(root,row)
    caps=sorted(set(row.get('thermal',{}).get('gpu_max_Hz',[]))|set(supplemental['caps']))
    capped=bool(caps) and min(caps)<cfg['gpu_nominal_Hz']
    state=row['mode']=='none' or (row.get('all_sampled_llm_adj_200') and row.get('all_sampled_llm_groups_low')
        and row.get('background_sample_audit',{}).get('covers_window')
        and row.get('foreground_service_after',{}).get('verified') and row.get('worker_clean_exit')
        and row.get('ioprio',{}).get('worker_setting_verified'))
    row.update(repetition=rep,thread_audit=False,supplemental_thermal=supplemental,
        gpu_cap_observed=capped,gpu_cap_drop_percent=100*(1-min(caps)/cfg['gpu_nominal_Hz']) if caps else None,
        gpu_peak_C=supplemental.get('gpu_peak_C'),skin_peak_C=supplemental.get('skin_peak_C'),
        captured=old.all_metrics(row),source_kind='new_APK',source_root=str(session),
        raw_session=str(session.resolve()),measurement_repeats=1)
    if row['captured']:
        try:row['bandwidth_windows']=bandwidth_windows.analyze(session,row)
        except Exception as error:row.setdefault('error','Bandwidth analysis: '+str(error))
    row['protocol_valid_except_gpu']=bool(row['captured'] and state and supplemental['coverage'] and not row.get('error'))
    row['strict_valid']=row['protocol_valid_except_gpu'] and not capped
    row['valid']=row['strict_valid']
    if row['mode']!='none':
        row['cpu_policy_observed']=dict(before=row.get('llm_state_before'),after=row.get('llm_state_after'))
    rows.append(copy.deepcopy(row));save(root/'results.json',rows)
    # Preserve all attempts independently; never turn a failed row into a valid one.
    save(session/'reviewed_result.json',row)


def run_apps(out,stage,value,keep_going=False):
    root=out/stage
    if root.exists():raise RuntimeError(str(root)+' already exists: a stage runs once per --out, also after a failed cell. '
                                        'Prepare a fresh output directory (new --out) and run the stage there')
    root.mkdir(exist_ok=False)
    cfg=copy.deepcopy(value['config']);p=r.Phone(cfg['serial'])
    r.ensure_idle(p,cfg)
    r.refuse_if_busy(p,cfg,PACKAGE)
    todo=value['stage_jobs'][stage];models=[m for m in MODELS if any(x['model']==m for x in todo)]
    # Verify/copy model assets before trials; every trial subsequently reboots.
    assets=assets_tool.ensure(p,cfg,models,root/'assets')
    for model in models:
        check=r.inspect(p,cfg,model,list(dict.fromkeys(x['app'] for x in todo if x['model']==model)))
        save(root/f'preflight-{model}.json',check)
        if not check['ready']:raise RuntimeError(r.why_not_ready(check))
    r.deploy(p,cfg)
    # Set/check AI zero before the reboot-cold trials, and again before every track tap.
    if any(job['app']=='stk_track' for job in value['stage_jobs'][stage]):
        prep=root/'stk_setup';prep.mkdir()
        with r.screen_awake(p):r.prepare_app(p,cfg,'stk_track',prep)
        p.sh('am','force-stop',cfg['apps']['stk_track']['package'])
    wifi=p.sh('settings','get','global','wifi_on').strip()
    rows=[];original_status=r.status;proc=None;log=None;current={}
    status(root,'preparing',model=models[0],app=None,mode=None,total=len(value['stage_jobs'][stage]),completed=0)
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    def relay(folder,status_stage,**kw):
        original_status(folder,status_stage,**kw)
        if Path(folder)!=root:
            # The nested runner emits mode only at the beginning of each
            # attempt. Keep it on the parent status for continuous telemetry.
            if kw.get('mode') is not None:current['mode']=kw['mode']
            details=dict(current);details.update({k:v for k,v in kw.items() if k in ['app','mode','skin_C','gate_C']})
            if details.get('mode') is None:details['mode']=current.get('mode')
            original_status(root,'running',**details,child_stage=status_stage,completed=len(rows),total=len(value['stage_jobs'][stage]))
    try:
        proc,log=observer(root);r.status=relay
        for rep in sorted({job['repetition'] for job in value['stage_jobs'][stage]}):
            for app in dict.fromkeys(x['app'] for x in value['stage_jobs'][stage]):
                for model in models:
                    modes=[c for c in ORDERS[(rep-1)%3] if any((x['repetition'],x['app'],x['model'],x['mode'])==(rep,app,model,c) for x in todo)]
                    if not modes:continue
                    if (out/'STOP_AFTER_CURRENT').exists():raise InterruptedError('STOP_AFTER_CURRENT')
                    if proc.poll() is not None:raise RuntimeError('Temperature observer stopped')
                    current.update(repetition=rep,model=model,app=app,mode=None)
                    original_status(root,'running',**current,completed=len(rows))
                    p.sh('svc','wifi','enable' if app=='genshin' else 'disable')
                    block=root/f'r{rep}'/f'{model}_{app}'
                    def on_row(row,session,settings):
                        capture(root,rows,row,session,settings,rep)
                        old.refresh_reports(root/f'r{rep}',[],[x for x in rows if x['repetition']==rep])
                        if not row['protocol_valid_except_gpu'] and not keep_going:
                            raise RuntimeError('Invalid trial saved; fix before proceeding: '+str(row.get('error',row.get('classification'))))
                        if (out/'STOP_AFTER_CURRENT').exists():raise InterruptedError('STOP_AFTER_CURRENT')
                    engine.run(block,[app],modes,[cfg.get('trial_skin_gate_C',29.0)],model=model,config_overrides=cfg,
                        verified_assets=[x for x in assets if x['model']==model],external_observer=True,
                        row_callback=on_row,thread_audit=False)
        passed=validate_rows(rows,len(value['stage_jobs'][stage]))
        save(root/'validation.json',dict(passed=passed,controller_sha256=value['controller_sha256'],
            expected=len(value['stage_jobs'][stage]),captured=len(rows),capped=sum(x['gpu_cap_observed'] for x in rows),
            cap_policy='GPU caps retained; never asserted thermal-cause-free',
            cpu_attribution='No causal CPU claim from these APK trials alone'))
        original_status(root,'finished',completed=len(rows),passed=passed)
    except BaseException as error:
        save(root/'validation.json',dict(passed=False,controller_sha256=value['controller_sha256'],error=str(error),captured=len(rows)))
        original_status(root,'interrupted' if isinstance(error,(KeyboardInterrupt,InterruptedError)) else 'failed',error=str(error),completed=len(rows))
        raise
    finally:
        r.status=original_status
        p.sh('svc','wifi','enable' if wifi=='1' else 'disable',check=False)
        if proc is not None:stop_observer(proc,log)
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    report(out)


def report(out):
    summary=[]
    for stage in ['check','track','pilot','final']:
        path=out/stage/'results.json'
        if not path.exists():continue
        rows=read(path)
        for model in MODELS:
            for app in APPS:
                for mode in ORDERS[0]:
                    group=[x for x in rows if (x['model'],x['app'],x['mode'])==(model,app,mode)]
                    if not group:continue
                    entry=dict(stage=stage,model=model,app=app,mode=mode,n=len(group),
                               protocol_valid_n=sum(bool(x.get('protocol_valid_except_gpu')) for x in group),
                               gpu_capped_n=sum(bool(x.get('gpu_cap_observed')) for x in group),
                               raw_sessions=[x.get('raw_session') for x in group])
                    for key in ['latency_ms','llm_round_ms','llm_read_GBs']:
                        vals=[x[key] for x in group if x.get('protocol_valid_except_gpu') and x.get(key) is not None]
                        entry[key]=dict(mean=statistics.mean(vals),median=statistics.median(vals),
                            min=min(vals),max=max(vals),n=len(vals)) if vals else None
                    entry['app_window_read_GBs']=[x.get('bandwidth_windows',{}).get('app_GBs') for x in group]
                    summary.append(entry)
    save(out/'summary.json',summary)
    # Means are descriptive: preserve all raw points and show run-to-run ranges.
    final=[x for x in summary if x['stage']=='final']
    if final:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        labels=['No flash','Default','Priority','Sequential','Ours']
        for model in MODELS:
            fig,axes=plt.subplots(3,1,figsize=(13,10),constrained_layout=True)
            for ax,key,title in zip(axes,['latency_ms','llm_round_ms','llm_read_GBs'],
                                   ['App latency (ms)','LLM round latency (ms)','LLM logical read rate (GB/s)']):
                for i,mode in enumerate(['res','full','idle','seq1','ours']):
                    for j,app in enumerate(APPS):
                        entry=next((x for x in final if (x['model'],x['app'],x['mode'])==(model,app,mode)),None)
                        if not entry or not entry[key]:continue
                        stats=entry[key];mean=stats['mean']
                        ax.bar(j+(i-2)*.15,mean,.14,color=f'C{i}',label=labels[i] if j==0 else None,
                               hatch='///' if entry['gpu_capped_n'] else None,
                               yerr=[[mean-stats['min']],[stats['max']-mean]],capsize=2)
                ax.set_xticks(np.arange(len(APPS)),APPS);ax.set_ylabel(title);ax.grid(axis='y',alpha=.2)
            axes[0].legend(ncol=5)
            fig.suptitle(model+' APK: mean of protocol-valid final runs; whiskers=min/max; hatch=any GPU cap\n'
                         'GPU cap timing includes the full decode window. See summary.json for n and raw paths.')
            fig.savefig(out/'final'/f'{model}_mean_three_metrics.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command',choices=['prepare','run','report'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=['check','track','pilot','final'])
    parser.add_argument('--apps',nargs='+',choices=APPS,help='prepare: apps of the check stage')
    parser.add_argument('--models',nargs='+',choices=MODELS,help='prepare: models of the check stage')
    parser.add_argument('--modes',nargs='+',choices=ORDERS[0],help='prepare: read methods of the check stage')
    parser.add_argument('--reps',type=int,choices=[1,2,3],help='prepare: repetitions of the check stage')
    parser.add_argument('--keep-going',action='store_true',help='run: record a cell that fails a check and go on to the next cell')
    args=parser.parse_args();out=args.out.resolve()
    if args.command=='prepare':prepare(out,dict(apps=args.apps,models=args.models,modes=args.modes,reps=args.reps))
    elif args.command=='report':report(out)
    else:
        if not args.stage:parser.error('run requires --stage')
        value=check_plan(out);gates(out,args.stage,value)
        run_apps(out,args.stage,value,args.keep_going)
