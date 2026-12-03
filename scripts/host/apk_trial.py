"""One reboot-cold trial with the LLM running inside the app (foreground service, background state checked):
load and prefill, cool, open the decode gate, measure the app operation, stop."""
import csv
import datetime
import json
import re
import shlex
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

from env import HERE, PACKAGE
import run_apps as r
from protocol import read, save, audit

APPS=['message_launch','message_open','gallery','whisper','stk_start','stk_track']
COMP=PACKAGE+'/.LlmActivity'
BACKGROUND_GATE_VERSION=2


def appsh(p,*args,**kw): return p.sh('run-as',PACKAGE,*args,**kw)


def cpu_snapshot(p,pid):
    """Two boundary snapshots only; not the native per-second thread audit."""
    return appsh(p,'sh','-c',f'''for t in /proc/{pid}/task/*; do
echo THREAD ${{t##*/}}
cat "$t/comm" "$t/schedstat" "$t/io" 2>/dev/null
grep Cpus_allowed_list "$t/status"
grep 'effective uclamp.max' "$t/sched"
done''')
def applog(p): return appsh(p,'cat','files/run.log')
def rounds(log): return [tuple(map(int,m)) for m in re.findall(r'RND wall_ms=(\d+) rounds=(\d+) tok=(\d+)',log)]


def procstate(p,pid,all_threads=False):
    paths=f'/proc/{pid}/task/*' if all_threads else f'/proc/{pid}/task/{pid}'
    code=f'''for t in {paths}; do
echo "THREAD ${{t##*/}}"
cat "$t/cgroup"
grep 'Cpus_allowed_list' "$t/status"
grep 'effective uclamp.max' "$t/sched"
done
printf 'OOM_SCORE_ADJ '
cat /proc/{pid}/oom_score_adj'''
    raw=appsh(p,'sh','-c',code)
    adj=re.search(r'^OOM_SCORE_ADJ\s+(-?\d+)\s*$',raw,re.M)
    if adj is None: raise RuntimeError('Cannot read LLM oom_score_adj')
    groups=Counter(re.findall(r'\d+:blkio:(\S+)',raw))
    return dict(blkio=dict(groups),cpu_sets=dict(Counter(re.findall(r'Cpus_allowed_list:\s*(\S+)',raw))),
                uclamp_max=dict(Counter(re.findall(r'effective uclamp.max\s*:\s*(\S+)',raw))),
                oom_score_adj=int(adj[1]),raw=raw)


def islow(s): return bool(s['blkio']) and set(s['blkio'])=={'/low'}


def background_policy_ready(state):
    return islow(state) and state.get('oom_score_adj')==200


def parse_foreground_service(raw,pid):
    starts=list(re.finditer(r'^[ \t]*\* ServiceRecord\{',raw,re.M))
    records=[]
    for index,start in enumerate(starts):
        block=raw[start.start():starts[index+1].start() if index+1<len(starts) else len(raw)]
        header=block.splitlines()[0]
        if not re.search(re.escape(PACKAGE)+r'/(?:\.LlmService|'+re.escape(PACKAGE)+r'\.LlmService)\b',header):
            continue
        app=re.search(r'\bapp=ProcessRecord\{[^}\n]*\s(\d+):'+re.escape(PACKAGE)+r'/',block)
        records.append(dict(pid=int(app[1]) if app else None,
                            is_foreground=bool(re.search(r'\bisForeground=true\b',block))))
    return dict(verified=any(s['pid']==int(pid) and s['is_foreground'] for s in records),
                service_records=records,raw=raw)


def foreground_service(p,pid):
    return parse_foreground_service(p.sh('dumpsys','activity','services',PACKAGE),pid)


def wait_background_ready(p,cfg,out,pid,phase):
    deadline=time.monotonic()+cfg.get('background_ready_timeout_s',90)
    last={};service={}
    while time.monotonic()<deadline:
        if p.sh('pidof',PACKAGE,check=False).strip()!=str(pid):
            raise RuntimeError('LLM process changed while waiting for background FGS')
        last=procstate(p,pid,True)
        service=foreground_service(p,pid) if background_policy_ready(last) else {}
        with (out/'background_gate_history.jsonl').open('a',encoding='utf-8') as history:
            history.write(json.dumps(dict(phase=phase,stamp=p.stamp(cfg),state=last,
                                          foreground_service=service),ensure_ascii=False)+'\n')
        if background_policy_ready(last) and service.get('verified'):
            return dict(phase=phase,stamp=p.stamp(cfg),state=last,foreground_service=service)
        r.status(out,'waiting_background_fgs',phase=phase,oom_score_adj=last.get('oom_score_adj'),
                 blkio=last.get('blkio'),foreground_service_verified=service.get('verified',False))
        time.sleep(2)
    raise TimeoutError('Background gate failed: require FGS in same PID, oom_score_adj=200 and all threads /low; '
                       +str(dict(phase=phase,oom_score_adj=last.get('oom_score_adj'),
                                 blkio=last.get('blkio'),fgs=service.get('verified'))))


def background_sample_audit(samples,begin,end):
    measured=[s for s in samples if begin<=s['mono_us']<=end]
    stamps=sorted(s['mono_us'] for s in measured)
    coverage=(bool(stamps) and stamps[0]<=begin+2500000 and stamps[-1]>=end-2500000
              and all(b-a<=3000000 for a,b in zip(stamps,stamps[1:])))
    return dict(samples=len(measured),covers_window=coverage,
                all_groups_low=bool(measured) and all(islow(s['state']) for s in measured),
                all_adj_200=bool(measured) and all(s['state'].get('oom_score_adj')==200 for s in measured),
                observed_adj=sorted({s['state']['oom_score_adj'] for s in measured if 'oom_score_adj' in s['state']}))


class Monitor:
    def __init__(self,p,cfg,pid):
        self.p,self.cfg,self.pid=p,cfg,pid
        self.stop=threading.Event(); self.rows=[]; self.errors=[]
        self.thread=threading.Thread(target=self.run,daemon=True)
    def run(self):
        while not self.stop.is_set():
            try:
                stamp=self.p.stamp(self.cfg); skin=r.temperatures(self.p)
                paths=['/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq',
                       '/sys/devices/system/cpu/cpufreq/policy6/scaling_max_freq',
                       '/sys/class/kgsl/kgsl-3d0/max_gpuclk','/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq']
                # Current clock visibility changes across S25 boots. Missing it must
                # not discard the readable GPU cap, Skin temperature or CPU policy.
                command='cat '+' '.join(paths[:3])+'; cat '+paths[3]+' 2>/dev/null || echo unavailable'
                fields=self.p.script(command).split()
                if len(fields)!=4: raise RuntimeError('Incomplete mandatory thermal/cap sample')
                vals=list(map(int,fields[:3]))+[int(fields[3]) if fields[3].isdigit() else None]
                state=procstate(self.p,self.pid) if self.pid is not None else None
                self.rows.append(dict(mono_us=stamp[0],wall_ms=stamp[1],skin_C=skin,
                    cpu0_max_kHz=vals[0],cpu6_max_kHz=vals[1],gpu_max_Hz=vals[2],gpu_cur_Hz=vals[3],state=state))
            except Exception as e: self.errors.append(str(e))
            self.stop.wait(1)
    def finish(self): self.stop.set(); self.thread.join(timeout=30)


def cool_screen_off(p,cfg,out):
    if cfg.get('skip_temperature_gate'):
        skin=r.temperatures(p)
        r.status(out,'temperature_recorded_without_gate',skin_C=skin)
        return skin
    deadline=time.monotonic()+cfg['cool_timeout_s']
    p.sh('input','keyevent','KEYCODE_SLEEP')
    try:
        while time.monotonic()<deadline:
            skin=r.temperatures(p)
            r.status(out,'cooling_apk_screen_off',skin_C=skin,gate_C=cfg['skin_gate_C'])
            if skin<=cfg['skin_gate_C']: return skin
            time.sleep(10)
        raise TimeoutError('Screen-off cooling timeout')
    finally:
        p.sh('input','keyevent','KEYCODE_WAKEUP'); p.sh('wm','dismiss-keyguard'); time.sleep(1)


def summary(out,results):
    save(out/'results.json',results)
    keys=['app','valid','latency_ms','metric','llm_round_ms','llm_read_GBs','skin_before_decode_C','target_kind','error']
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore'); w.writeheader(); w.writerows(results)


def drain_stream_timeline(p,cfg,out,through_us):
    """After measurement, let the 4000-entry native buffer flush past its end.

    APK harness_main returns without process exit, so atexit is not a reliable
    flush. This changes only cleanup time; the recorded measurement window is
    already closed and every following condition gets a fresh reboot.
    """
    started=time.monotonic()
    deadline=started+cfg.get('timeline_drain_timeout_s',30)
    last=None
    while time.monotonic()<deadline:
        raw=appsh(p,'cat','files/timeline.csv',check=False)
        ends=[int(x[3]) for x in csv.reader(raw.splitlines())
              if len(x)>=4 and x[0]=='wread' and x[3].isdigit()]
        last=max(ends) if ends else None
        if last is not None and last>=through_us:
            return dict(complete=True,through_us=through_us,last_wread_end_us=last,
                        elapsed_s=time.monotonic()-started)
        r.status(out,'draining_stream_timeline',through_us=through_us,last_wread_end_us=last)
        time.sleep(1)
    return dict(complete=False,through_us=through_us,last_wread_end_us=last,
                elapsed_s=time.monotonic()-started)


def trial(p,cfg,out,app):
    session=out/app; session.mkdir(); local=session/'trial_1'; local.mkdir()
    # App/block names repeat across campaigns; each actual attempt needs a
    # globally fresh device directory, including its screenrecord .done marker.
    remote=r.trial_remote(cfg,app)
    row=dict(app=app,cond='apk_background_low',model='4b',repeat=1,cache_mode='reboot-cold',valid=False,
             background_gate_version=BACKGROUND_GATE_VERSION,
             target_kind='shell_normal' if app=='whisper' else 'foreground_android_app',
             note='APK plus foreground service, low blkio plus CPU restrictions; not an isolated ioprio ablation.',
             cooling=('No initial temperature gate; record actual skin temperature' if cfg.get('skip_temperature_gate') else
                      f"screen off, then wake and verify <={cfg['decode_start_max_C']}C; app visible during decode/measurement"),
             remote_run_directory=remote)
    mon=None; started=False
    try:
        row['boot_id']=r.reboot(p,cfg,out); r.ensure_idle(p,cfg)
        p.sh('mkdir','-p',remote)
        with r.screen_awake(p):
            p.sh('am','force-stop',PACKAGE)
            appsh(p,'rm','-f','files/stop','files/go','files/pause','files/run.log','files/timeline.csv')
            appsh(p,'touch','files/fgs')
            r.status(out,'loading_apk',app=app)
            p.sh('am','start','-W','-n',COMP); started=True
            deadline=time.monotonic()+cfg['prefill_timeout_s']
            while time.monotonic()<deadline:
                log=applog(p)
                if 'PREFILL_DONE' in log: break
                if not p.sh('pidof',PACKAGE,check=False).strip(): raise RuntimeError('APK exited during prefill')
                time.sleep(2)
            else: raise TimeoutError('APK prefill timeout')
            pid=p.sh('pidof',PACKAGE).strip()
            if not pid.isdigit(): raise RuntimeError('Ambiguous APK PID')
            p.sh('input','keyevent','KEYCODE_HOME')
            row['background_before_prepare']=wait_background_ready(p,cfg,out,pid,'before_app_preparation')
            r.prepare_app(p,cfg,app,local)
            row['skin_before_decode_C']=cool_screen_off(p,cfg,out)
            if not cfg.get('skip_temperature_gate') and r.temperatures(p)>cfg['decode_start_max_C']:
                raise RuntimeError(f"Skin exceeds {cfg['decode_start_max_C']} C after wake")
            row['background_before_decode']=wait_background_ready(p,cfg,out,pid,'before_decode')
            row['llm_state_before']=row['background_before_decode']['state']
            mon=Monitor(p,cfg,pid); mon.thread.start()
            if cfg.get('cpu_boundary_snapshots'):row['cpu_before']=cpu_snapshot(p,pid)
            row['decode_start']=p.stamp(cfg)
            appsh(p,'touch','files/go'); time.sleep(cfg['settle_s'])
            before=rounds(applog(p))
            if not before: raise RuntimeError('No LLM decode progress')
            row['background_before_measurement']=wait_background_ready(p,cfg,out,pid,'before_app_measurement')
            r.status(out,'measuring_apk_background_low',app=app,last_round=before[-1][1])
            row.update(r.measure_app(p,cfg,app,local,remote))
            row['decode_end']=p.stamp(cfg)
            if cfg.get('cpu_boundary_snapshots'):row['cpu_after']=cpu_snapshot(p,pid)
            after=rounds(applog(p)); row['llm_round_before']=before[-1]; row['llm_round_after']=after[-1]
            row['llm_state_after']=procstate(p,pid,True)
            row['foreground_service_after']=foreground_service(p,pid)
            row['llm_frozen_after']=p.sh('cmd','activity','isfrozen',pid)
            if 'package' in cfg['apps'][app]:
                target=p.sh('pidof',cfg['apps'][app]['package'],check=False).strip()
                row['target_cgroup_after']=p.cat('/proc/'+target+'/cgroup') if target.isdigit() else 'not running'
            row['valid']=(background_policy_ready(row['llm_state_after'])
                          and row['foreground_service_after']['verified'] and row['llm_frozen_after']=='false')
            if not row['valid']: row['error']='LLM background FGS/adj=200/low/frozen end-state check failed'
    except Exception as e:
        row['error']=str(e)
        r.status(out,'trial_error',app=app,error=str(e))
    finally:
        if mon:
            mon.finish(); save(session/'monitor.json',dict(samples=mon.rows,errors=mon.errors))
            if 'decode_end' in row:
                row['thermal']=audit(mon.rows,row['decode_start'][0],row['decode_end'][0],cfg['gpu_nominal_Hz'])
                state_audit=background_sample_audit(mon.rows,row['decode_start'][0],row['decode_end'][0])
                row['background_sample_audit']=state_audit
                row['all_sampled_llm_groups_low']=state_audit['all_groups_low']
                row['all_sampled_llm_adj_200']=state_audit['all_adj_200']
                row['valid']=(row['valid'] and row['thermal']['valid'] and state_audit['all_groups_low']
                              and state_audit['all_adj_200'] and state_audit['covers_window'])
                if not (state_audit['all_groups_low'] and state_audit['all_adj_200'] and state_audit['covers_window']):
                    row.setdefault('error','Background adj=200/low sampling or coverage failed')
        if started:
            try:
                if cfg.get('drain_stream_timeline') and 'decode_end' in row:
                    row['timeline_drain']=drain_stream_timeline(p,cfg,out,row['decode_end'][0])
                appsh(p,'touch','files/stop','files/go'); appsh(p,'rm','-f','files/pause')
                deadline=time.monotonic()+30
                while time.monotonic()<deadline:
                    text=applog(p)
                    if 'MEASURE_DECODE_END' in text: break
                    time.sleep(1)
                row['worker_clean_exit']='MEASURE_DECODE_END' in text and 'STOPPED' in text
                (session/'llm.log').write_text(text,encoding='utf-8')
                raw=p.adb('exec-out','run-as '+PACKAGE+' cat files/timeline.csv',binary=True,check=False)
                if raw.returncode==0: (session/'timeline.csv').write_bytes(raw.stdout)
                p.adb('pull',remote+'/.',session,check=False)
                row['valid']=row['valid'] and row['worker_clean_exit']
            except Exception as e:
                row['cleanup_error']=str(e); row['valid']=False
            finally: p.sh('am','force-stop',PACKAGE,check=False)
        if 'decode_end' in row:
            r.metrics(session,row)
            timeline=session/'timeline.csv'
            if timeline.exists():
                with timeline.open() as f:
                    ends=[int(x[3]) for x in csv.reader(f) if len(x)>=4 and x[0]=='wread' and x[3].isdigit()]
                row['timeline_covers_measurement']=bool(ends) and max(ends)>=row['decode_end'][0]
                if not row['timeline_covers_measurement']:
                    row['llm_read_GBs']=None; row['bandwidth_note']='Timeline ends before measured app completes; do not interpret missing tail as zero reads.'
        save(local/'result.json',row)
    return row
