"""Phone control for the S25 app-latency runs: adb, reboot, screen, app preparation, the measured app operations and
their metrics. Commands: inspect (what is missing on the phone), build / deploy (the clock helper), calibrate (take a
reference screenshot), watch (follow a run's status.json). The runs themselves are started by run_app_latency.py.

The PC stays connected over USB. No command installs apps, sends messages or changes old results.
"""
import argparse
import contextlib
import datetime
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

import visuals
from protocol import APPS, CONDITIONS, HERE, am_latency, audit, read, save, sha, telemetry, trial_remote
from env import REPO, config, ndk_tool


class Phone:
    def __init__(self, serial): self.serial=serial

    def adb(self, *args, timeout=60, check=True, binary=False):
        result=subprocess.run(['adb','-s',self.serial,*map(str,args)],capture_output=True,timeout=timeout)
        if check and result.returncode:
            raise RuntimeError(result.stderr.decode(errors='replace') or result.stdout.decode(errors='replace'))
        return result if binary else result.stdout.decode('utf-8',errors='replace').strip()

    def sh(self, *args, **kwargs):
        return self.adb('shell',shlex.join(list(map(str,args))),**kwargs)

    def script(self, code, **kwargs): return self.sh('sh','-c',code,**kwargs)
    def exists(self, path): return self.sh('test','-e',path,check=False,binary=True).returncode==0
    def cat(self, path): return self.sh('cat',path,check=False)
    def stamp(self, cfg): return tuple(map(int,self.sh(cfg['remote']+'/clock').split()))

    def screenshot(self, cfg):
        clock=shlex.quote(cfg['remote']+'/clock')
        # adb exec-out takes a command string; shell's extra sh -c quoting is
        # interpreted differently on Windows and can turn the code into a path.
        raw=self.adb('exec-out',f"{clock}; screencap; printf '\\nS25_END '; {clock}",binary=True).stdout
        first, _, tail=raw.partition(b'\n')
        pixels, marker, last=tail.rpartition(b'\nS25_END ')
        if not marker: raise ValueError('Incomplete timestamped screenshot')
        start=tuple(map(int,first.split())); end=tuple(map(int,last.split()))
        frame=visuals.decode_raw(pixels)
        encoded=io.BytesIO(); frame.save(encoded,format='PNG')
        return dict(frame=frame,png=encoded.getvalue(),start=start,end=end)


def status(out, stage, **fields):
    value=dict(at=datetime.datetime.now().astimezone().isoformat(),stage=stage,**fields)
    save(out/'status.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True)


def build():
    directory=HERE/'build'; directory.mkdir(exist_ok=True)
    source=REPO/'tools/clock.c'
    command=[str(ndk_tool('clang')),'--target=aarch64-linux-android31','-O2',str(source),'-o',str(directory/'clock')]
    subprocess.run(command,check=True)
    save(directory/'manifest.json',dict(source_sha256=sha(source),binary_sha256=sha(directory/'clock'),command=command))


def cache_file(cfg, model):
    return cfg['cache'][model]+'/'+cfg['cache_file']


def assets_ready(phone, cfg, model):
    m=cfg['models'][model]
    return ['missing '+p for p in [m['target'],m['draft'],cfg['prompt'],cache_file(cfg,model)] if not phone.exists(p)]


def inspect(phone, cfg, model, apps):
    packages={s.removeprefix('package:') for s in phone.sh('pm','list','packages').splitlines()}
    errors=assets_ready(phone,cfg,model)
    # The phone lies in landscape for SuperTuxKart and Genshin Impact, which rotate themselves. With auto-rotate on the
    # home screen and the other apps turn to landscape too, and their references and launch times no longer apply.
    if phone.sh('settings','get','system','accelerometer_rotation',check=False).strip()=='1':
        errors.append('auto-rotate is on; turn it off (Quick settings, or: adb shell settings put system accelerometer_rotation 0)')
    report=dict(serial=phone.serial,model=model,uid=phone.sh('id'),resolution=phone.sh('wm','size'),
                drop_caches_writable=phone.sh('test','-w','/proc/sys/vm/drop_caches',binary=True,check=False).returncode==0,
                runtime_errors=errors,apps={})
    for app in apps:
        a=cfg['apps'][app]; missing=[]
        if 'package' in a and a['package'] not in packages: missing.append('app not installed')
        if app=='message_open' and not a['thread_uri']: missing.append('configure a prepared test thread_uri; no SMS is sent by this runner')
        if app=='gallery' and not a['album_uri']: missing.append('configure/test the 100-photo album_uri')
        if app=='whisper':
            for field in ('binary','model'):
                if not phone.exists(a[field]): missing.append('missing '+a[field])
        if 'reference' in a and not (HERE/a['reference']).is_file(): missing.append('capture S25 reference '+a['reference'])
        if app=='stk_track':
            if not cfg['apps']['stk_track']['route_calibrated']: missing.append('validate S25 Black Forest time-trial menu route')
            if not (HERE/cfg['apps']['stk_start']['reference']).exists(): missing.append('STK main-menu reference missing')
            if not a.get('scene_model') or not (HERE/a['scene_model']).is_file():missing.append('STK race-scene calibration missing')
            required=a.get('record_pre_s',0)+a.get('record_post_s',30)
            if a.get('record_seconds',0)<required:missing.append('STK track recording is shorter than the configured event window')
        if app in ('stk_start','message_open','stk_track') and not shutil.which('ffmpeg'): missing.append('FFmpeg required for video timing')
        report['apps'][app]=dict(ready=not missing,missing=missing)
    report['ready']=not errors and all(v['ready'] for v in report['apps'].values())
    return report


def why_not_ready(report):
    """The reasons of a failed inspect(), for the error message (the same list is in the saved preflight JSON)."""
    reasons=list(report['runtime_errors'])+[app+': '+item for app,v in report['apps'].items() for item in v['missing']]
    return 'Preflight failed: '+'; '.join(reasons)


def deploy(phone, cfg):
    if not (HERE/'build/clock').exists(): build()
    manifest=read(HERE/'build/manifest.json')
    if manifest['source_sha256']!=sha(REPO/'tools/clock.c') or manifest['binary_sha256']!=sha(HERE/'build/clock'):
        raise ValueError('Clock source/build changed; run build again')
    if phone.exists(cfg['cola_dir']+'/campaign.lock'):
        raise RuntimeError('The phone has '+cfg['cola_dir']+'/campaign.lock: a run is using the phone, or an interrupted run left it there '
                           '(then remove it: adb shell rm -r '+cfg['cola_dir']+'/campaign.lock)')
    remote=cfg['remote']; phone.sh('mkdir','-p',remote+'/runs')
    files={'clock':HERE/'build/clock'}
    for name,path in files.items(): phone.adb('push',path,remote+'/'+name)
    phone.sh('chmod','755',remote+'/clock')
    expected={remote+'/'+n:sha(p) for n,p in files.items()}
    actual={p:h for h,p in (line.split(None,1) for line in phone.sh('sha256sum',*expected).splitlines())}
    if actual!=expected: raise RuntimeError('App controller deployment hash mismatch')
    return dict(assets=actual,phone_clock=phone.stamp(cfg))


def refuse_if_busy(phone, cfg, package):
    """Stop before touching the phone when the LLM app is running or a run's lock is there. An interrupted run (cable
    pulled, adb lost after a reboot) cannot remove its own lock, so say how to remove it."""
    if phone.sh('pidof', package, check=False).strip():
        raise RuntimeError('The LLM app is running on the phone. Stop it first: adb shell am force-stop '+package)
    lock=cfg['cola_dir']+'/campaign.lock'
    if phone.exists(lock):
        raise RuntimeError('The phone has '+lock+': another run is using the phone, or an interrupted run left it there. '
                           'If no other run is active, remove it: adb shell rm -r '+lock)


def ensure_idle(phone, cfg):
    running=phone.sh('ps','-A')
    if re.search(r'\b(tree_spec\S*|llama-cli|llama-server)\b',running):
        raise RuntimeError('Inference already running; will not interrupt it')
    for marker in (cfg['remote']+'/STOP', cfg['cola_dir']+'/STOP'):
        if phone.exists(marker):
            raise RuntimeError('The phone has '+marker+': an interrupted run asked the device scripts to stop. '
                               'If nothing is running any more, remove it: adb shell rm '+marker)


@contextlib.contextmanager
def screen_awake(phone):
    previous=phone.sh('settings','get','global','stay_on_while_plugged_in')
    try:
        phone.sh('svc','power','stayon','usb')
        phone.sh('input','keyevent','KEYCODE_WAKEUP')
        phone.sh('wm','dismiss-keyguard',check=False)
        # Dismissal is asynchronous on One UI, especially just after reboot.
        for attempt in range(20):
            locked=bool(re.search(r'^\s+showing=true\s*$',phone.sh('dumpsys','window','policy'),re.M))
            if not locked: break
            time.sleep(.25)
        if locked:
            raise RuntimeError('Phone keyguard still locked; unlock the phone before app measurements')
        yield
    finally:
        if previous=='null': phone.sh('settings','delete','global','stay_on_while_plugged_in',check=False)
        else: phone.sh('settings','put','global','stay_on_while_plugged_in',previous,check=False)


def reboot(phone, cfg, out):
    status(out,'rebooting',note='one fresh model load for this trial')
    old=phone.cat('/proc/sys/kernel/random/boot_id')
    phone.adb('reboot')
    deadline=time.monotonic()+300; last=''
    while time.monotonic()<deadline:
        try:
            new=phone.cat('/proc/sys/kernel/random/boot_id')
            if new and new!=old and phone.sh('getprop','sys.boot_completed')=='1': break
        except (RuntimeError,subprocess.TimeoutExpired) as error: last=' '.join(str(error).split())
        time.sleep(3)
    else:
        # What adb sees now: the lines of `adb devices` (device / offline / unauthorized), or nothing.
        try: seen='; '.join(' '.join(x.split()) for x in subprocess.run(['adb','devices'],capture_output=True,text=True,timeout=20).stdout.splitlines()[1:] if x.strip())
        except (OSError,subprocess.TimeoutExpired) as error: seen='adb devices failed: '+' '.join(str(error).split())
        hint=(' The phone no longer trusts this computer: accept the USB debugging dialog on the phone with '
              '"Always allow from this computer", then start the run again.') if 'unauthorized' in last+seen else (
              ' If the phone itself has booted, reconnect the USB cable, remove '+cfg['cola_dir']+'/campaign.lock '
              '(adb shell rm -r) and start the run again.')
        raise TimeoutError('Phone did not come back within 300 s after the reboot. adb devices: '+(seen or 'no device listed')+'.'
                           +(' Last adb error: '+last[:200].rstrip('.')+'.' if last else '')+hint)
    # Let the phone cool during the boot settle period; screen_awake restores
    # the display before app preparation and measurement.
    phone.sh('input','keyevent','KEYCODE_SLEEP',check=False)
    # Initialization wait is recorded and does not count towards app latency.
    for remaining in range(cfg['boot_settle_s'],0,-10):
        status(out,'boot_settle',remaining_s=remaining)
        time.sleep(min(10,remaining))
    return new


def temperatures(phone):
    raw=phone.sh('dumpsys','thermalservice')
    current=raw.split('Current temperatures from HAL')[-1].split('Current cooling')[0]
    values=re.findall(r'mValue=([0-9.]+)[^\n}]*mName=SKIN(?:[,}])',current,re.I)
    if not values: raise RuntimeError('Cannot read S25 SKIN temperature')
    return max(map(float,values))


def launcher(phone, package):
    text=phone.sh('cmd','package','resolve-activity','--brief','-a','android.intent.action.MAIN','-c','android.intent.category.LAUNCHER','-p',package)
    component=next((s.strip() for s in reversed(text.splitlines()) if '/' in s and not ' ' in s.strip()),None)
    if not component: raise ValueError('No launcher activity for '+package)
    return ['am','start','-W','-n',component]


def wait_reference(phone,cfg,app,folder,timeout=None):
    a=cfg['apps'][app]; first=None; matches=0; deadline=time.monotonic()+(timeout or a.get('timeout_s',30))
    while time.monotonic()<deadline:
        shot=phone.screenshot(cfg)
        if shot['frame'].width<=shot['frame'].height:
            matches=0; time.sleep(.25); continue
        error=visuals.reference_error(shot['frame'],HERE/a['reference'],a['roi'],a.get('reference_mode','gray'))
        if error<=a['match_mae']:
            if matches==0: first=shot
            matches+=1
            if matches==2:
                (folder/(app+'_ready.png')).write_bytes(first['png'])
                return first,error
        else: matches=0
        time.sleep(.2)
    (folder/(app+'_timeout.png')).write_bytes(shot['png'])
    raise TimeoutError(f'{app} reference not reached; initial setup/downloads or UI calibration may be incomplete')


def tap(phone, point, dimensions):
    phone.sh('input','tap',round(point[0]*dimensions[0]),round(point[1]*dimensions[1]))


def ensure_zero_ai(phone,cfg,folder):
    """Set AI to zero using the reviewed S25 menu image; fail on a changed UI."""
    a=cfg['apps']['stk_track']
    for attempt in range(26):
        shot=phone.screenshot(cfg)
        if visuals.reference_error(shot['frame'],HERE/a['reference'],a['roi'])>a['match_mae']:
            raise ValueError('Not the calibrated STK track menu while setting AI count')
        error=visuals.reference_error(shot['frame'],HERE/a['reference'],a['ai_zero_roi'])
        if error<=a.get('ai_zero_match_mae',5):
            (folder/'stk_ai_zero.png').write_bytes(shot['png'])
            save(folder/'stk_ai_zero.json',dict(verified=True,reference=a['reference'],roi=a['ai_zero_roi'],mae=error,stamp=shot['end']))
            return
        tap(phone,a['ai_decrease_tap'],shot['frame'].size);time.sleep(.2)
    raise ValueError('Cannot verify STK AI count zero against reviewed reference')


def prepare_app(phone,cfg,app,folder):
    a=cfg['apps'][app]
    if 'package' in a: phone.sh('am','force-stop',a['package'])
    phone.sh('input','keyevent','KEYCODE_HOME')
    if app=='message_open':
        phone.sh(*launcher(phone,a['package'])); time.sleep(2)
        # Samsung may restore the previous conversation. Start from the list.
        for attempt in range(3):
            shot=phone.screenshot(cfg)
            error=visuals.reference_error(shot['frame'],HERE/a['reference'],a['roi'])
            if error>a['match_mae']:
                (folder/'message_open_before.png').write_bytes(shot['png'])
                break
            phone.sh('input','keyevent','KEYCODE_BACK'); time.sleep(1)
        else: raise ValueError('Conversation already visible during message-open preparation')
    elif app=='stk_track':
        phone.sh(*launcher(phone,a['package']))
        shot,_=wait_reference(phone,cfg,'stk_start',folder)
        for point in a['route']:
            tap(phone,point,shot['frame'].size); time.sleep(3)
        wait_reference(phone,cfg,'stk_track',folder,timeout=15)
        if a.get('require_zero_ai'):
            ensure_zero_ai(phone,cfg,folder)
    elif app=='genshin':
        # No am kill-all: do not kill unrelated background apps or our LLM.
        time.sleep(60)


def measure_app(phone,cfg,app,folder,remote):
    a=cfg['apps'][app]
    start=phone.stamp(cfg)
    details={}
    if app in ('message_launch','gallery'):
        if app=='message_launch': command=launcher(phone,a['package'])
        elif a.get('album_driver')=='aosp':
            command=['am','start','-W','-a','android.intent.action.VIEW','-t','vnd.android.cursor.dir/image',
                     '-d',a['album_uri'],'-n',a['component']]
        else:
            command=['am','start','-W','-a',a['launch_action'],'-n',a['package']+'/com.samsung.android.gallery.app.activity.external.GalleryExternalActivity',
                     '--ei','ALBUM_ID',str(a['album_id'])]
        output=phone.sh(*command,timeout=120)
        (folder/'am_start.txt').write_text(output,encoding='utf-8')
        value=am_latency(output); metric='am_start_TotalTime_ms'
        # The app is force-stopped during the preparation, minutes before this. The system sometimes starts its process
        # again on its own in between (seen with the gallery when the cooling wait was long); the launch is then WARM
        # and several times shorter, so it is not the operation this cell measures.
        state=re.search(r'^LaunchState:\s*(\S+)',output,re.M)
        if not state or state[1]!='COLD':
            raise ValueError('Launch was '+(state[1] if state else 'unknown')+f', not COLD (TotalTime {value} ms): the app process was already running')
    elif app=='whisper':
        output=phone.sh('env','LD_LIBRARY_PATH='+str(Path(a['binary']).parent).replace('\\','/'),a['binary'],a['model'],timeout=120)
        (folder/'whisper.log').write_text(output,encoding='utf-8')
        match=re.search(r'LOAD_MS\s+([0-9.]+)',output)
        if not match: raise ValueError('Whisper did not report LOAD_MS')
        value=float(match[1]); metric='whisper_LOAD_MS'
    elif app in ('stk_start','message_open','stk_track'):
        if app=='stk_track':
            setup=phone.screenshot(cfg)
            (folder/'stk_track_before.png').write_bytes(setup['png'])
            if visuals.reference_error(setup['frame'],HERE/a['reference'],a['roi'])>a['match_mae']:
                raise ValueError('STK Start Race screen changed before measurement')
        name=folder.name+'.mp4'; movie=remote+'/'+name
        if phone.exists(movie+'.done'):
            raise RuntimeError('Recording destination is not fresh; refuse stale completion marker')
        # Event-relative stop uses SIGINT so the MP4 is finalized. A longer
        # watchdog bounds recording if the controller disappears.
        controlled='record_post_s' in a
        limit=a['record_seconds']+10 if controlled else a['record_seconds']
        code=shlex.join(['screenrecord','--verbose','--time-limit',str(limit),'--size','540x1200','--bit-rate','2000000',movie])
        code+=' & rp=$!; echo "$rp" > '+shlex.quote(movie+'.pid')+'; wait "$rp"; echo $? > '+shlex.quote(movie+'.done')
        phone.script('nohup sh -c '+shlex.quote(code)+' > '+shlex.quote(movie+'.log')+' 2>&1 < /dev/null &')
        try:
            # MP4 output is buffered: a static screen may record frames while
            # the file stays at 40 bytes. Waiting for 8 KB can consume the entire
            # recording before the trigger. Wait for recorder setup instead;
            # native timestamps later verify that recording brackets the trigger.
            recording_deadline=time.monotonic()+20
            while time.monotonic()<recording_deadline:
                if phone.exists(movie+'.done'):
                    raise RuntimeError('Screenrecord stopped before app trigger: '+phone.cat(movie+'.log'))
                if 'Content area is ' in phone.cat(movie+'.log'):
                    time.sleep(a.get('record_pre_s',1))
                    break
                time.sleep(.25)
            else:
                raise TimeoutError('Screenrecord did not finish setup before app trigger')
            if app=='stk_track':
                command=['input','tap',str(round(a['start_tap'][0]*setup['frame'].width)),str(round(a['start_tap'][1]*setup['frame'].height))]
            else:
                command=launcher(phone,a['package']) if app=='stk_start' else ['am','start','-W','-a','android.intent.action.VIEW','-p',a['package'],'-d',a['thread_uri']]
            if app=='message_open' and a.get('component'): command+=['-n',a['component']]
            stamped=phone.script(shlex.quote(cfg['remote']+'/clock')+'; '+shlex.join(command))
            stamp_line,_,output=stamped.partition('\n')
            start=tuple(map(int,stamp_line.split()))
            (folder/'am_start.txt').write_text(output,encoding='utf-8')
            if app!='stk_track' and (not re.search(r'^Status:\s*ok\s*$',output,re.M) or 'Error' in output):
                raise ValueError('Video-triggered activity failed: '+output)
            if controlled:
                # Use the same phone clock as the tap; ADB transport time is
                # included in the check, not accumulated as extra sleep.
                remaining=a['record_post_s']-(phone.stamp(cfg)[0]-start[0])/1e6
                if remaining>0:time.sleep(remaining)
                phone.script('kill -INT "$(cat '+shlex.quote(movie+'.pid')+')"')
            deadline=time.monotonic()+a['record_seconds']+15
            while not phone.exists(movie+'.done'):
                if time.monotonic()>deadline: raise TimeoutError('STK screenrecord timed out')
                time.sleep(1)
            if phone.cat(movie+'.done')!='0': raise RuntimeError('STK screenrecord failed')
            shot=phone.screenshot(cfg)
            (folder/(app+'_final.png')).write_bytes(shot['png'])
            if app!='stk_track' and visuals.reference_error(shot['frame'],HERE/a['reference'],a['roi'])>a['match_mae']:
                raise ValueError(app+' recording did not end at the calibrated target screen')
        finally:
            pid=phone.cat(movie+'.pid')
            if pid.isdigit() and not phone.exists(movie+'.done'): phone.sh('kill','-INT',pid,check=False)
        value=None
        metric={'stk_start':'video_home_to_menu_ms','message_open':'video_list_to_conversation_ms','stk_track':'video_tap_to_race_scene_ms'}[app]
        details=dict(video_relative=name,note=a.get('measurement_note','Samsung conversation uses existing Activity and reports am TotalTime=0; use video UI transition instead') if app=='message_open' else 'Home to stable menu')
        if controlled:
            details.update(record_pre_s=a['record_pre_s'],record_post_s=a['record_post_s'])
        if app=='stk_track':
            details.update(note='Phone clock immediately before input tap to first recorded race-scene frame; excludes camera intro and countdown. No timer subtraction.',
                           scene_model=a.get('scene_model'),record_seconds=a['record_seconds'],
                           tap_coordinates=command[2:])
            # Diagnostic only. A long load may not have started its timer yet.
            try:details['final_timer_diagnostic']=visuals.timer(shot['frame'],HERE/'stk_timer_tpl.npz')[0]
            except ValueError as error:details['final_timer_diagnostic_error']=str(error)
    elif app=='genshin':
        phone.sh(*launcher(phone,a['package']),timeout=120)
        shot,error=wait_reference(phone,cfg,app,folder)
        value=(shot['end'][0]-start[0])/1000; metric='launch_to_reference_upper_bound_ms'
        details=dict(reference_mae=error,capture_interval_ms=(shot['end'][0]-shot['start'][0])/1000,
                     detection_interval_ms=[(shot['start'][0]-start[0])/1000,value],
                     note='Screenshot-based title detection; bounds include launch/polling/capture overhead')
    else:
        raise ValueError('Unsupported measured app: '+app)
    end=phone.stamp(cfg)
    return dict(latency_ms=value,metric=metric,app_start=start,app_end=end,details=details)


def metrics(folder,result):
    # All intervals use the phone clock. Do not include paused/cooling time.
    log=(folder/'llm.log').read_text(errors='replace') if (folder/'llm.log').exists() else ''
    if result['app'] in ('stk_start','message_open','stk_track'):
        try:
            options={}
            if result['app']=='stk_track':
                options=dict(scene_model=HERE/result['details']['scene_model'],evidence_dir=folder/'trial_1')
            video=folder/result['details']['video_relative']
            result.update(visuals.video_latency(video,mode=result['app'],start_wall_ms=result['app_start'][1],**options))
            if 'record_post_s' in result['details']:
                stamps=visuals.winscope_wall_ns(video.read_bytes())
                pre=result['app_start'][1]/1000-stamps[0]/1e9
                post=stamps[-1]/1e9-result['app_start'][1]/1000
                result['recording_window']=dict(pre_s=pre,post_s=post,
                    requested_pre_s=result['details']['record_pre_s'],requested_post_s=result['details']['record_post_s'])
                if not (result['details']['record_pre_s']-.25<=pre<=result['details']['record_pre_s']+2
                        and result['details']['record_post_s']-.5<=post<=result['details']['record_post_s']+2):
                    raise ValueError('Recording does not cover requested pre/post event window: '+str(result['recording_window']))
        except (ValueError,FileNotFoundError) as e: result['valid']=False; result['error']=str(e)
    w0,w1=result['decode_start'][1],result['decode_end'][1]
    rounds=[tuple(map(int,m)) for m in re.findall(r'RND wall_ms=(\d+) rounds=(\d+) tok=(\d+)',log)]
    rounds=[r for r in rounds if w0<=r[0]<=w1]
    result['llm_round_ms']=((rounds[-1][0]-rounds[0][0])/(rounds[-1][1]-rounds[0][1])) if len(rounds)>1 and rounds[-1][1]>rounds[0][1] else None
    result['llm_round_samples']=len(rounds)
    # Store timeline raw; bandwidth is an estimate from rounded staging layer MB.
    result['llm_read_GBs']=None
    if result['cond']=='res': result['llm_read_GBs']=0.0
    tl=folder/'timeline.csv'; layer=re.search(r'x ([0-9.]+) MB, prefetch',log)
    if tl.exists() and layer:
        import csv
        a,b=result['decode_start'][0],result['decode_end'][0]; amount=0
        with tl.open() as stream:
            for row in csv.reader(stream):
                if row and row[0]=='wread':
                    begin,finish=int(row[2]),int(row[3])
                    if finish>begin: amount+=float(layer[1])*max(0,min(b,finish)-max(a,begin))/(finish-begin)
        # The runtime prints the staging size as bytes/1048576 under the label MB, so `amount` is MiB.
        result['llm_read_GBs']=amount*1048576/1e9/((b-a)/1e6) if b>a else None
        result['bandwidth_note']='decode start to end of the measurement; rounded MiB staging size; boundary reads prorated; decimal GB/s; logical estimate'


def calibrate(phone,cfg,app,confirm_route=False):
    a=cfg['apps'][app]
    if 'reference' not in a: raise ValueError('This app does not use a screenshot reference')
    focus=phone.sh('dumpsys','window')
    lines='\n'.join(s for s in focus.splitlines() if 'mCurrentFocus=' in s)
    if a['package'] not in lines: raise ValueError('Put the intended app on its ready screen first')
    shot=phone.screenshot(cfg)
    if shot['frame'].width<=shot['frame'].height: raise ValueError('Expected landscape game screen')
    path=HERE/a['reference']; path.parent.mkdir(parents=True,exist_ok=True)
    shot['frame'].save(path)
    save(path.with_suffix('.json'),dict(package=a['package'],dimensions=shot['frame'].size,
          clock=shot['start'],sha256=sha(path),label=app,route_confirmed=confirm_route))
    if confirm_route:
        if app!='stk_track': raise ValueError('--confirm-route applies only to stk_track')
        cfg['apps']['stk_track']['route_calibrated']=True
    return dict(reference=str(path),dimensions=shot['frame'].size)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['inspect','build','deploy','calibrate','watch'])
    parser.add_argument('--serial'); parser.add_argument('--model',choices=['4b','8b'],default='4b')
    parser.add_argument('--apps',nargs='+',choices=APPS,default=list(APPS))
    parser.add_argument('--out',type=Path); parser.add_argument('--confirm-route',action='store_true')
    args=parser.parse_args(); cfg=config()
    if args.serial: cfg['serial']=args.serial
    phone=Phone(cfg['serial'])
    if args.command=='build': build(); print('Built Android monotonic clock helper'); return
    if args.command=='inspect':
        report=inspect(phone,cfg,args.model,args.apps)
        if args.out: save(args.out,report)
        print(json.dumps(report,indent=2,ensure_ascii=False)); return
    if args.command=='deploy': print(json.dumps(deploy(phone,cfg),indent=2)); return
    if args.command=='calibrate':
        if len(args.apps)!=1: parser.error('calibrate requires exactly one --apps entry')
        print(json.dumps(calibrate(phone,cfg,args.apps[0],args.confirm_route),indent=2))
        if args.confirm_route: print('Set apps.stk_track.route_calibrated to true in config.json')
        return
    if args.command=='watch':
        if not args.out: parser.error('watch requires --out <campaign directory>')
        while True:
            try: print(json.dumps(read(args.out/'status.json'),ensure_ascii=False),flush=True)
            except FileNotFoundError: print('Waiting for status.json',flush=True)
            time.sleep(5)

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt: print('Controller interrupted; its worker is stopped in cleanup.'); raise SystemExit(130)
