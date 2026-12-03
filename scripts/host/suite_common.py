"""Pieces shared by the app-latency runs: metric completeness, output-path check, the thermal observer's samples for
one trial, the per-run reports, and the SuperTuxKart track windows (tap to first race frame)."""
import csv
import os
import re
import subprocess
import sys

from env import CONFIG, HERE
from protocol import save


def all_metrics(row):
    if row.get('app')=='stk_track' and row.get('metric')!='video_tap_to_race_scene_ms':return False
    mode=row.get('mode')
    return (row.get('latency_ms') is not None and (mode=='none' or row.get('llm_round_ms') is not None)
            and row.get('llm_read_GBs') is not None
            and (mode in ['none','res'] or row.get('timeline_covers_measurement') is True))


def validate_output_path(out):
    # adb pull / FFmpeg and standard Win32 file APIs do not consistently accept
    # long paths even when Python can create the parent directories.
    longest=out.resolve()/'trials/8b_message_open/message_open_idle_attempt1/message_open/trial_1/message_open_before.png'
    if os.name=='nt' and len(str(longest))>245:
        raise ValueError('Result paths exceed the Windows safety margin; choose a shorter --out directory: '+str(out))


def observer_audit(root,row):
    if not row.get('decode_start') or not row.get('decode_end'):return dict(coverage=False,caps=[])
    b,e=row['decode_start'],row['decode_end'];path=root/'gpu_thermal_observer.csv'
    if not path.exists():return dict(coverage=False,caps=[])
    with path.open(encoding='utf-8',newline='') as f:
        records=[x for x in csv.DictReader(f) if x.get('model')==row['model'] and x.get('app')==row['app']
            and x.get('mode')==row['mode'] and x.get('read_begin_mono_us','').isdigit()
            and b[0]<=int(x['read_begin_mono_us'])<=e[0]
            and b[1]<=int(x['read_begin_wall_ms'])<=e[1]]
    stamps=sorted(int(x['read_begin_mono_us']) for x in records)
    coverage=bool(stamps) and stamps[0]<=b[0]+2500000 and stamps[-1]>=e[0]-2500000 \
        and all(y-x<=3000000 for x,y in zip(stamps,stamps[1:]))
    hot=[max(int(x[f'gpuss_{i}_mC']) for i in range(8))/1000 for x in records]
    skin=[float(x['skin_C']) for x in records if x.get('skin_C')]
    return dict(coverage=coverage,samples=len(records),caps=sorted({int(x['gpu_max_Hz']) for x in records}),
                gpu_peak_C=max(hot) if hot else None,skin_peak_C=max(skin) if skin else None,
                max_gap_s=max(((y-x)/1e6 for x,y in zip(stamps,stamps[1:])),default=None))


def refresh_reports(root,old,new):
    save(root/'new_results.json',new)
    combined={ (x['model'],x['app'],x['mode']):x for x in old }
    for row in new:combined[row['model'],row['app'],row['mode']]=row
    all_rows=list(combined.values());save(root/'results.json',all_rows)
    fields=['model','app','mode','metric','captured','strict_valid','latency_ms','llm_round_ms','llm_read_GBs',
            'gpu_cap_observed','gpu_cap_drop_percent','gpu_peak_C','skin_peak_C','source_root','session_directory','error']
    with (root/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(all_rows)
    process=subprocess.run([sys.executable,'-X','utf8',str(HERE/'report_app_latency.py'),str(root)],
                           capture_output=True,timeout=90)
    if process.returncode:
        (root/'plot_error.log').write_bytes(process.stdout+process.stderr)


def track_window_metrics(root,row,session):
    if row.get('latency_ms') is None:return
    anchor_us,anchor_wall=row['app_start']
    end_wall=row['race_scene_wall_ns']/1e6
    # Subtract integer epoch nanoseconds before conversion for precision.
    end_us=anchor_us+(row['race_scene_wall_ns']-anchor_wall*1000000)/1000
    decode_us,decode_wall=row['decode_start']
    row['metric_windows']=dict(bw_begin_mono_us=anchor_us,bw_end_mono_us=end_us,
        round_begin_wall_ms=decode_wall,round_end_wall_ms=end_wall,
        round_pre_app_settle_included=True,post_ready_recording_excluded=True,
        original_observation_end=row['decode_end'])
    if row['mode']=='none':return
    row['original_decode_window_metrics']={k:row.get(k) for k in ('llm_read_GBs','llm_round_ms','llm_round_samples')}
    log=(session/'llm.log').read_text(encoding='utf-8',errors='replace')
    completions=[tuple(map(int,m)) for m in re.findall(r'RND wall_ms=(\d+) rounds=(\d+) tok=(\d+)',log)]
    selected=[v for v in completions if decode_wall<=v[0]<=end_wall]
    count=selected[-1][1]-selected[0][1] if len(selected)>1 else 0
    row['llm_round_ms']=(selected[-1][0]-selected[0][0])/count if count else None
    row['llm_round_samples']=len(selected);row['complete_rounds_to_ready']=count
    if row['mode']=='res':row['llm_read_GBs']=0.0
    else:
        match=re.search(r'x ([0-9.]+) MB, prefetch',log)
        if not match:raise ValueError('Missing staging-layer size')
        with (session/'timeline.csv').open() as f:
            events=[(int(x[2]),int(x[3])) for x in csv.reader(f) if x and x[0]=='wread']
        if not events or max(b for a,b in events)<end_us:raise ValueError('Read timeline misses track-ready endpoint')
        if not decode_us<=anchor_us<end_us<=row['decode_end'][0]:raise ValueError('Track-ready endpoint outside decode observation')
        amount=sum(float(match[1])*max(0,min(end_us,b)-max(anchor_us,a))/(b-a) for a,b in events if b>a)
        row['llm_read_GBs']=amount*1048576/1e9/((end_us-anchor_us)/1e6)
        row['bandwidth_note']='app tap to native first race scene; rounded MiB staging size; boundary reads prorated; decimal GB/s; logical estimate'
    if row['llm_round_ms'] is None:raise ValueError('No complete round interval from decode start to track ready')


def track_load_caps(root,row):
    if not row.get('race_scene_wall_ns'):return
    a=row['app_start'][0];b=a+(row['race_scene_wall_ns']-row['app_start'][1]*1000000)/1000
    path=root/'gpu_thermal_observer.csv';samples=[]
    if path.exists():
        with path.open() as f:
            for x in csv.DictReader(f):
                if x.get('model')!=row['model'] or x.get('mode')!=row['mode']:continue
                if not x.get('read_begin_mono_us','').isdigit():continue
                if a<=int(x['read_begin_mono_us'])<=b and row['app_start'][1]<=int(x['read_begin_wall_ms'])<=row['race_scene_wall_ns']/1e6:samples.append(x)
    caps=sorted({int(x['gpu_max_Hz']) for x in samples})
    row['loading_thermal']=dict(samples=len(samples),gpu_max_Hz=caps,
        gpu_cap_observed=any(x<CONFIG['gpu_nominal_Hz'] for x in caps) if caps else None,
        gpu_peak_C=max((int(x[f'gpuss_{i}_mC'])/1000 for x in samples for i in range(8)),default=None),
        skin_peak_C=max((float(x['skin_C']) for x in samples if x.get('skin_C')),default=None),
        note='Only sample starts within tap-to-race interval; zero samples does not establish absence of cap')
