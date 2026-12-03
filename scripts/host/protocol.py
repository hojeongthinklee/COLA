"""Shared definitions of the S25 app-latency runs: conditions, JSON files, launch time, thermal audit."""
import hashlib
import json
import re
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONDITIONS = ('none', 'res', 'full', 'idle', 'seq1', 'ours')
APPS = ('message_launch', 'message_open', 'gallery', 'whisper', 'stk_start', 'stk_track', 'genshin')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex[:8]+'.tmp')
    try:
        temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        for attempt in range(31):
            try:
                temp.replace(path)
                break
            except PermissionError as error:
                # A Windows reader can briefly prevent replacement even though
                # the destination is writable. Do not lose an entire app block.
                if getattr(error,'winerror',None) not in (5,32,33) or attempt==30:raise
                time.sleep(min(.01*(attempt+1),.1))
    finally:
        temp.unlink(missing_ok=True)


def trial_remote(cfg, app):
    """Fresh device directory; previous campaign .done files cannot leak in."""
    return cfg['remote']+'/runs/'+app+'_'+uuid.uuid4().hex


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def am_latency(output):
    if re.search(r'Error|Exception|Warning: Activity not started|Status:\s*(?!ok\b)\S+', output):
        raise ValueError('App launch failed or reused the foreground activity: '+output[-800:])
    match = re.search(r'^TotalTime:\s*(\d+)\s*$', output, re.M)
    if not match or int(match[1]) <= 0:
        raise ValueError('No positive am start -W TotalTime')
    return int(match[1])


def telemetry(text):
    rows=[]
    for line in text.splitlines()[1:]:
        p=line.split()
        if len(p)!=7: continue
        try: rows.append(dict(mono_us=int(p[0]),wall_ms=int(p[1]),skin_C=float(p[2]),
                              cpu0_max_kHz=int(p[3]),cpu6_max_kHz=int(p[4]),gpu_max_Hz=int(p[5]),gpu_cur_Hz=int(p[6])))
        except ValueError: continue
    return rows


def audit(samples, start, end, nominal):
    rows=[s for s in samples if start <= s['mono_us'] <= end]
    if not rows: return dict(valid=False, reason='no thermal samples in decode/app window')
    return dict(valid=all(s['gpu_max_Hz']==nominal for s in rows),samples=len(rows),
                gpu_max_Hz=sorted({s['gpu_max_Hz'] for s in rows}),
                cpu0_max_kHz=sorted({s['cpu0_max_kHz'] for s in rows}),
                cpu6_max_kHz=sorted({s['cpu6_max_kHz'] for s in rows}),
                note='CPU cap changes retained; observed GPU cap changes invalidate trial. Sampling cannot exclude sub-sample restrictions.')
