"""Offline estimates from native wread events; never label these hardware UFS counters."""
import csv
import re


def estimate(events, layer_mb, begin, end):
    if end <= begin:
        return None
    amount = sum(layer_mb * max(0, min(end, b)-max(begin, a))/(b-a)
                 for a,b in events if b>a)
    return amount*1048576/1e9/((end-begin)/1e6)   # layer_mb is MiB (bytes/1048576 in the runtime's log); decimal GB/s


def analyze(session, row):
    if row['mode'] in ('none','res'):
        return dict(decode_GBs=0.0, app_GBs=0.0, note='No streaming reads by design')
    log=(session/'llm.log').read_text(encoding='utf-8',errors='replace')
    match=re.search(r'x ([0-9.]+) MB, prefetch',log)
    if not match or not (session/'timeline.csv').exists():
        raise ValueError('Missing layer size or read timeline')
    with (session/'timeline.csv').open() as f:
        events=[(int(x[2]),int(x[3])) for x in csv.reader(f) if len(x)>=4 and x[0]=='wread']
    b,e=row['decode_start'][0],row['decode_end'][0]
    if not events or max(y for x,y in events)<e:
        raise ValueError('Read timeline does not cover decode window')
    # The STK cold-start metric starts at the first visible transition, not tap.
    # Avoid claiming frame-exact app-window alignment for that metric.
    if row['app']=='stk_start':
        return dict(decode_GBs=estimate(events,float(match[1]),b,e),app_GBs=None,
                    note='STK start needs first-change native timestamp alignment; no approximate app window substituted')
    a=row['app_start'][0];z=a+row['latency_ms']*1000
    mb=float(match[1])
    return dict(decode_GBs=estimate(events,mb,b,e),app_GBs=estimate(events,mb,a,z),
                before_app_GBs=estimate(events,mb,b,a),after_app_GBs=estimate(events,mb,z,e),
                app_window_mono_us=[a,z],decode_window_mono_us=[b,e],
                note='Rounded layer size and uniformly prorated boundary-crossing read events; estimated logical read rate, not physical UFS traffic. Very short app windows have boundary uncertainty.')
