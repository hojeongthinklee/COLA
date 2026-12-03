"""Check one seqtest condition at the UFS command level from its kernel trace.

  python trace_check.py <run>/r1_00_k2_seq [more folders ...]

Reports, inside the probe window: how many stream commands were in flight, whether the stream's addresses
were really contiguous (on disk and in time order), and the UFS command time of the probe's reads.
The same definitions as the app-latency trace analysis: stream = threads with >= 200 commands of 64 KiB or more,
stuck = send_req -> complete_rsp over 5 ms.
"""
import bisect, re, statistics as st, sys
from collections import Counter
from pathlib import Path

from perfetto.protos.perfetto.trace.perfetto_trace_pb2 import Trace


def clock(text, tag):
    m = re.search(tag + r' mono_ns=(\d+) boot_ns=(\d+)', text)
    return int(m.group(2)) if m else None


def analyze(folder):
    folder = Path(folder)
    t = Trace(); t.ParseFromString((folder / 'kernel.pftrace').read_bytes())
    probe = (folder / 'probe.txt').read_text(errors='replace') if (folder / 'probe.txt').exists() else ''
    w0, w1 = clock(probe, 'PROBE_CLOCK'), clock(probe, 'PROBE_END')
    evs = []
    for p in t.packet:
        if not p.HasField('ftrace_events'): continue
        for e in p.ftrace_events.event:
            if e.HasField('ufshcd_command'): evs.append((e.timestamp, 0, e.pid, e.ufshcd_command))
            elif e.HasField('block_rq_issue'): evs.append((e.timestamp, 1, e.pid, e.block_rq_issue))
    evs.sort(key=lambda x: (x[0], -x[1]))
    if w0 is None: w0, w1 = evs[0][0], evs[-1][0]
    sends = {}; cmds = []; comm = {}
    for ts, kind, pid, v in evs:
        if kind == 1:
            comm[(v.sector, v.nr_sector)] = v.comm; continue
        key = (v.dev_name, v.tag)
        if v.str_t == 0: sends[key] = (ts, pid, v.lba, v.transfer_len)
        elif v.str_t == 1 and key in sends:
            a, tid, lba, size = sends.pop(key)
            if lba != v.lba or size != v.transfer_len or size <= 0: continue
            cmds.append(dict(start=a, finish=ts, d=(ts - a) / 1e6, tid=tid, lba=lba, bytes=size, comm=comm.get((lba * 8, size // 512), '?')))
    big = Counter(c['tid'] for c in cmds if c['bytes'] >= 65536)   # 64 KiB and larger: stream pieces down to 128 KiB, never the 4-16 KiB probe reads
    stream_tids = {tid for tid, n in big.items() if n >= 200}
    stream = [c for c in cmds if c['tid'] in stream_tids]
    sw = [c for c in stream if w0 <= c['start'] <= w1]
    other = [c for c in cmds if c['tid'] not in stream_tids and w0 <= c['start'] <= w1]
    probes = [c for c in other if c['comm'].startswith('ufsk2')]

    # stream commands in flight over time, and the instants it drops to zero
    ev = sorted([(c['start'], 1) for c in stream] + [(c['finish'], -1) for c in stream]); cur = 0; idle = []; tm = Counter(); last = None
    for ts, dd in ev:
        if last is not None and w0 <= ts <= w1: tm[min(cur, 5)] += ts - max(last, w0)
        last = ts; cur += dd
        if cur == 0: idle.append(ts)
    tot = sum(tm.values()) or 1
    idle_w = [x for x in idle if w0 <= x <= w1]
    gaps = [(b - a) / 1e6 for a, b in zip(idle_w, idle_w[1:])]

    # address contiguity of the stream: on disk (extents) and in submission order
    ext = []
    for lba, size in sorted({(c['lba'], c['bytes']) for c in sw}):
        if ext and lba == ext[-1][0] + ext[-1][1] // 4096: ext[-1][1] += size
        else: ext.append([lba, size])
    sizes = sorted(e[1] / 1048576 for e in ext) or [0]
    follow = 0; recent = []
    for c in sorted(sw, key=lambda c: c['start']):
        follow += c['lba'] in recent
        recent = (recent + [c['lba'] + c['bytes'] // 4096])[-4:]

    def line(name, rows):
        if not rows: print(f' {name}: none'); return
        d = sorted(c['d'] for c in rows); stuck = [c for c in rows if c['d'] > 5]
        rel = sum(1 for c in stuck if (j := bisect.bisect_right(idle, c['finish'])) and c['finish'] - idle[j - 1] <= 400_000)
        print(f" {name}: n={len(d)} median={st.median(d):.3f} p99={d[int(.99 * (len(d) - 1))]:.3f} max={d[-1]:.2f} ms  >5ms={len(stuck)} >20ms={sum(x > 20 for x in d)}"
              f"  released <=0.4 ms after stream idle: {rel}/{len(stuck)}")

    print('====', folder.name)
    print(f" window {(w1 - w0) / 1e9:.1f} s, stream threads={len(stream_tids)}, stream commands={len(sw)}, sizes={Counter(c['bytes'] // 1024 for c in sw).most_common(3)} KiB")
    if sw:
        print(f" stream command ms: median={st.median(c['d'] for c in sw):.3f}")
        print(f" stream in flight (fraction of time): { {q: round(v / tot, 4) for q, v in sorted(tm.items())} }")
        print(f" stream drops to 0 in flight: {len(idle_w)} times, interval median={st.median(gaps) if gaps else 0:.1f} ms")
        print(f" stream on-disk extents: {len(ext)}, largest={sizes[-1]:.0f} MiB, median={st.median(sizes):.0f} MiB")
        print(f" stream commands that continue one of the previous 4 commands: {100 * follow / len(sw):.1f} %")
    line('probe (ufsk2) commands', probes)
    line('all non-stream commands', other)


for f in sys.argv[1:]:
    analyze(f)
