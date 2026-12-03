"""Checks the LLM app's I/O-priority lines (IOPRIO_CONFIG, IOPRIO_THREAD) in its log and logcat."""
import re


def inspect_ioprio(text, mode, begin=None, end=None):
    configs, threads = [], []
    for line in text.splitlines():
        if 'IOPRIO_CONFIG ' in line:
            configs.append(dict(re.findall(r'(\w+)=([^\s]+)', line.split('IOPRIO_CONFIG ', 1)[1])))
        elif 'IOPRIO_THREAD ' in line:
            entry = dict(re.findall(r'(\w+)=([^\s]+)', line.split('IOPRIO_THREAD ', 1)[1]))
            if 'mono_us' not in entry:
                continue
            stamp = int(entry['mono_us'])
            if (begin is None or stamp >= begin) and (end is None or stamp <= end):
                threads.append(entry)
    matched = [c for c in configs if c.get('mode') == mode]
    configured = bool(matched) and all(
        int(c.get('get_errno', '-1')) == 0 and (
            (c.get('attempted') == '1' and c.get('set_rc') == '0' and c.get('class') == '3')
            if mode == 'idle' else c.get('attempted') == '0')
        for c in matched)
    # A few APK support threads can read 4-266 KiB while decoding. A model
    # weight reader transfers MiB per sample; retain the small reads separately
    # instead of mistaking them for a weight reader with the wrong I/O class.
    reads = [t for t in threads if t.get('io_readable') == '1'
             and t.get('delta_valid') == '1' and int(t.get('read_bytes_delta', '0')) > 0]
    readers = [t for t in reads if int(t['read_bytes_delta']) >= 1 << 20]
    incidental = [t for t in reads if int(t['read_bytes_delta']) < 1 << 20]
    expected = {'3'} if mode == 'idle' else {'0', '2'}
    mismatched = [t for t in readers if t.get('class') not in expected or t.get('error') != '0']
    stamps = sorted({int(t['mono_us']) for t in threads})
    coverage = bool(stamps)
    if begin is not None and end is not None:
        coverage = (coverage and stamps[0] <= begin+2500000 and stamps[-1] >= end-2500000
                    and all(y-x <= 3000000 for x, y in zip(stamps, stamps[1:])))
    return dict(mode=mode, worker_setting_verified=configured, sampled_threads=len(threads),
                active_read_samples=len(readers), active_read_tids=sorted({int(t['tid']) for t in readers}),
                active_read_classes=sorted({int(t['class']) for t in readers}),
                incidental_read_samples=len(incidental),
                incidental_read_bytes=sum(int(t['read_bytes_delta']) for t in incidental),
                reader_min_sample_bytes=1 << 20,
                mismatched_read_samples=mismatched,
                audit_covers_window=coverage,
                verified=configured and bool(readers) and not mismatched and coverage,
                limitation='Sampled thread priority and read counters; not a trace of UFS service order.')
