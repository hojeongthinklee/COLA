"""Reference matching and STK timer OCR, using Pillow/numpy (no OpenCV)."""
import io
import csv
import json
import subprocess
import struct
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image


def decode(png):
    return Image.open(io.BytesIO(png)).convert('RGB')


def decode_raw(raw):
    if len(raw)<12: raise ValueError('Truncated raw screencap header')
    w,h,fmt=struct.unpack_from('<III',raw)
    channels=4 if fmt in (1,2) else 3 if fmt==3 else 0
    if not channels or not 0<w<=10000 or not 0<h<=10000: raise ValueError('Unsupported raw screencap format')
    header=len(raw)-w*h*channels
    if header not in (12,16,20): raise ValueError('Raw screencap payload size mismatch')
    return Image.frombytes('RGBA' if channels==4 else 'RGB',(w,h),raw[header:]).convert('RGB')


def reference_error(frame, path, roi, mode='gray'):
    reference = Image.open(path).convert('RGB')
    if frame.size != reference.size:
        raise ValueError(f'Reference resolution changed: {frame.size} != {reference.size}')
    w, h = frame.size
    box = tuple(round(v * (w if i % 2 == 0 else h)) for i, v in enumerate(roi))
    def region(image):
        crop = image.crop(box)
        if mode == 'white-mask':
            rgb = np.asarray(crop.convert('RGB'), dtype=np.int16)
            white = (rgb.min(axis=2) > 210) & (np.ptp(rgb, axis=2) < 35)
            crop = Image.fromarray(white.astype(np.uint8)*255)
        elif mode != 'gray':
            raise ValueError('Unknown reference mode: '+mode)
        return np.asarray(crop.convert('L').resize((160, 48)), dtype=float)
    a, b = region(frame), region(reference)
    return float(np.abs(a - b).mean())


def glyphs(frame):
    # Timer is anchored to the right edge; S25 is 2340x1080, board 2400x1080.
    w, h = frame.size
    if w <= h:
        raise ValueError('STK timer requires a landscape screenshot')
    scale = h / 1080
    crop = np.asarray(frame.crop((w-round(400*scale), round(10*scale), w, round(90*scale))))
    white = (crop[:, :, :3] > 200).all(axis=2)
    seen = np.zeros(white.shape, dtype=bool)
    comps = []
    height, width = white.shape
    for y, x in zip(*np.nonzero(white)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        stack, points = [(int(y), int(x))], []
        while stack:
            yy, xx = stack.pop(); points.append((yy, xx))
            for ny in range(max(0, yy-1), min(height, yy+2)):
                for nx in range(max(0, xx-1), min(width, xx+2)):
                    if white[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; stack.append((ny, nx))
        if len(points) > 20 * scale * scale:
            ys, xs = zip(*points)
            comps.append((min(xs), min(ys), max(xs)+1, max(ys)+1))
    if not comps:
        raise ValueError('No timer digits detected')
    tallest = max(b[3]-b[1] for b in comps)
    comps = sorted((b for b in comps if b[3]-b[1] > .7*tallest), key=lambda b: b[0])
    if len(comps) != 7:
        raise ValueError(f'Expected 7 timer digits, found {len(comps)}')
    return [np.asarray(Image.fromarray(white[b[1]:b[3], b[0]:b[2]].astype(np.float32))
                       .resize((16, 24), Image.Resampling.BOX)).ravel() for b in comps]


def timer(frame, templates):
    with np.load(templates) as data:
        keys = sorted(data.files)
        if keys != list('0123456789'):
            raise ValueError('Timer templates must contain all ten digits')
        matrix = np.stack([data[k] for k in keys])
    digits, errors = [], []
    for g in glyphs(frame):
        distances = ((matrix-g)**2).mean(axis=1)
        best = int(np.argmin(distances))
        digits.append(keys[best]); errors.append(float(distances[best]))
    text = ''.join(digits)
    if max(errors) > .20 or int(text[2:4]) >= 60:
        raise ValueError(f'Unreliable timer OCR: {text}, errors={errors}')
    return int(text[:2])*60 + int(text[2:4]) + int(text[4:])/1000, errors


def winscope_wall_ns(data):
    # AOSP screenrecord.cpp writeWinscopeMetadata, version 2. Metadata carries
    # elapsed frame timestamps and realtime-minus-elapsed, both in nanoseconds.
    magic=b'#VV1NSC0PET1ME2#'
    offset=data.find(magic)
    if offset<0: raise ValueError('Screenrecord Winscope v2 timestamps missing')
    offset+=len(magic)
    try:
        version, real_minus_elapsed, count=struct.unpack_from('<IqI',data,offset)
        if version!=2 or not 1<=count<=100000: raise ValueError('Invalid Winscope header')
        frames=struct.unpack_from('<'+'Q'*count,data,offset+16)
    except struct.error as e: raise ValueError('Truncated Winscope metadata') from e
    if any(b<a for a,b in zip(frames,frames[1:])): raise ValueError('Nonmonotonic frame timestamps')
    return [value+real_minus_elapsed for value in frames]


def track_video_frames(path):
    """Native frames, with the 2340x1080 game viewport isolated from letterbox.

    screenrecord is fixed to 540x1200. At half size the game occupies y=238..362;
    keeping its 160x74 RGB thumbnail preserves colour/shape without black bars.
    No fps filter, interpolation, frame duplication, or timer OCR is used.
    """
    command=['ffmpeg','-v','error','-i',str(path),'-vf',
             'scale=270:600,crop=270:124:0:238,scale=160:74',
             '-fps_mode','passthrough','-enc_time_base','1:1000000','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    errors=tempfile.TemporaryFile()
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=errors)
    frames=[]
    try:
        while True:
            raw=process.stdout.read(160*74*3)
            if not raw:break
            if len(raw)!=160*74*3:raise ValueError('Truncated STK native video frame')
            frames.append(np.frombuffer(raw,dtype=np.uint8).reshape(74,160,3).copy())
        code=process.wait();errors.seek(0);error=errors.read().decode(errors='replace')
        if code!=0:raise ValueError('STK video decode failed: '+error[-2000:])
    finally:
        if process.poll() is None:process.kill();process.wait()
        process.stdout.close();errors.close()
    return frames


def select_track_scene(frames,times,start_wall_ms,model):
    """Positive race-scene templates reject menu/loading/blank transitions.

    Loading need not appear in the video. Confirming subsequent race frames
    rejects a transient corrupted frame, while the endpoint stays the first
    matching native frame. Sparse capture gaps are reported, never interpolated.
    """
    if len(times)!=len(frames) or len(frames)<4:raise ValueError('STK frame/timestamp count mismatch')
    start_ns=start_wall_ms*1000000
    if not times[0]<start_ns<times[-1]:raise ValueError('Tap outside recorded STK frame interval')
    race=np.asarray(model['race'],dtype=np.float32)
    negatives=np.asarray(model['negative'],dtype=np.float32)
    max_race=float(model['max_race_mae']);margin=float(model['minimum_margin'])
    scores=[];index=None;consecutive=0
    for i,frame in enumerate(frames):
        frame=np.asarray(frame,dtype=np.float32)
        er=float(np.abs(race-frame).mean(axis=(1,2,3)).min())
        en=float(np.abs(negatives-frame).mean(axis=(1,2,3)).min())
        scores.append((er,en,er<=max_race and en-er>=margin))
        if times[i]<start_ns and scores[-1][2]:raise ValueError('Race scene already visible before tap')
        consecutive=consecutive+1 if times[i]>=start_ns and scores[-1][2] else 0
        if consecutive==3:index=i-2;break
    if index is None:raise ValueError('No validated first STK race-scene frame; review saved video')
    previous=max(start_ns,times[index-1])
    return dict(latency_ms=(times[index]-start_ns)/1e6,ready_frame=index,
                recorded_frames=len(times),race_scene_wall_ns=times[index],
                latency_interval_ms=[(previous-start_ns)/1e6,(times[index]-start_ns)/1e6],
                frame_gap_before_ready_ms=(times[index]-times[index-1])/1e6,
                scene_scores=scores,scene_race_mae=scores[index][0],scene_nonrace_mae=scores[index][1],
                metric_version='stk_track_scene_v1',
                method='Phone clock immediately before Start Race input tap to first native recorded race-scene frame; calibrated RGB scene templates; no timer or countdown subtraction')


def track_video_latency(path,start_wall_ms,scene_model,evidence_dir=None):
    if start_wall_ms is None or scene_model is None:raise ValueError('STK scene timing needs tap clock and reviewed calibration')
    frames=track_video_frames(path);times=winscope_wall_ns(Path(path).read_bytes())
    with np.load(scene_model) as data:model={key:data[key] for key in data.files}
    result=select_track_scene(frames,times,start_wall_ms,model)
    scores=result.pop('scene_scores')
    if evidence_dir is not None:
        folder=Path(evidence_dir);folder.mkdir(parents=True,exist_ok=True)
        index=result['ready_frame']
        for offset,name in [(-1,'scene_previous.png'),(0,'scene_first.png'),(1,'scene_next.png')]:
            Image.fromarray(frames[index+offset]).save(folder/name)
        with (folder/'scene_scores.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.writer(stream);writer.writerow(['frame','wall_ns','relative_tap_ms','race_mae','nonrace_mae','is_race'])
            writer.writerows((i,t,(t-start_wall_ms*1000000)/1e6,*s) for i,(t,s) in enumerate(zip(times,scores)))
        (folder/'scene_detection.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def video_latency(path, mode='stk_start', start_wall_ms=None, scene_model=None, evidence_dir=None):
    """Board's home-change -> stable menu ROI, resampled at 30 Hz with FFmpeg.

    Phone screenrecord uses 540x1200 portrait, letterboxing the landscape game.
    Keep only the ROI per frame to limit host memory. Final menu identity must
    separately pass the calibrated S25 screenshot check in the controller.
    """
    if mode=='stk_track':return track_video_latency(path,start_wall_ms,scene_model,evidence_dir)
    filt='scale=270:600' if mode=='message_open' else 'fps=30,scale=270:600'
    command=['ffmpeg','-v','error','-i',str(path),'-vf',filt,
             '-fps_mode','passthrough','-enc_time_base','1:1000000','-f','rawvideo','-pix_fmt','gray','pipe:1']
    errors=tempfile.TemporaryFile()
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=errors)
    count=0; home=None; launch=None; regions=[]
    try:
        while True:
            raw=process.stdout.read(270*600)
            if not raw: break
            if len(raw)!=270*600: raise ValueError('Truncated decoded video frame')
            frame=np.frombuffer(raw,dtype=np.uint8).reshape(600,270).astype(np.float32)
            if home is None: home=frame
            if launch is None and np.abs(frame-home).mean()>8: launch=count/30
            if mode=='stk_start': region=frame[300:330,round(.08*270):round(.92*270)]
            elif mode=='message_open': region=frame[60:500,20:250]
            else: raise ValueError('Unsupported video metric: '+mode)
            regions.append(region.copy())
            count+=1
        code=process.wait();errors.seek(0);error=errors.read().decode(errors='replace')
        if code!=0: raise ValueError('Video decode failed: '+error[-2000:])
    finally:
        if process.poll() is None: process.kill(); process.wait()
        process.stdout.close(); errors.close()
    if len(regions)<5: raise ValueError('Too few recorded frames for '+mode)
    if mode=='stk_start' and launch is None: raise ValueError('No launch transition in STK video')
    last=regions[-1]
    distance=[float(np.abs(r-last).mean()) for r in regions]
    if mode=='message_open':
        if start_wall_ms is None: raise ValueError('Conversation timing requires the phone trigger timestamp')
        times=winscope_wall_ns(Path(path).read_bytes())
        if len(times)!=len(regions): raise ValueError('Video frame count differs from Winscope timestamps')
        start_ns=start_wall_ms*1000000
        if not times[0]<start_ns<times[-1]: raise ValueError('Trigger outside recorded frame interval')
        if distance[0]<6: raise ValueError('Conversation was already displayed before the trigger')
        index=next((i for i in range(len(distance)-2) if times[i]>=start_ns and all(v<6 for v in distance[i:i+3])),None)
        if index is None: raise ValueError('Conversation target not reached after trigger')
        return dict(latency_ms=(times[index]-start_ns)/1e6,ready_frame=index,recorded_frames=len(times),
                    frame_gap_before_ready_ms=(times[index]-times[index-1])/1e6 if index else None,
                    method='Phone intent trigger to first stable conversation frame; native frame timestamps from AOSP Winscope v2')
    ready=next((i/30 for i in range(len(distance)-4) if i/30>launch and all(v<6 for v in distance[i:i+5])),None)
    if ready is None: raise ValueError('No stable STK menu in video')
    return dict(latency_ms=(ready-launch)*1000,video_launch_s=launch,video_ready_s=ready,
                analysis_fps=30,method=mode+' ROI, mean difference <6 for 5 frames after first visible transition')
