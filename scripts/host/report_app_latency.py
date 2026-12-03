"""Three-metric coverage figures for the all-APK S25 suite; no speedup claim from n=1."""
import argparse
import csv
import json
import hashlib
import datetime
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

APPS=['message_launch','message_open','gallery','whisper','stk_start','stk_track','genshin']
APP_NAMES=['Messenger\ncold launch','Messenger\nchat open','Gallery','Whisper\nbase','STK\nstart','STK\ntrack load','Genshin']
MODES=['res','full','idle','seq1','ours']
LABELS=['No flash','Default','Priority (IDLE)','Sequential','Ours']
COLORS=['#999999','#d62728','#ff7f0e','#5594ca','#52a376']
SPECS=[('latency_ms','none','App latency / No LLM','ms'),('llm_round_ms','full','LLM round latency / Default','ms'),
       ('llm_read_GBs','full','LLM weight-read bandwidth / Default','GB/s')]
SESSION_FILES=['app_latency.png','llm_round_latency.png','llm_read_bandwidth.png']


def completed_sessions(plan,new_rows):
    """A session ends after every scheduled condition has a recorded attempt."""
    recorded={(x['model'],x['app'],x['mode']) for x in new_rows}
    groups={}
    for job in plan['jobs']:
        groups.setdefault((job['model'],job['app']),set()).add(job['mode'])
    return [key for key,modes in groups.items() if all((*key,mode) in recorded for mode in modes)]


def draw_session_metric(ax,rows,metric,baseline,title,unit):
    base=rows.get(baseline,{}).get(metric)
    normalized=isinstance(base,(int,float)) and base>0
    for i,mode in enumerate(MODES):
        row=rows.get(mode,{});value=row.get(metric)
        if value is None:
            ax.text(i,.02,'missing',ha='center',va='bottom',fontsize=10)
            continue
        height=value/base if normalized else value
        capped=row.get('gpu_cap_observed',False);valid=row.get('strict_valid',False)
        ax.bar(i,height,width=.65,color=COLORS[i],edgecolor='#762d2d' if not valid else 'white',
               hatch='///' if capped else 'xx' if not valid else None,linewidth=.8)
        text=f'{value:.3f} {unit}'
        if normalized:text+=f'\n{height:.2f}x'
        ax.annotate(text,(i,height),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',fontsize=9)
    ax.set_xticks(range(5),LABELS,fontsize=9);ax.set_xlim(-.6,4.6)
    ax.set_ylabel(title if normalized else f'{metric} ({unit}; normalization baseline missing)')
    top=max([1.0]+[(row.get(metric) or 0)/(base if normalized else 1) for row in rows.values()])
    ax.set_ylim(0,top*1.32)
    if normalized:ax.axhline(1,color='#888',ls='--',lw=.8)
    ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)


def write_session_charts(root,model,app,rows):
    folder=root/'sessions'/f'{model}_{app}'
    payload=json.dumps(rows,sort_keys=True,ensure_ascii=False)
    generator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fingerprint=hashlib.sha256((payload+generator).encode('utf-8')).hexdigest()
    stamp=folder/'manifest.json'
    if stamp.exists() and json.loads(stamp.read_text(encoding='utf-8')).get('fingerprint')==fingerprint:
        return folder
    folder.mkdir(parents=True,exist_ok=True)
    title=f'S25 {model.upper()} / {APP_NAMES[APPS.index(app)].replace(chr(10), " ")} / LLM APK'
    note='No LLM hidden as baseline. /// GPU cap; xx other invalidity. Raw values retained. One attempt per condition; no statistical speedup claim.'
    combined,axes=plt.subplots(3,1,figsize=(10,12))
    for ax,(metric,baseline,label,unit),filename in zip(axes,SPECS,SESSION_FILES):
        draw_session_metric(ax,rows,metric,baseline,label,unit)
        fig,single=plt.subplots(figsize=(10,4.8))
        draw_session_metric(single,rows,metric,baseline,label,unit)
        single.set_title(title)
        fig.text(.02,.02,note,fontsize=7)
        fig.tight_layout(rect=(0,.07,1,1));fig.savefig(folder/filename,dpi=150);plt.close(fig)
    combined.suptitle(title,fontsize=14)
    combined.text(.02,.015,note,fontsize=7)
    combined.tight_layout(rect=(0,.035,1,.965));combined.savefig(folder/'three_metrics.png',dpi=150);plt.close(combined)
    (folder/'data.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=[f'# {title}','',
        'App latency, LLM round latency and LLM read bandwidth at the end of this session. '
        'No flash, Default, Priority (IDLE), Sequential and Ours are displayed; No LLM supplies the hidden app-latency baseline.',
        '', '![Three metrics](three_metrics.png)','',
        *[f'- [{filename}]({filename})' for filename in SESSION_FILES],'',
        '| Condition | App ms | LLM round ms | LLM read GB/s | GPU cap drop % | Captured | Error |',
        '|---|---:|---:|---:|---:|---|---|']
    for mode in ['none',*MODES]:
        row=rows.get(mode,{})
        def fmt(value):return 'missing' if value is None else f'{value:.3f}' if isinstance(value,float) else str(value).replace('|','/')
        lines.append('| '+' | '.join(map(fmt,[mode,*[row.get(k) for k in ['latency_ms','llm_round_ms','llm_read_GBs','gpu_cap_drop_percent','captured','error']]]))+' |')
    if app=='stk_track':lines+=['','STK track measures tap to first race-scene frame. Intro/countdown excluded. Native frame-gap evidence is in the raw trial folder.']
    lines+=['','LLM round/read statistics use the recorded controller decode window. Source paths are preserved in `data.json`.']
    (folder/'SESSION.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    stamp.write_text(json.dumps(dict(model=model,app=app,fingerprint=fingerprint,generator_sha256=generator,
        generated_at=datetime.datetime.now().astimezone().isoformat(),files=SESSION_FILES+['three_metrics.png','data.json','SESSION.md']),indent=2)+'\n',encoding='utf-8')
    return folder


def main(root):
    root=root.resolve();rows=json.loads((root/'results.json').read_text(encoding='utf-8-sig'))
    data={(x['model'],x['app'],x['mode']):x for x in rows}
    for model in ['4b','8b']:
        fig,axes=plt.subplots(3,1,figsize=(17,12.5))
        for ax,(metric,baseline,title,unit) in zip(axes,SPECS):
            top=[1.0]
            for app_index,app in enumerate(APPS):
                base=data.get((model,app,baseline),{}).get(metric)
                for i,mode in enumerate(MODES):
                    row=data.get((model,app,mode),{});value=row.get(metric)
                    x=app_index+(i-2)*.15
                    if value is None or not base:
                        if row:ax.text(x,.025,'FAIL',ha='center',va='bottom',rotation=90,fontsize=6)
                        continue
                    ratio=value/base;top.append(ratio)
                    capped=row.get('gpu_cap_observed',False);valid=row.get('strict_valid',False)
                    ax.bar(x,ratio,width=.145,color=COLORS[i],edgecolor='#762d2d' if not valid else 'white',
                           linewidth=.7,hatch='///' if capped else 'xx' if not valid else None)
                    ax.annotate(f'{value:.2f}'+(' GB/s' if unit=='GB/s' else ''),(x,ratio),
                                xytext=(0,3),textcoords='offset points',ha='center',rotation=90,fontsize=6)
            ax.set_ylim(0,max(top)*1.4);ax.set_xlim(-.6,len(APPS)-.4)
            ax.set_xticks(range(len(APPS)),APP_NAMES,fontsize=8)
            ax.set_ylabel(title,fontsize=10);ax.axhline(1,color='#888',ls='--',lw=.8)
            ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            fig_metric,ax_metric=plt.subplots(figsize=(17,4.5))
            # A standalone copy makes each of the three metrics easy to open.
            for bar in ax.patches:
                ax_metric.bar(bar.get_x()+bar.get_width()/2,bar.get_height(),width=bar.get_width(),
                              color=bar.get_facecolor(),edgecolor=bar.get_edgecolor(),hatch=bar.get_hatch(),linewidth=.7)
            ax_metric.set(xlim=ax.get_xlim(),ylim=ax.get_ylim(),ylabel=title)
            ax_metric.set_xticks(range(len(APPS)),APP_NAMES,fontsize=8)
            ax_metric.axhline(1,color='#888',ls='--',lw=.8);ax_metric.grid(axis='y',alpha=.2);ax_metric.set_axisbelow(True)
            ax_metric.set_title(f'S25 / {model.upper()} / background LLM APK: {title}')
            ax_metric.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(COLORS,LABELS)],ncol=5,fontsize=8)
            fig_metric.text(.01,.015,'Latest complete APK sample per existing cell + one new attempt per missing cell. No shell-LLM data. Hatched = GPU cap / other invalidity.\n'
                'No LLM hidden as baseline; bandwidth is the native timeline estimate. These coverage bars do not establish statistically stable gains.',fontsize=8)
            fig_metric.tight_layout(rect=(0,.08,1,1));fig_metric.savefig(root/f'{model}_{metric}.png',dpi=150);plt.close(fig_metric)
        fig.suptitle(f'S25 / {model.upper()} / LLM APK + background FGS / adj=200 / blkio low',fontsize=15)
        fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(COLORS,LABELS)]+
            [Patch(facecolor='white',edgecolor='#762d2d',hatch='///',label='GPU cap observed')],
            loc='upper center',bbox_to_anchor=(.5,.965),ncol=6,fontsize=9)
        fig.text(.015,.012,'One new measured attempt per missing condition; selected existing samples are APK/adj200 only. Mixed sessions and n=1: descriptive coverage, not stable speedups.\n'
            'IDLE only in Priority; every background LLM uses /low. Bandwidth = timeline estimate; No flash = 0 streaming by design. Missing values are never filled with zero.',fontsize=8)
        fig.tight_layout(rect=(0,.05,1,.94));fig.savefig(root/f'{model}_apk_overview.png',dpi=170);plt.close(fig)
    plan=json.loads((root/'plan.json').read_text(encoding='utf-8-sig'))
    new=json.loads((root/'new_results.json').read_text(encoding='utf-8-sig'))
    session_links=[]
    for model,app in completed_sessions(plan,new):
        folder=write_session_charts(root,model,app,{mode:data.get((model,app,mode),{}) for mode in ['none',*MODES]})
        session_links.append(f'- [{model.upper()} {app}: three session metrics]({folder.relative_to(root).as_posix()}/SESSION.md)')
    lines=['# S25 APK missing-data suite / 2026-11-10','',
        f"Planned cells: {plan['total_cells']}; existing APK cells: {plan['existing_apk_cells']}; new attempts recorded: {len(new)} / {len(plan['jobs'])}.",'',
        'LLM is the pinned APK for both 4B and 8B. No shell-LLM results are imported. Whisper target remains a native CPU model-load probe (base).',
        'Every new attempt reboots the phone and waits 120 seconds after boot completion. FGS/adj=200/all-thread low gates precede app action. '
        'GPU die, Skin, caps and cooling states are recorded continuously; both monitor and supplemental sensor logs are audited.',
        'No automatic GPU-cap retries. Capped raw values remain visible with hatching; allocation/launch failures remain missing with their actual reason.',
        'STK track is Start Race tap to the first native recorded race-scene frame, excluding camera intro and countdown. '
        'Old timer-derived STK track values are excluded. Native frame gaps and first/previous/next scene evidence are saved for review. '
        'LLM round/read statistics retain the controller decode window (including the recording observation), not just the track-loading interval.',
        'The figures are one-run coverage data, not proof of speedups. Latest existing APK rows may come from different sessions; original replication runs remain unchanged.','',
        '![4B three metrics](4b_apk_overview.png)','','![8B three metrics](8b_apk_overview.png)','',
        'Completed sessions (three separate charts and a combined preview):','',*session_links,'',
        '| Model | App | Condition | App ms | LLM round ms | LLM read GB/s | Data captured | Strict valid | GPU cap drop % | GPU peak C | Skin peak C | Error |',
        '|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---|']
    def fmt(x):return 'missing' if x is None else f'{x:.3f}' if isinstance(x,float) else str(x).replace('|','/')
    for model in ['4b','8b']:
        for app in APPS:
            for mode in ['none',*MODES]:
                row=data.get((model,app,mode),{})
                lines.append('| '+' | '.join(map(fmt,[model,app,mode,*[row.get(k) for k in ['latency_ms','llm_round_ms','llm_read_GBs','captured','strict_valid','gpu_cap_drop_percent','gpu_peak_C','skin_peak_C','error']]]))+' |')
    lines+=['','Raw case folders are under `trials/<model>_<app>/`. `summary.csv` includes source paths and all three metrics. '
        '`gpu_thermal_observer.csv` spans the whole campaign; pair both wall and monotonic timestamps when isolating a rebooted trial.']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(rows=len(rows),new=len(new),report=str(root/'RESULTS.md'))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);main(parser.parse_args().root)
