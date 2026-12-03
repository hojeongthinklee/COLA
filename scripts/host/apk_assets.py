"""Copies the models, the transformed-weight cache and the prompt into the LLM app's files directory (once; verified by hash)."""
import argparse
import datetime
import shlex
import sys
import uuid
from pathlib import Path

import run_apps as runner
from env import PACKAGE, config
from protocol import save


def model_assets(cfg,model):
    m=cfg['models'][model]
    cache='files/'+cfg['app_cache_dir'][model]
    result=[]
    for source in [m['target'],m['draft']]:
        path=Path(source);result.append((str(path.parent).replace('\\','/'),path.name,'files'))
    result.append((cfg['cache'][model],cfg['cache_file'],cache))
    prompt=Path(cfg['prompt']);result.append((str(prompt.parent).replace('\\','/'),prompt.name,'files'))
    return result


def ensure(p,cfg,models,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for model in models:
        for directory,name,dest in model_assets(cfg,model):
            runner.status(out,'checking_asset',model=model,file=name)
            p.sh('run-as',PACKAGE,'mkdir','-p',dest)
            source=directory+'/'+name;target=dest+'/'+name
            expected=p.sh('sha256sum',source,timeout=300).split()[0]
            exists=p.sh('run-as',PACKAGE,'test','-f',target,check=False,binary=True).returncode==0
            actual=p.sh('run-as',PACKAGE,'sha256sum',target,timeout=300).split()[0] if exists else None
            if actual!=expected:
                runner.status(out,'copying_asset',model=model,file=name,destination=target)
                command=shlex.join(['tar','-chf','-','-C',directory,name])+' | '+shlex.join(['run-as',PACKAGE,'tar','-xf','-','-C',dest])
                p.script(command,timeout=900)
                actual=p.sh('run-as',PACKAGE,'sha256sum',target,timeout=300).split()[0]
            if actual!=expected:raise RuntimeError('APK asset hash mismatch: '+target)
            rows.append(dict(model=model,source=source,target=target,sha256=actual))
            save(out/'assets.json',rows)
    runner.status(out,'finished',assets=len(rows))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=['4b','8b'],default=['4b','8b'])
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();cfg=config();p=runner.Phone(cfg['serial'])
    runner.ensure_idle(p,cfg)
    lock=cfg['cola_dir']+'/campaign.lock'
    runner.refuse_if_busy(p,cfg,PACKAGE)
    p.sh('mkdir',lock);owner=uuid.uuid4().hex
    p.script('printf %s '+shlex.quote(owner)+' > '+shlex.quote(lock+'/owner'))
    try:ensure(p,cfg,args.models,args.out)
    except BaseException as e:
        runner.status(args.out,'failed',error=str(e));raise
    finally:
        if p.cat(lock+'/owner').strip()==owner:p.sh('rm',lock+'/owner');p.sh('rmdir',lock)
