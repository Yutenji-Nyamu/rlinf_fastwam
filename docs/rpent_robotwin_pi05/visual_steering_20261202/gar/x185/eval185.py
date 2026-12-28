"""Exclusive two-card X-GAR terminal evaluation. No effects on 182 checkpoint paths."""
import argparse, fcntl, hashlib, json, os, subprocess, sys, tempfile, time
from pathlib import Path
from evalprep import stage,X,A,R,G,E,M,D
H=G/'handoff182'
OUT=H/'x185'
B=G.parents[2]
sys.path[:0]=list(map(str,[A,M,B/'ops']))
import eval182 as w
from run152 import PY
from size_official_cohort import save,read
XPY=Path.home()/'venvs/fastwam-7faa-py310-cu128/bin/python'
def model_env(card):
    env={k:v for k,v in os.environ.items() if k not in ('LD_PRELOAD','RLINF_OPENDW_GPU_SCOPE_MANIFEST','VK_DRIVER_FILES','VK_ICD_FILENAMES','PYTHONHOME')}
    env.update(CUDA_VISIBLE_DEVICES=str(card),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
               PYTHONPATH=os.pathsep.join(map(str,[Path.home()/'gar183/xt',R/'src/xvla',X,A])))
    return env

def parallel(ckpt,rev,folder,card,entry,log):
    cfg=model_env(card)
    cfg['X185_SOCKET']=os.environ['X185_SOCKET']
    with log.open('ab') as stream:
        cmd=[XPY,'-Bu',X/entry,ckpt]
        if card=='':cmd.append(folder)
        return subprocess.Popen(cmd+[rev],env=cfg,cwd=X,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)

def evaluate(ckpt,root,rev):
    stage()
    assert (G/'eval182ext/eval142clock.npz').is_file() and (OUT/'kinematics.npz').is_file()
    assert set(read(A/'branch-pass.json')['allow'])=={1,2,3,4}
    pool=w.Resident()
    folder=root/'scores'
    primary=folder/'reactive'
    plain=folder/'autonomous'
    for p in (primary,plain):p.mkdir(parents=True,exist_ok=True)
    raw_launch=w.launch
    def launch(client,cmd,cfg,log):
        assert client and cmd[2].name=='rollout182.py'
        cmd[2]=D/'evalworker.py'
        cfg['X185_SOCKET']=os.environ['X185_SOCKET']
        cfg['SOLVER_CACHE_VERIFIED']=str(M.parents[2]/'solver-cache-verified.json')
        cfg['PYTHONPATH']+=os.pathsep+str(M/'multi181')
        return raw_launch(client,cmd,cfg,log)
    def note(out,stage,**fields):
        progress=dict(time=time.time(),stage=stage,pid=os.getpid(),**fields)
        save(root/'current.json',progress)
        print(time.strftime('%H:%M:%S'),stage,fields,flush=True)
    w.launch=launch
    w.note=note
    follow=root/'follow'
    follow.mkdir(exist_ok=True)
    receipt=follow/'done.json'
    proc=None
    panel=H/'mid182/panel.json'
    current=read(panel) if panel.is_file() else {}
    rows=[]
    try:
        if not receipt.exists():
            proc=parallel(ckpt,rev,follow,'','evalfollow.py',follow/'activity.log')
        if not (folder/'done.json').is_file():
            start=time.monotonic()
            for c in (5,6):
                pool[c]=parallel(ckpt,rev,None,c,'infer185.py',root/f'service{c}.log')
            while not all((Path(os.environ['X185_SOCKET'])/str(c)).is_socket() for c in (5,6)):
                if any(p.poll() is not None for p in pool.values()) or time.monotonic()-start>480:
                    raise RuntimeError('X-GAR server failed, see service logs')
                time.sleep(1)
            save(root/'servers.json',dict(load_seconds=time.monotonic()-start,rev=rev,physical=[5,6],width=12))
            cap=root/'lanes.json'
            def run(t,size,lanes):
                return w.group(primary,t,[5,6,7,8],pool,lanes,rev,size,
                               extras=[(plain,rev,[5])],same_model=True,
                               history=current.get(w.TASKS[t],{}).get('reactive',{}))
            if not cap.is_file():
                # EE calls instantiate a CUDA trajectory solver even for the
                # CPU preview path. Use real paired episodes for the capacity test.
                free=[int(r[1]) for r in w.base.resources()['gpu']]
                previous=0
                growth=[]
                size=0
                for probes in (4,12,24):
                    if previous and max(p+(probes-previous)//2*g for p,g in zip(peak,growth))>=77500:break
                    size+=probes
                    reports=run(0,size,probes)
                    peak=reports[0]['peak_mib']
                    growth=[max(1,(p-base)//(probes//2)) for p,base in zip(peak,free)]
                    previous=probes
                    print('EE measured',probes,peak,growth,flush=True)
                lanes=previous
                if lanes<24:
                    while lanes<24 and max(p+((lanes+2-previous)//2)*g for p,g in zip(peak,growth))<77500:
                        lanes+=2
                save(cap,dict(lanes=lanes,measured=previous,base=free,post_mib=peak,mib_per_worker=growth))
            lanes=read(cap)['lanes']
            for t in range(5):
                reports=run(t,192,lanes)
                bank=read(M/'multi181/tasks'/w.TASKS[t]/'bank.json')
                for mode,folder0,chs in [('reactive',primary,[5,6,7,8]),('autonomous',plain,[5])]:
                    for ch in chs:
                        rr=[read(folder0/str(t)/str(ch)/str(s)/'result.json') for s in bank['seeds']]
                        assert len(rr)==192 and all(r['space']=='ee' and r['reactive']==(mode=='reactive') for r in rr)
                        rows.append(dict(task=t,mode=mode,ch=ch,n=len(rr),success=sum(r['success'] for r in rr),
                                 stable=sum(r['success'] and r['stable'] for r in rr)))
                save(folder/'scores.json',rows)
            n=sum(r['n'] for r in rows)
            assert n==4800
            save(folder/'done.json',dict(revision=rev,rollouts=n))
    finally:
        pool.release()
        for p in pool.values():w.end(p)
        if proc is not None and not (folder/'done.json').exists():w.end(proc)
    if proc is not None and proc.wait()!=0:raise RuntimeError('see follow/activity.log')
    scores,report=read(folder/'done.json'),read(receipt)
    assert scores['revision']==report['revision']==rev and scores['rollouts']==4800
    assert report['groups']==778 and report['outputs']==3215
    save(root/'done.json',dict(revision=rev,time=time.time(),rollouts=4800,groups=778,outputs=3215))
    print('X-GAR complete',root,flush=True)

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--ckpt',type=Path,default=OUT/'run/step-060000.pt')
    cli.add_argument('--prepare-only',action='store_true')
    args=cli.parse_args()
    if args.prepare_only:
        print(stage(),PY,XPY)
        return
    ckpt=args.ckpt
    root=OUT/'eval'/ckpt.stem
    h=hashlib.sha256()
    with ckpt.open('rb')as f:
        for b in iter(lambda:f.read(2**24),b''):h.update(b)
    rev=h.hexdigest()
    with (w.Q.parent/'owner.lock').open('a+')as lease:
        fcntl.flock(lease,fcntl.LOCK_NB|fcntl.LOCK_EX)
        assert read(w.Q)['stage']=='gar182_x185_eval'
        assert (w.D/'pause').exists() and not (A/'hold.eval').exists()
        if (root/'done.json').exists():
            assert read(root/'done.json')['revision']==rev
            return
        root.mkdir(parents=True,exist_ok=True)
        w.idle()
        with tempfile.TemporaryDirectory(dir='/tmp',prefix='x185-')as spot:
            os.environ['X185_SOCKET']=spot
            evaluate(ckpt,root,rev)

if __name__=='__main__':main()
