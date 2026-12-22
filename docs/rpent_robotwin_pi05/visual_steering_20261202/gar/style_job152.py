"""Style-first service inside the original queue lock. Preserve both A and B after the matrix."""
from pathlib import Path
import os,json,time,sys,subprocess,statistics as stats,traceback,hashlib
from run152 import stage,M,G,W,PY,B,ENV,OPS,JOBS,env,save,read,candidates,free_mib
D=G/'train152'
J=JOBS/'gar152-one'
def run(mode):
    while min(free_mib(10))<61000:time.sleep(2)
    stage(mode,setting=read(M/'speed152.json'),target={'run':50000,'probe':12}.get(mode,0),directory=str(J))
    child=env(D)
    if mode=='check':child['CUDA_VISIBLE_DEVICES']=''
    subprocess.run([PY,'-Bu',D/'train142.py',mode],cwd=B,env=child,check=True)
def measurement(opt):
    save(M/'speed152.json',opt)
    run('probe')
    p=read(D/'passed143.json')
    loc=Path(p['job'])
    hashes=[read(loc/f'hash-{j}.json')for j in range(2)]
    assert all(set(x)=={'w2','w3','w12','g2','g3'}for x in hashes)
    for k in hashes[0]:assert sum(h[k][0] for h in hashes)==693436448,k
    a,b=p['rows']
    times=[max(t,s)for t,s in zip(a['step_seconds'],b['step_seconds'])]
    assert min(a['cache']['warm_batches'],b['cache']['warm_batches'])>=10
    return dict(option=opt,times=times,median=stats.median(times[4:11]),hashes=hashes,
        losses=[r['loss']for r in (a,b)],allocated=max(a['allocated'],b['allocated']),
        reserved=max(a['reserved'],b['reserved']),warm=[x['cache']['warm_batches'] for x in (a,b)])
def profile():
    ref=measurement('original')
    ref['equal']=True
    rows=[ref]
    save(M/'measure152.json',rows)
    for option in ['gather','q250']:
        try:
            r=measurement(option)
            r['equal']=all(r[k]==ref[k]for k in ('hashes','losses'))
            print('probe',option,r['median'],r['equal'],flush=True)
        except Exception:
            r=dict(option=option,equal=False,error=traceback.format_exc()[-800:])
        rows.append(r);save(M/'measure152.json',rows)
    winner=min((r for r in rows if r['equal']),key=lambda x:x['median'])
    choice=winner['option'] if winner['median']<ref['median']*.985 else 'original'
    save(M/'speed152.json',choice)
    print('selected',choice,flush=True)
def once():
    from pack152 import pack
    import style_build152
    pack();style_build152.stage()
    assert not J.exists()
    if not (W/'profiled.json').exists():
        save(M/'speed152.json','original')
        run('check')
        profile()
        save(W/'profiled.json',dict(speed=read(M/'speed152.json'),time=time.time()))
    if not (W/'smoke.json').exists():
        while min(free_mib(10))<61000:time.sleep(2)
        stage('smoke',weights=48000,scenes=2,groups=4)
        subprocess.run([PY,'-Bu',M/'style_eval152.py','smoke'],env=ENV,cwd=B,check=True)
        save(W/'smoke.json',dict(time=time.time(),groups=4,scenes=2))
    # One deterministic pass to populate *only* frozen rows; discard this scratch optimizer and learned weights.
    run('fill')
    run('run')
    paths=candidates(J)
    stage('eval',steps=[int(p.name[12:])for p in paths],episodes=192,groups=19)
    subprocess.run([PY,'-Bu',M/'style_eval152.py','run',*paths],cwd=B,env=ENV,check=True)
    assert read(G/'style-selection152/overall.json')['episodes']==19*192

def start():
    import importlib
    while True:
        try:
            return sys.modules[__name__].once()
        except Exception:
            if J.exists():raise
            stamp=time.time()
            save(W/'fix.json',dict(time=stamp,error=traceback.format_exc()[-1200:]))
            traceback.print_exc()
            for _ in range(180):
                retry=W/'retry152.json'
                if retry.is_file() and retry.stat().st_mtime>stamp:break
                time.sleep(5)
            else:raise
            for name in ('pack152','style_build152',__name__):
                if name in sys.modules:importlib.reload(sys.modules[name])
