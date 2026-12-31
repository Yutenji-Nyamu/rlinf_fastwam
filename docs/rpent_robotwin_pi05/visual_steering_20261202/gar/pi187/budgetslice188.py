"""Replay the draft that would have been carried out after three reviews at a fixed observation.
Never append commands conditioned on a different subsequent observation.
"""
from pathlib import Path
import sys,os,subprocess,json,time,contextlib,fcntl
import recover188 as job
W=Path(__file__).resolve().parent
C=job.raw.parent/'contact188-6-18'
OUT=W/'prefixes'
def blocks(key):
    d=C/key
    if not (d/'result.json').exists():return
    r=job.read(d/'result.json')
    groups={}
    for j,h in enumerate(r['history']):
        groups.setdefault(h['start'],[]).append(j)
    for u,ids in groups.items():
        if len(ids)>=4:
            assert r['history'][ids[3]]['version']==4
            yield d,r,u,ids

def worker():
    import numpy as np,xremedy186_pack as pack,semantic186 as sem,rebuild
    from unittest.mock import patch
    os.nice(12)
    start=rebuild.init
    handle=[]
    def keep():
        handle.append(start())
        return handle[0]
    with patch.object(rebuild,'init',keep):pack.init()
    for key in job.read(C/'keys.json'):
        for d,r,u,ids in blocks(key):
            dest=OUT/f'{key}-{u}.json'
            if dest.is_file():continue
            with dest.with_suffix('.lock').open('a+')as lk:
                try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if dest.is_file():continue
                t,s=r['t'],r['seed']
                v3=np.load(d/f'frame-{ids[3]:03d}.npy')
                end=np.load(d/f'applied-{ids[-1]:03d}.npy')
                with np.load(d/'executed.npz')as z:
                    a=z['commands'];st=z['states'];y=z['world']
                limit=[700,800,700,800,500][t]
                span=min(160,limit-u)
                n=min(span,len(a)-u)
                assert np.allclose(end[:n],a[u:u+n],atol=1e-5)
                same=bool(np.array_equal(v3[:n],end[:n]))
                actual=bool(r['success'] and u+n==r['steps'])
                log=dict(t=t,s=s,begin=u,n=n,attempts=len(ids),same=same,live_win=actual,episode_win=bool(r['success']),
                    last_rollback=bool(r['history'][ids[-1]]['answer'].get('original')))
                if not same:
                    row=pack.sim.bank(t)['by_seed'][str(s)]
                    act=np.concatenate([a[:u],v3[:span]]).astype(float)
                    assert np.array_equal(act[:u],a[:u])
                    with open(os.devnull,'w')as out,contextlib.redirect_stdout(out):
                        z,res=pack.replay(t,s,row,np.empty((0,16)),act,{},strict=False)
                    assert res['n']>u
                    w=np.concatenate([y,st[:,None,26:29],st[:,None,33:36]],1)
                    drift=float(np.max(np.abs(w[:u+1]-z['w'][:u+1])))
                    assert drift<1e-5,(key,u,drift)
                    def height(x):
                        return [round(float(q)*1000,1)for q in (x[u:,:,2].max(0)-x[0,:,2])]
                    log.update(drift=drift,three_win=bool(res['ok']),steps3=res['n'],height3=height(z['w'][:,:y.shape[1]]),
                        height_now=height(y[:u+n+1]))
                else:log['three_win']=actual
                job.save(dest,log)
                print(key,u,same,actual,log['three_win'],flush=True)
    os._exit(0)

if __name__=='__main__':
    if sys.argv[1]=='worker':worker()
    else:
        from cpu import AP,B,cfg
        env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        todo=sum(len(list(blocks(k)))for k in job.read(C/'keys.json'))
        print('segments after three edits',todo,flush=True)
        if sys.argv[1]=='check':sys.exit()
        assert (C/'done.json').exists() and sys.argv[1]=='replay'
        OUT.mkdir(exist_ok=True)
        workers=[subprocess.Popen([AP,'-Bu',__file__,'worker'],cwd=B/'rpent',env=env,stdin=subprocess.DEVNULL)for _ in range(4)]
        codes=[v.wait()for v in workers]
        a=[job.read(f)for f in sorted(OUT.glob('*.json'))]
        assert len(a)==todo and codes==[0]*4,(codes,todo,len(a))
        job.save(W/'slices188.json',a)
        print(len(a),sum(not r['same']for r in a),sum(r['three_win']for r in a),sum(r['live_win']for r in a),flush=True)
