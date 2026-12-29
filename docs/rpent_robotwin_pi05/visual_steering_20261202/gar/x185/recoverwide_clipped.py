"""Confirm normalized X gripper labels by reissuing them with unchanged 12-axis targets."""
import os,sys,contextlib,subprocess,traceback,fcntl
import numpy as np
from pathlib import Path
from recoverwide import H,D,pack,read,save,digest,load
from recoverwide_action import aligned
F=[6,13]

def one(r,fk,encode):
    k=r['key'];t=r['t'];s=r['seed'];n=r['n'];cut=r['cut']
    src=D/'candidate'/(k+'.npz');path=D/'candidate'/(k+'-plans.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz';path=src.parent/'plans.npz'
    buf=load(src);a=buf['act'];ee=buf['ee']
    assert digest(a)==r['control']and digest(a[cut:])==r['suffix']
    plans=load(path)if len(ee)else {}
    row=pack.sim.bank(t)['by_seed'][str(s)]
    assert row['text']==r['text']and row['episode_info']==r['params']
    state,target=aligned(r,buf,fk,encode,'issued')
    reg=read(D/'issued'/(k+'.json'))
    assert digest(target)==reg['encoded'] and digest(state)==reg['observed']
    work=a[cut:].copy();before=a[len(ee):cut];original=work[:,F]
    clipped=np.clip(original,0.,1.)
    work[:,F]=clipped
    assert np.array_equal(encode(fk.ee(work)),target)
    dev=np.abs(original-clipped)
    result=dict(t=t,seed=s,key=k,cut=cut,n=n,source=r['prefix_type'],control=r['control'],action_hash=reg['encoded'],
        min_open=float(original.min()),max_open=float(original.max()),outside=int((dev>0).sum()),
        gt01=int((dev>.01).sum()),gt001=int((dev>.001).sum()),max_delta=float(dev.max()))
    cache={}
    def test(arr):
        h=digest(arr)
        if h in cache:return cache[h]
        z,rec=pack.replay(t,s,row,ee,np.vstack([before,arr]),plans,strict=False)
        assert rec['n']>cut
        err=max(float(np.max(abs(z[name][:cut+1]-buf[name][:cut+1])))for name in ('robot','w','q'))
        assert err<1e-5
        j=min(n+1,len(z['w']))
        shift=np.linalg.norm(z['w'][:j,:-2]-buf['w'][:j,:-2],axis=2)
        rec.update(prefix_error=err,control=h,object_difference_mm=float(1000*shift.max()))
        cache[h]=rec
        return rec
    result['clipped']=test(work)
    # Subtracting a float32 closure label from 1 may introduce additional rounding.
    work[:,F]=1.-target[:,[9,19]]
    result['open32']=test(work)
    save(D/'clipped'/(k+'.json'),result)
def worker(rank,n):
    import xdata
    from recoverwide_check import encoder
    os.nice(17);pack.init();fk=xdata.FK();encode=encoder()
    def passed(r):
        u=read(D/'issued'/(r['key']+'.json'))['binary'];return bool(u['ok']and u['stable'])
    jobs=sorted(read(D/'frozen.json')['items'],key=passed)
    for r in jobs[rank::n]:
        if (D/'clipped.stop').exists():return
        k=r['key']
        if (D/'clipped'/(k+'.json')).exists():continue
        try:
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):one(r,fk,encode)
            print('clipped',k,flush=True)
        except Exception:
            print('error',k,flush=True);traceback.print_exc()
def main(n=5):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    with (D/'clipped.lock').open('a+')as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (D/'clipped').mkdir(exist_ok=True)
        ps=[]
        for i in range(n):
            with (D/f'clipped-{i}.log').open('ab')as stream:
                ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),str(i),str(n)],cwd=B/'rpent',
                    env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
        print('workers',[p.pid for p in ps],flush=True)
        print('exit',[p.wait()for p in ps],flush=True)
        items=[read(D/'clipped'/(r['key']+'.json'))for r in read(D/'frozen.json')['items']]
        assert len(items)==124
        save(D/'clipped.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
