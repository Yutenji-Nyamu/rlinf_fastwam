"""At unchanged control interfaces, distinguish substep truncation from residual controller drift."""
from pathlib import Path
import os,sys,contextlib,subprocess,fcntl,traceback
import numpy as np
from recoverwide import H,D,pack,load,read,save,digest
from recoverwide_action import aligned

def check(r,arms,fk,encode):
    from xpolicy import decode
    import arm183
    k=r['key'];cut=r['cut'];n=r['n'];t=r['t'];s=r['seed']
    src=D/'candidate'/(k+'.npz');paths=D/'candidate'/(k+'-plans.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz';paths=src.parent/'plans.npz'
    data=load(src);ee=data['ee'];plans=load(paths)if len(ee)else {}
    a,q=data['act'],data['q']
    cmd=a[cut:];reg=q[cut+1:].astype(float)
    assert digest(a)==r['control']and digest(cmd)==r['suffix']and cmd.shape==reg.shape
    row=pack.sim.bank(t)['by_seed'][str(s)];assert row['text']==r['text']and row['episode_info']==r['params']
    issued=read(D/'issued'/(k+'.json'))
    post=read(D/'transfer'/(k+'.json'))['registered']
    assert issued['control']==r['control']and post['control']==digest(reg)
    cache={r['suffix']:dict(ok=True,stable=True,n=n,control=r['suffix'],prefix_error=0.,reference=True),
           post['control']:post}
    def replay(v):
        h=digest(v)
        if h in cache:return cache[h]
        z,rec=pack.replay(t,s,row,ee,np.vstack([a[len(ee):cut],v]),plans,strict=False)
        assert rec['n']>cut
        err=max(float(np.max(abs(z[b][:cut+1]-data[b][:cut+1])))for b in ('robot','w','q'))
        assert err<1e-5
        rec.update(prefix_error=err,control=h);cache[h]=rec
        return rec
    swapped=reg.copy();swapped[-1]=cmd[-1]
    back=cmd.copy();back[-1]=reg[-1]
    result=dict(t=t,seed=s,key=k,cut=cut,n=n,source=r['prefix_type'],control=r['control'],cmd=r['suffix'],registered=post,
                last_issued=replay(swapped),last_registered=replay(back))
    result['issued_hold']=None
    if not issued['binary']['ok']:
        _,target=aligned(r,data,fk,encode)
        ctrl,_=arm183.project(arms,q[cut].astype(float),decode(target).reshape(-1,2,8),pad=0.)
        assert digest(ctrl)==issued['binary']['control']
        result['issued_hold']=replay(np.vstack([ctrl,np.tile(ctrl[-1],(12,1))]))
    save(D/'origin'/(k+'.json'),result)
def worker(rank,workers):
    import arm183,xdata
    from recoverwide_check import encoder
    os.nice(18);pack.init();fk=xdata.FK();arms=arm183.load(xdata.KIN);encode=encoder()
    for r in read(D/'frozen.json')['items'][rank::workers]:
        if (D/'origin.stop').exists():return
        k=r['key']
        if (D/'origin'/(k+'.json')).exists():continue
        try:
            with open(os.devnull,'w')as stream,contextlib.redirect_stdout(stream):check(r,arms,fk,encode)
            print('origin',k,flush=True)
        except Exception:
            print('error',k,flush=True);traceback.print_exc()
def main(n=6):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES'] and cfg['VK_DRIVER_FILES']=='/dev/null'
    with (D/'origin.lock').open('a+')as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert len(read(D/'issued.json')['items'])==124
        (D/'origin').mkdir(exist_ok=True)
        ps=[]
        for i in range(n):
            with (D/f'origin-{i}.log').open('ab')as stream:
                ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),str(i),str(n)],cwd=B/'rpent',
                    env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
        print('workers',[p.pid for p in ps],flush=True)
        print('exit',[p.wait()for p in ps],flush=True)
        items=[read(D/'origin'/(r['key']+'.json'))for r in read(D/'frozen.json')['items']]
        assert len(items)==124
        save(D/'origin.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
