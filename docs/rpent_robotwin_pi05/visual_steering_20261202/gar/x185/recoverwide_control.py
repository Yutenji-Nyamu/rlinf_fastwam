"""Independent CPU check. Compare decoded X labels with two single-factor counterfactuals."""
import os,sys,json,fcntl,subprocess,traceback,contextlib
from pathlib import Path
import numpy as np
from recoverwide import D,H,pack,read,save,digest,load
def one(r,arms,fk,encode):
    import arm183
    from xpolicy import decode
    t,s,k=r['t'],r['seed'],r['key']
    src=D/'candidate'/(k+'.npz')
    if src.is_file():
        paths=D/'candidate'/(k+'-plans.npz')
    else:
        src=D/'frames'/k/'execution.npz';paths=src.parent/'plans.npz'
    data=load(src);ee=data['ee'];plans=load(paths)if len(ee)else {}
    q=data['q'];cut=r['cut'];n=r['n'];act=data['act']
    assert digest(act)==r['control']and len(act)==n==len(q)-1
    row=pack.sim.bank(t)['by_seed'][str(s)]
    assert r['text']==row['text'] and r['params']==row['episode_info']
    target=encode(fk.ee(q[cut+1:]))
    decoded=decode(target)
    commands,res=arm183.project(arms,q[cut].astype(float),decoded.reshape(-1,2,8),pad=0.)
    conservative=commands.copy()
    conservative[:,[6,13]]=act[cut:,[6,13]]
    finger=act[cut:].copy()
    finger[:,[6,13]]=commands[:,[6,13]]
    memo={}
    def run(z,tail=0):
        if tail:z=np.vstack([z,np.tile(z[-1],(tail,1))])
        h=digest(z)
        if h in memo:return memo[h]
        u=np.vstack([act[len(ee):cut],z])
        v,rec=pack.replay(t,s,row,ee,u,plans,strict=False)
        assert rec['n']>cut
        drift=max(float(np.abs(data[name][:cut+1]-v[name][:cut+1]).max())for name in ('w','q','robot'))
        assert drift<1e-5
        rec.update(prefix_error=drift,control=h)
        memo[h]=rec
        return rec
    baseline=run(commands)
    extra=run(commands,12)if not baseline['ok']else None
    ctr=run(conservative)
    grip=run(finger)
    report=dict(t=t,seed=s,key=k,cut=cut,n=n,source=r['prefix_type'],control=r['control'],encoded=digest(target),
             binary=baseline,held=extra,ik_only=ctr,gripper_only=grip,position_mm=float(np.max(res[:,:,0])*1000),
             angle=float(np.max(res[:,:,1])),changed=int(np.count_nonzero(abs(finger[:,[6,13]]-act[cut:,[6,13]])>.01)))
    save(D/'diagnosis'/(k+'.json'),report)
    return report
def worker():
    import arm183
    import xdata as xd
    from recoverwide_check import encoder
    os.nice(13);pack.init();fk=xd.FK();encode=encoder()
    arms=arm183.load(xd.KIN)
    jobs=read(D/'frozen.json')['items']
    while not (D/'diagnosis.stop').exists():
        with (D/'diag.next').open('r+')as f:
            fcntl.flock(f,fcntl.LOCK_EX);i=int(f.read())
            if i>=len(jobs):break
            f.seek(0);f.write(str(i+1));f.truncate();f.flush()
        r=jobs[i];k=r['key']
        if (D/'diagnosis'/(k+'.json')).exists():continue
        try:
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):v=one(r,arms,fk,encode)
            print('done',k,v['binary']['ok'],v['ik_only']['ok'],v['gripper_only']['ok'],flush=True)
        except Exception:
            print('error',k,flush=True);traceback.print_exc()
def run(n=8):
    from cpu import AP,B,cfg
    assert cfg['CUDA_VISIBLE_DEVICES']==''and cfg['VK_DRIVER_FILES']=='/dev/null'
    with (D/'diag.lock').open('a+')as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (D/'diag.next').write_text('0')
        (D/'diagnosis').mkdir(exist_ok=True)
        procs=[]
        for i in range(n):
            with (D/f'control-{i}.log').open('ab')as stream:
                procs.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),'worker'],
                    env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1'),
                    cwd=B/'rpent',stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
        print('workers',[p.pid for p in procs],flush=True)
        print('exit',[p.wait()for p in procs],flush=True)
        items=[read(D/'diagnosis'/(r['key']+'.json'))for r in read(D/'frozen.json')['items']]
        assert len(items)==124
        save(D/'diagnosis.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker();os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:run()
