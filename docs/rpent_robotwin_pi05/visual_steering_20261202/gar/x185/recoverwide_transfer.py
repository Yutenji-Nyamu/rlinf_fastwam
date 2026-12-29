"""What is lost by replaying encoded EE targets instead of the original commands?
All branches are CPU joint servo counterfactuals, never native EE planner scores.
"""
import os,sys,fcntl,subprocess,traceback,contextlib,time
from pathlib import Path
import numpy as np
from recoverwide import D,pack,read,save,digest,load
COLUMNS=[0,1,2,3,4,5,7,8,9,10,11,12]
FINGERS=[6,13]
def precise(arms,initial,route):
    # Same six axes as arm183.project, small final correction to isolate servo tolerance.
    # Use only the previous solution and the decoded EE goal, never the known answer.
    import arm183
    prev=initial.reshape(2,7).copy().astype(float)
    cmd=[];stat=[]
    for dual in route:
        for side,(arm,tgt)in enumerate(zip(arms,dual)):
            goal=arm183.matrix(tgt[3:7]);p=tgt[:3]
            q,_,_=arm.ik(p,goal,prev[side,:6],0.)
            for j in range(5):
                pos,R,J=arm.compute(q,0.)
                d=np.r_[p-pos,arm183.angular(goal@R.T)]
                if abs(d).max()<1e-8:break
                dq=np.linalg.solve(J.T@J+1e-10*np.eye(6),J.T@d)
                nxt=np.clip(q+dq/max(1.,max(abs(dq))/.05),arm.lo,arm.hi)
                if np.array_equal(nxt,q):break
                q=nxt
            pos,R,_=arm.compute(q,0.)
            stat.append((np.linalg.norm(p-pos),np.linalg.norm(arm183.angular(goal@R.T))))
            prev[side,:6]=q;prev[side,6]=np.clip(tgt[-1],0.,1.)
        cmd.append(prev.flatten())
    return np.stack(cmd),np.array(stat)
def one(r,arms,fk,encode):
    from xpolicy import decode
    k=r['key'];t=r['t'];s=r['seed'];cut=r['cut']
    f=D/'candidate'/(k+'.npz')
    plan=D/'candidate'/(k+'-plans.npz')
    if not f.exists():f=D/'frames'/k/'execution.npz';plan=f.parent/'plans.npz'
    b=load(f);ee=b['ee'];a=b['act'];q=b['q']
    assert digest(a)==r['control'] and len(a)==r['n']
    paths=load(plan)if len(ee)else {}
    row=pack.sim.bank(t)['by_seed'][str(s)]
    assert row['text']==r['text'] and row['episode_info']==r['params']
    target=encode(fk.ee(q[cut+1:]));goals=decode(target).reshape(-1,2,8)
    orig=a[cut:];registered=q[cut+1:].astype(float)
    z,dev=precise(arms,q[cut],goals)
    record=dict(t=t,seed=s,key=k,cut=cut,n=r['n'],control=r['control'],encoded=digest(target),
        origin=r['prefix_type'],max_ee_mm=float(dev[:,0].max()*1000),max_angle_rad=float(dev[:,1].max()),
        q_vs_cmd_rad=float(abs(orig[:,COLUMNS]-registered[:,COLUMNS]).max()),
        q_vs_ik_rad=float(abs(z[:,COLUMNS]-registered[:,COLUMNS]).max()),
        q_vs_cmd_grip=float(abs(orig[:,FINGERS]-registered[:,FINGERS]).max()))
    memo={digest(orig):dict(n=r['n'],ok=True,stable=True,prefix_error=0.,control=digest(orig),reference=True)}
    def run(u):
        h=digest(u)
        if h in memo:return memo[h]
        before=a[len(ee):cut]
        x,rec=pack.replay(t,s,row,ee,np.vstack([before,u]),paths,strict=False)
        assert rec['n']>cut
        drift=max(float(abs(b[tag][:cut+1]-x[tag][:cut+1]).max())for tag in ('q','w','robot'))
        assert drift<1e-5
        rec.update(control=h,prefix_error=drift)
        memo[h]=rec
        return rec
    record['registered']=run(registered)
    r2=registered.copy();r2[:,FINGERS]=z[:,FINGERS]
    record['registered_binary']=run(r2)
    record['precise_binary']=run(z)
    z[:,FINGERS]=registered[:,FINGERS]
    record['precise']=run(z)
    save(D/'transfer'/(k+'.json'),record)
    return record
def worker():
    import arm183,xdata
    from recoverwide_check import encoder
    os.nice(16);pack.init()
    arms=arm183.load(xdata.KIN);fk=xdata.FK();encode=encoder()
    items=read(D/'frozen.json')['items']
    while not (D/'transfer.stop').exists():
        with (D/'transfer.next').open('r+')as f:
            fcntl.flock(f,fcntl.LOCK_EX);j=int(f.read())
            if j>=len(items):return
            f.seek(0);f.write(str(j+1));f.truncate();f.flush()
        r=items[j];k=r['key']
        if (D/'transfer'/(k+'.json')).exists():continue
        try:
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):doc=one(r,arms,fk,encode)
            print('transfer',k,*[doc[x]['ok']and doc[x]['stable'] for x in ('registered','registered_binary','precise_binary','precise')],flush=True)
        except Exception:
            print('error',k,flush=True);traceback.print_exc()
def main(n=6):
    from cpu import AP,B,cfg
    assert cfg['CUDA_VISIBLE_DEVICES']==''and cfg['VK_DRIVER_FILES']=='/dev/null'
    with (D/'transfer.lock').open('a+')as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (D/'transfer').mkdir(exist_ok=True);(D/'transfer.next').write_text('0')
        procs=[]
        for i in range(n):
            with (D/f'transfer-{i}.log').open('ab')as stream:
                procs.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),'worker'],cwd=B/'rpent',
                        env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                        stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
        print('workers',[p.pid for p in procs],flush=True)
        print('exited',[p.wait()for p in procs],flush=True)
        out=[read(D/'transfer'/(r['key']+'.json'))for r in read(D/'frozen.json')['items']]
        assert len(out)==124
        save(D/'transfer.json',dict(items=out))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker();os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
