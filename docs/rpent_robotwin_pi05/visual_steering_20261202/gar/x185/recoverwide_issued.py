"""Paired X target test. Keep the actual branch prefix and all observations fixed."""
import os,sys,contextlib,subprocess,traceback,fcntl
from pathlib import Path
import numpy as np
from recoverwide import H,D,pack,read,save,digest,load
from recoverwide_transfer import precise,COLUMNS,FINGERS
from recoverwide_action import aligned

def one(r,arms,fk,encode):
    import arm183
    from xpolicy import decode
    t,s,cut,n,k=r['t'],r['seed'],r['cut'],r['n'],r['key']
    src=D/'candidate'/(k+'.npz');paths=D/'candidate'/(k+'-plans.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz';paths=src.parent/'plans.npz'
    buf=load(src);ee=buf['ee'];plans=load(paths)if len(ee)else {}
    act=buf['act'];q=buf['q'];orig=act[cut:]
    before=act[len(ee):cut]
    assert digest(act)==r['control']and digest(orig)==r['suffix']
    ctr=read(D/'diagnosis'/(k+'.json'))
    state,commands=aligned(r,buf,fk,encode)
    base,registered=aligned(r,buf,fk,encode,'registered')
    assert np.array_equal(base,state) and digest(registered)==ctr['encoded']and ctr['control']==digest(act)
    assert np.array_equal(registered[:-1],state[1:])
    row=pack.sim.bank(t)['by_seed'][str(s)]
    assert row['text']==r['text'] and row['episode_info']==r['params']
    targets=decode(commands).reshape(-1,2,8)
    g=decode(registered).reshape(-1,2,8)
    report=dict(t=t,seed=s,key=k,n=n,cut=cut,control=r['control'],plain=ctr['encoded'],source=r['prefix_type'],
        encoded=digest(commands),observed=digest(state),mixed_steps=len(ee))
    # Independent per-command FK with the arm183 model. Both arms MUST refer to action index t.
    z=orig.reshape(-1,2,7)
    truth=np.array([arm183.poses(arms,line,pad=0.)for line in orig])
    for j,name in enumerate(('left','right')):
        a=z[:,j];p=targets[:,j];ref=truth[:,j];qnext=q[cut+1:,7*j:7*j+7]
        assert np.allclose(p[:,:3],ref[:,:3],atol=1e-6,rtol=0)
        assert np.max(1-np.abs((p[:,3:7]*ref[:,3:7]).sum(1)))<1e-6
        finger=1-a[:,6].clip(0,1)
        assert np.array_equal(commands[:,10*j+9],finger.astype('f4'))
        assert np.array_equal(p[:,7],1-2*(finger.astype('f4')>.7))
        qdev=np.max(abs(a[:,:6]-qnext[:,:6]),axis=1)
        delta=np.linalg.norm((p[:,:3]-g[:,j,:3])*1000,axis=1)
        drift=abs(a[:,6]-qnext[:,6])
        report[name]=dict(rows=len(a),joint_max_rad=float(qdev.max()),joint_diff=int((qdev>1e-5).sum()),
           grip_max=float(drift.max()),grip_diff=int((drift>1e-5).sum()),grip_flip=int((p[:,7]!=g[:,j,7]).sum()),
           position_max_mm=float(delta.max()),over_mm=int((delta>1).sum()),peak_step=int(cut+delta.argmax()),
           pose_error_mm=float(np.max(abs(p[:,:3]-ref[:,:3]))*1000))
    mat,errs=arm183.project(arms,q[cut].astype(float),targets,pad=0.)
    fine,dev=precise(arms,q[cut],targets)
    report.update(ik_max_mm=float(1000*errs[:,:,0].max()),fine_max_mm=float(1000*dev[:,0].max()))
    memo={r['suffix']:dict(n=n,ok=True,stable=True,prefix_error=0.,control=r['suffix'],reference=True)}
    for key in ('binary','ik_only','gripper_only'):
        val=ctr[key];memo[val['control']]=val
    def simulate(v):
        sha=digest(v)
        if sha in memo:return memo[sha]
        x,b=pack.replay(t,s,row,ee,np.vstack([before,v]),plans,strict=False)
        assert b['n']>cut
        err=max(float(np.max(np.abs(x[a][:cut+1]-buf[a][:cut+1])))for a in ('q','robot','w'))
        assert err<1e-5
        b.update(prefix_error=err,control=sha)
        memo[sha]=b
        return b
    fingers=orig.copy();fingers[:,FINGERS]=mat[:,FINGERS]
    joint=mat.copy();joint[:,FINGERS]=orig[:,FINGERS]
    report['gripper_only']=simulate(fingers)
    report['ik_only']=simulate(joint)
    report['binary']=simulate(mat)
    report['fine_binary']=simulate(fine)
    fine[:,FINGERS]=orig[:,FINGERS]
    report['fine']=simulate(fine)
    save(D/'issued'/(k+'.json'),report)
    return report

def worker():
    import arm183,xdata
    from recoverwide_check import encoder
    os.nice(13);pack.init()
    arms=arm183.load(xdata.KIN);fk=xdata.FK();encode=encoder()
    items=read(D/'frozen.json')['items']
    # Interleave all tasks from the first assignments on.
    jobs=[]
    for t in range(5):
        subset=[x for x in items if x['t']==t]
        jobs.extend((i,t,r)for i,r in enumerate(subset))
    jobs.sort()
    while not (D/'issued.stop').exists():
        with (D/'issued.next').open('r+')as f:
            fcntl.flock(f,fcntl.LOCK_EX);i=int(f.read())
            if i>=len(jobs):return
            f.seek(0);f.write(str(i+1));f.truncate();f.flush()
        r=jobs[i][-1];k=r['key']
        if (D/'issued'/(k+'.json')).exists():continue
        try:
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):doc=one(r,arms,fk,encode)
            print('issued',k,*[doc[x]['ok']and doc[x]['stable'] for x in ('binary','gripper_only','ik_only','fine_binary','fine')],flush=True)
        except Exception:
            print('error',k,flush=True);traceback.print_exc()
def main(n=10):
    from cpu import AP,B,cfg
    assert cfg['CUDA_VISIBLE_DEVICES']==''and cfg['VK_DRIVER_FILES']=='/dev/null'
    with (D/'issued.lock').open('a+')as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (D/'issued').mkdir(exist_ok=True);(D/'issued.next').write_text('0')
        ps=[]
        for i in range(n):
            with (D/f'issued-{i}.log').open('ab')as stream:
                ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),'worker'],cwd=B/'rpent',
                    env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                    stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
        print('workers',[p.pid for p in ps],flush=True)
        print('exit',[p.wait()for p in ps],flush=True)
        out=[read(D/'issued'/(r['key']+'.json'))for r in read(D/'frozen.json')['items']]
        assert len(out)==124
        save(D/'issued.json',dict(items=out))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker();os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
