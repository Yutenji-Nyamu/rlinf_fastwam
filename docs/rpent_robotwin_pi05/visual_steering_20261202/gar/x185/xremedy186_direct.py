"""Extra control arm only: frozen native X predictions played by the CPU numerical IK.
Keep a separate result for the native EE executor. A controller-only win is not a teacher win.
"""
from pathlib import Path
import os,sys,contextlib,subprocess,time,traceback
import semantic186 as sem
OUT=sem.H/'xremedy186'
DEST=OUT/'direct'
def run(ref,arms):
    t,s=ref['t'],ref['seed']
    os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    path=sem.H/'native186/scores'/str(t)/'5'/str(s)
    meta=sem.read(path/'result.json')
    bank=sim.bank(t)
    row=bank['by_seed'][str(s)]
    assert not meta['success'] and meta['space']=='ee' and meta['scenes']==bank['sha256']
    assert meta['text']==row['text'] and meta['task']==sim.tasks[t] and meta['seed']==s
    with np.load(path/'tape.npz')as f:
        st,w,u=[f[k]for k in ('states','world','commands')]
    for k,x in [('states',st),('world',w),('commands',u)]:assert sim.digest(x)==meta['hashes'][k]
    origin=np.concatenate([w,st[:,None,26:29],st[:,None,33:36]],1)
    base=sem.read(sem.H/'x186/servo'/f'{t}-{s}.json')
    key=DEST/f'{t}-{s}'
    result=dict(t=t,seed=s,stage=ref['stage'],source=sim.digest(u),trials=[])
    def finish(status):
        result['status']=status
        sem.save(key.with_suffix('.json'),result)
    if base['ok']:
        result['stable']=base['stable']
        return finish('controller_only')
    ctrl,_=arm183.project(arms,st[0,:14],u.reshape(-1,2,8),pad=0.)
    r,tr,axis=sim.replay(t,s,row,ctrl,0,origin,scan=t==4)
    result['control']=r
    assert r['error']<1e-5
    if r['ok'] or r['n']!=base['n']:
        return finish('control_changed')
    a,q,y=tr['act'],tr['q'],tr['w']
    assert len(a)==len(ctrl) and np.array_equal(a,ctrl)
    def attempt(mode,tag,cut,z):
        assert cut>0 and np.array_equal(a[:cut],z[:cut])
        rec,candidate,_=sim.replay(t,s,row,z,cut,y)
        rec.update(method=mode,teacher=tag,cut=int(cut),
                   vs_native_mm=float(abs(y[:cut+1]-origin[:cut+1]).max()*1000),
                   q_err=float(abs(candidate['q'][:cut+1]-q[:cut+1]).max()))
        result['trials'].append(rec)
        if not rec['ok'] or not rec['stable'] or rec['error']!=0 or rec['q_err']!=0:return False
        rep,twin,_=sim.replay(t,s,row,candidate['act'],cut,y)
        d=max(float(abs(twin[k]-candidate[k]).max()) for k in candidate) if rep['n']==rec['n'] else None
        rec.update(replay_ok=rep['ok'] and rep['stable'],replay_abs=d)
        if not rec['replay_ok'] or d!=0:return False
        result['sha']=sim.digest(candidate['act'])
        np.savez_compressed(key.with_suffix('.npz'),**candidate)
        return True
    if t==4 and ref['stage']=='alignment_or_hold':
        ep=sim.make(t,s,row['episode_info'])
        try:links=[sim.Arm(ep.task.robot,k)for k in ('left','right')]
        finally:sim.close(ep)
        for i,(mode,scale,k,z) in enumerate(sim.align(t,row,a,q,y,axis,links)):
            if i>=2:break
            if attempt(mode,scale,k,z):return finish('verified_direct')
    tag,folder=sem.find(t,s)
    if folder is None:return finish('no_donor')
    b,d,w2=sem.source(t,s,row,bank['sha256'],tag,folder)
    assert abs(w2[0]-origin[0]).max()<1e-5
    col=6+7*ref.get('side',0)
    def shut(q):
        i=np.flatnonzero(q[:,col]<.5)
        return int(i[0]) if len(i) else 55
    x0,x1=shut(q),shut(d)
    choices=[]
    if ref['checkpoints']:
        alarm=ref['checkpoints'][0]
        choices.append(('native_alarm_time',alarm,alarm))
    choices.extend([('preclose19',x0-19,x1-19),('preclose28',x0-28,x1-28),('approach',20,20)])
    for mode,cut,off in choices:
        if min(cut,off)<4 or off+18>=len(b) or cut+18>=len(a):continue
        weight=sim.ramp(np.arange(1,19)/18)[:,None]
        z=b[off:].astype(float).copy()
        z[:18]=(1-weight)*a[cut:cut+18]+weight*z[:18]
        if attempt(mode,tag,cut,np.vstack([a[:cut],z])):return finish('verified_direct')
    finish('no_verified_branch')
def worker(rank,count):
    global np,sim,arm183
    import numpy as np
    import rebuild as sim
    import arm183
    from sim_cpu79 import prepare_physics
    sem.np=np;sem.sim=sim
    os.nice(12)
    prepare_physics();sim.init()
    arms=arm183.load(sem.H/'x185/kinematics.npz')
    items=sem.read(OUT/'failuremap186.json')['rows']
    table={(r['t'],r['seed']):r for r in items if not r['x']}
    for t,s,_ in sem.read(OUT/'todo.json')[rank::count]:
        if (OUT/'direct.stop').exists():return
        if (DEST/f'{t}-{s}.json').exists():continue
        try:
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):run(table[t,s],arms)
            print(t,s,sem.read(DEST/f'{t}-{s}.json')['status'],flush=True)
        except Exception:traceback.print_exc()
if __name__=='__main__':
    if len(sys.argv)==1:
        from cpu import AP,B,cfg
        env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        DEST.mkdir(exist_ok=True,parents=True)
        n=14;ps=[]
        for k in range(n):
            with (OUT/f'direct-{k}.log').open('ab')as f:
                ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(k),str(n)],
                                        env=env,cwd=B/'rpent',stdin=subprocess.DEVNULL,stdout=f,stderr=f))
        sem.save(OUT/'direct.pids',[p.pid for p in ps])
        print([p.wait() for p in ps],flush=True)
    else:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
