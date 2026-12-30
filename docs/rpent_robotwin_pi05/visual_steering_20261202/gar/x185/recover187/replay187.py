"""Collect same-scene teacher recoveries following the 185/186 CPU physical procedure."""
from cohort187 import *
import contextlib,traceback,time,subprocess,fcntl
D0=D/'candidate'
jobs=lambda:[r for r in read(D/'cohort.json')['rows']if not r['stable']]
def solve(r,arms):
    import arm183
    t,s=r['t'],r['seed'];k=key(t,s)
    dest=D0/k
    if dest.with_suffix('.json').is_file():return
    b=sim.bank(t);row=b['by_seed'][str(s)]
    x=path(t,s);meta=read(x/'result.json')
    assert meta['scenes']==b['sha256'] and meta['text']==row['text'] and meta['seed']==s
    with np.load(x/'tape.npz')as f:st,w,u=[f[v]for v in ['states','world','commands']]
    for name,h in zip(['states','world','commands'],[st,w,u]):assert digest(h)==meta['hashes'][name]
    q=st[:,:14];a=q[1:].astype(float)
    origin=np.concatenate([w,st[:,None,26:29],st[:,None,33:36]],1)
    tag,fld=sem.find(t,s)
    src=dict(key=k,t=t,seed=s,stage=r['stage'],previous=tag,original_stability_only=r['reactive'],trials=[])
    if not fld:
        alt=H/'recoverwide/frames'/f'xrecover186-{t}-{s}'
        if not (alt/'pass.json').is_file():return save(D/'trials'/(k+'.json'),src)
        tag='xrecover186';z=pack.load(alt/'execution.npz');don,d,world=z['act'],z['q'],z['w']
    else:don,d,world=sem.source(t,s,row,b['sha256'],tag,fld)
    assert abs(origin[0]-world[0]).max()<1e-5
    def test(act,cut,mode,teacher,offset=0):
        if cut<1 or cut+2>=len(act):return False
        cut=int(cut)
        action=np.array(act,dtype=float)
        z,res=pack.replay(t,s,row,u[:0],action,{},strict=False)
        n=res['n'];cmd=action[:n]
        drift=float(np.max(np.abs(z['w'][:cut+1]-origin[:cut+1])))if n>=cut else None
        peak=float((z['w'][:,0,2]-z['w'][0,0,2]).max())
        dq=float(np.abs(np.diff(z['q'][:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)).max())
        trial=dict(cut=cut,mode=mode,teacher=teacher,n=n,passed=res['ok'],stable=res['stable'],drift=drift,
                   dq=dq,peak=peak,offset=offset)
        src['trials'].append(trial)
        save(D/'trials'/(k+'.json'),src)
        if not(res['ok']and res['stable'] and n>cut and peak<.6 and dq<.73):return False
        twin,confirmed=pack.replay(t,s,row,u[:0],cmd,{},validate=z)
        assert confirmed['error']==0 and confirmed['n']==n
        rec=dict(key=k,t=t,seed=s,episode=s,cut=cut,n=n,stop=n,valid=True,success=True,stable=True,teacher=teacher,
         branch=mode,mode=mode,prefix_type='qtarget_replay'if mode!='servo'else 'alternate_ik',original_error=drift,
         failure=r['stage'],trigger=r['stage'],ref=mode,control=digest(cmd),style='recovery',info_ok=True,source='replayed',starts=list(range(cut,n)),
         events=sim.events(z['q'],t),params=row['episode_info'],text=row['text'],task=sim.tasks[t],prefix=digest(cmd[:cut]),
         suffix=digest(cmd[cut:]),native_sha=digest(u),control_space='qpos',cpu_drift=0.,dq_max=dq,peak0_mm=1000*peak,
         shortcut=False,teacher_used=bool(teacher),prior_eval_ok=r['reactive'])
        np.savez_compressed(dest.with_suffix('.npz'),**z,act=cmd,ee=u[:0],suffix=cmd)
        save(dest.with_suffix('.json'),rec)
        return True
    def close(q):
        z=np.flatnonzero(np.min(q[:,[6,13]],axis=1)<.5)
        return int(z[0])if len(z)else 52
    c=close(q);cd=close(d)
    if os.environ.get('EXTRA187'):
        import semrepair186 as alt
        sem.sim=sim;sem.np=np
        src['trials']=read(D/'trials'/(k+'.json'))['trials']
        variants=[(tag,don)]
        for name,fp in alt.options(t,s,sim.tasks[t]):
            if name==tag or not (fp/'result.json').exists() or not read(fp/'result.json')['success']:continue
            try:
                if name in ('native_mid182','native181'):
                    seg=alt.load_native(t,s,row,b['sha256'],fp)[0][0]
                else:seg=sem.source(t,s,row,b['sha256'],name,fp)[0]
            except (AssertionError,ValueError,KeyError,FileNotFoundError):continue
            if digest(seg)not in [digest(v)for n,v in variants]:variants.append((name,seg))
        prior=H/'recoverwide/frames'/f'xrecover186-{t}-{s}'
        if (prior/'pass.json').is_file():variants.append(('xrecover186',pack.load(prior/'execution.npz')['act']))
        for cut,blend in [(28,12),(11,11),(7,5),(2,2),(3,9),(1,2),(23,7)]:
            for name,seg in variants:
                if t==2 and name==tag:continue
                y=seg.astype(float).copy()
                y[:cut]=a[:cut]
                mix=sim.ramp(np.arange(1,blend+1)/blend)[:,None]
                y[cut:cut+blend]=a[cut:cut+blend]*(1-mix)+y[cut:cut+blend]*mix
                if test(y,cut,f'retry{blend}',name,cut):return
        return
    if t==4 and r['stage']=='alignment_or_hold':
        ep=sim.make(t,s,row['episode_info'])
        try:links=[sim.Arm(ep.task.robot,k)for k in ('left','right')]
        finally:sim.close(ep)
        control,z,axis=sim.replay(t,s,row,a,0,origin,scan=True)
        src['control']=control
        if not control['ok']:
            for j,(mo,scale,cut,cmd) in enumerate(sim.align(t,row,a,z['q'],z['w'],axis,links)):
                if j>=2:break
                if test(cmd,cut,'axis',float(scale)):return
    if t==1 and 'pushed_before_grip'in r['flags']:
        i=r['flags']['pushed_before_grip']
        if i<c+1 and i<70:
            old,demo,_=sim.replay(t,s,row,a,0,origin)
            if not old['ok']:
                ep=sim.make(t,s,row['episode_info'])
                try:links=[sim.Arm(ep.task.robot,k)for k in ('left','right')]
                finally:sim.close(ep)
                for j,(mo,scale,cut,cmd) in enumerate(sim.initial(t,row,a,demo['q'],demo['w'],[],links)):
                    if j>=1:break
                    if test(cmd,cut,'recenter',float(scale)):return
    attempts=[]
    if r['stage'] in ('alignment_or_hold','carry_or_release','lift_or_hold','handover_or_place','not_near_basket'):
        attempts += [(min(c+36,len(a)-22),min(cd+36,len(don)-22),'postgrip')]
    attempts += [(c-19,cd-19,'approach19'),(c-28,cd-28,'approach28'),(20,20,'pregrasp'),(10,10,'early'),(4,4,'initial')]
    for cut,j,mode in attempts:
        if min(cut,j)<1 or j+18>=len(don)or cut+18>=len(a):continue
        mix=sim.ramp(np.arange(1,19)/18)[:,None]
        y=don[j:].astype(float).copy()
        y[:18]=a[cut:cut+18]*(1-mix)+y[:18]*mix
        if test(np.vstack([a[:cut],y]),cut,mode,tag,j):return
    alt=H/'recoverwide/frames'/f'xrecover186-{t}-{s}'
    if (alt/'pass.json').is_file():
        z=pack.load(alt/'execution.npz')
        for cut in [18,8]:
            y=z['act'].astype(float).copy()
            mix=sim.ramp(np.arange(1,19)/18)[:,None]
            y[:cut]=a[:cut];y[cut:cut+18]=a[cut:cut+18]*(1-mix)+y[cut:cut+18]*mix
            if test(y,cut,'prior_teacher','xrecover186'):return
    ctrl,_=arm183.project(arms,st[0,:14],u.reshape(-1,2,8),pad=0.)
    test(ctrl,max(c-19,1),'servo',None)

def worker():
    global pack,sim,sem,np
    import xremedy186_pack as pack,semantic186 as sem,numpy as np,arm183
    os.nice(10);pack.init();sim=pack.sim
    arms=arm183.load(H/'x185/kinematics.npz')
    items=jobs()
    while True:
        with (D/'next').open('r+')as f:
            fcntl.flock(f,fcntl.LOCK_EX);i=int(f.read());f.seek(0);f.truncate();f.write(str(i+1))
        if i>=len(items):break
        r=items[i]
        print('start',i,r['t'],r['seed'],flush=True)
        try:
            with open(os.devnull,'w')as y,contextlib.redirect_stdout(y):solve(r,arms)
            print('done',i,(D0/(key(r['t'],r['seed'])+'.json')).exists(),flush=True)
        except Exception:traceback.print_exc()
def collect():
    rows=[];missing=[]
    for r in jobs():
        j=D0/(key(r['t'],r['seed'])+'.json')
        if j.exists():rows.append(read(j))
        else:missing.append([r['t'],r['seed']])
    assert len({r['control']for r in rows})==len(rows)
    stats=dict(episodes=len(rows),starts=sum(len(r['starts']) for r in rows),frames=sum(r['n']for r in rows),
          modes=Counter(r['mode']for r in rows),missing=missing)
    save(D/'qualified.json',dict(items=rows,**stats))
    print(stats,flush=True)
    if not missing:save(D/'frozen.json',dict(items=rows,**stats))
def run(n):
    from cpu import AP,B,cfg
    env=dict(cfg,EXTRA187=os.environ.get('EXTRA187',''),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    assert env['CUDA_VISIBLE_DEVICES']==''and env['VK_DRIVER_FILES']=='/dev/null'
    D0.mkdir(exist_ok=True);(D/'trials').mkdir(exist_ok=True)
    with (D/'lock').open('a+')as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (D/'next').write_text('0')
        ps=[]
        for i in range(n):
            with (D/f'cpu{i}.log').open('ab')as out:ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),'worker'],
               env=env,cwd=B/'rpent',stdout=out,stderr=out,stdin=subprocess.DEVNULL))
        save(D/'pids.json',[v.pid for v in ps])
        while any(v.poll() is None for v in ps):collect();time.sleep(8)
        print([v.wait()for v in ps]);collect()
if __name__=='__main__':
    if sys.argv[1]=='worker':
        try:worker();os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    elif sys.argv[1]=='check':collect()
    else:run(int(sys.argv[1]))
