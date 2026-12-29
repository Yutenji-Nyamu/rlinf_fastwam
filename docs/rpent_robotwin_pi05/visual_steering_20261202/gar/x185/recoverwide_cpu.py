"""Check a unique representative per original X failure. Preserve the exact source of each prefix."""
import recoverwide as rw
from pathlib import Path
from recoverwide import D,OUT,H,X,B,CASES,read,save,load,key,digest,pack
import os,sys,subprocess,contextlib,time,traceback,json,fcntl
import numpy as np
from collections import Counter
def paths(t,s,cut):
    bank=load(OUT/'native'/f'{t}-{s}.npz')
    take={k:v for k,v in bank.items()if k[0] in 'lr' and '_' in k and k[1:k.index('_')].isdigit() and int(k[1:k.index('_')])<=cut}
    assert sum(k.endswith('_request')for k in take)==cut*2
    return take
def options(t,s):
    for name in ('trial','restage','direct','retry','scan'):
        p=OUT/name/f'{t}-{s}.npz'
        if p.is_file():yield p
def material(t,s,arms):
    sim=pack.sim
    f=rw.failures[t,s]
    k=key(t,s)
    root=H/'native186/scores'/str(t)/'5'/str(s)
    meta=read(root/'result.json');bank=sim.bank(t);row=bank['by_seed'][str(s)]
    assert meta['seed']==s and not meta['success']and meta['task']==sim.tasks[t]and meta['space']=='ee'
    assert meta['scenes']==bank['sha256']and meta['text']==row['text']
    with np.load(root/'tape.npz')as old:
        u,st,w=[old[i]for i in ('commands','states','world')]
    for name,x in [('commands',u),('states',st),('world',w)]:assert digest(x)==meta['hashes'][name]
    base=read(H/'x186/servo'/f'{t}-{s}.json')
    def project(n):
        import arm183
        a,_=arm183.project(arms,st[0,:14],u[:n].reshape(-1,2,8),pad=0.)
        return a
    def error(z,j):
        return max(float(abs(arr[:j+1]-ref[:j+1]).max())for arr,ref in (
            (z['q'],st[:,:14]),(z['robot'],st[:,14:]),(z['w'][:,:-2],w)))
    def write(z,ee,act,cut,branch,method,route,plans,drift,extra):
        n=len(z['q'])-1
        assert 0<cut<n and len(z['w'])==n+1 and n==len(ee)+len(act)
        assert all(np.isfinite(v).all()for v in z.values())
        original=error(z,cut)
        if len(ee):route='original'if original<1e-5 else 'recaptured'
        cmd=rw.commands(dict(q=z['q'],ee=ee,act=act));assert cmd.shape==(n,14)
        step=float(np.abs(np.diff(z['q'][cut:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)).max())
        peak=float((z['w'][:,0,2]-z['w'][0,0,2]).max())
        if peak>.6 or step>.73:raise ValueError(('motion outlier',step,peak))
        rec=rw.common(t,s,cut,n,branch,route,method,digest(cmd),original)
        rec.update(events=sim.events(z['q'],t),params=row['episode_info'],text=row['text'],task=sim.tasks[t],
            prefix=digest(ee if len(ee)else act[:cut]),suffix=digest(cmd[cut:]),native_sha=digest(u),
            control_space='ee_then_qpos'if len(ee)else 'qpos',cpu_drift=drift,dq_max=step,peak0_mm=1000*peak,
            shortcut=False,**extra)
        dest=D/'candidate'
        np.savez_compressed(dest/(k+'.npz'),**z,act=cmd,ee=ee,suffix=cmd[len(ee):])
        if plans:np.savez_compressed(dest/(k+'-plans.npz'),**plans)
        save(dest/(k+'.json'),rec)
        return rec
    for p in options(t,s):
        inf=read(p.with_suffix('.json'));info=inf['trials'][-1]
        assert info['ok']and info['stable']and (info.get('verified')or(info.get('replay_ok')and info['replay_abs']==0))
        cut=info['cut'];n=info['n'];v=load(p)
        ee=v.get('ee',u[:0]);act=v['act']
        if len(ee):
            assert np.array_equal(ee,u[:cut])and digest(ee)==(inf.get('prefix_sha')or info['prefix'])
            assert digest(act)==(inf.get('suffix_sha')or info['suffix'])
            plans=paths(t,s,cut)
        else:
            assert digest(act)==(inf.get('sha')or info['sha'])
            assert np.array_equal(act[:cut],project(cut))
            plans={}
        ref=dict(q=v['q']if 'q'in v else v['states'][:,:14],w=v['w'],after=v['after'])
        z,r=pack.replay(t,s,row,ee,act,plans,validate=ref)
        assert r['n']==n and r['ok']and r['stable']
        return write(z,ee,act,cut,p.parent.name+'/'+p.stem,info.get('method',p.parent.name),'alternate_ik',plans,r['error'],
                dict(teacher=info.get('teacher',info.get('source',inf.get('donor'))),teacher_used=True))
    # For controller-only candidates, reproduce the fixed EE prediction twice. Use the
    # non-initial frames starting with the approach phase instead of claiming teacher intervention.
    assert base['ok']
    ctrl=project(len(u))
    ee=u[:0]
    z,r=pack.replay(t,s,row,ee,ctrl,{},strict=False)
    assert r['n']==base['n'] and r['ok']==base['ok'] and r['stable']==base['stable']
    if r['stable']:
        cmd=ctrl[:r['n']]
        v2,b=pack.replay(t,s,row,ee,cmd,{},validate=z)
        assert b['error']==0
        closed=np.flatnonzero(np.min(z['q'][:,[6,13]],axis=1)<.5)
        cut=max(1,int(closed[0])-19)if len(closed)else 1
        try:
            return write(z,ee,cmd,cut,'servo/'+str(t)+'-'+str(s),'fixed_x_plan','controller_only',{},b['error'],
                         dict(teacher=None,teacher_used=False))
        except ValueError as failure:
            if 'motion outlier' not in str(failure):raise
            print('outlier',t,s,str(failure),file=sys.__stdout__,flush=True)
    # The two cans in 184 pass once but fail after settling. Repair from the approach,
    # using the same verified successful source used for the 185 phase bridges.
    import semantic186 as sem
    tag,folder=sem.find(t,s)
    assert folder is not None
    b,qs,ws=sem.source(t,s,row,bank['sha256'],tag,folder)
    if (t,s)==(2,8):
        # Both the native and the same-scene pi donor take a large loop above the table.
        # Transfer only the short carry arc and release from 41, preserving 8's own pickup.
        trials=[]
        for case in ['2-41-0','2-41-2','2-41-3','2-41-5','2-41-1','2-41-4']:
            src=OUT/'followup'/(case+'.npz')
            if not src.is_file():continue
            alt=load(src);past=alt['states'][:,:14]if 'states'in alt else alt['q']
            for cut,j,h in [(62,66,8),(60,65,8),(63,69,16),(65,73,22),(60,70,22)]:
                q0=z['q'][cut].astype(float)
                smooth=sim.bridge(q0,past[j].astype(float),h)
                a=np.vstack([ctrl[:cut],smooth,past[j+1:],alt['act']])
                v,r=pack.replay(t,s,row,ee,a,{},strict=False)
                peak=float((v['w'][:,0,2]-v['w'][0,0,2]).max())
                delta=np.round((v['w'][-1,0]-v['w'][-1,1])*1000,1).tolist()
                trials.append(dict(**r,case=case,j=j,cut=cut,bridge=h,peak_m=peak,delta_mm=delta))
                save(D/'carry8.json',trials)
                print('carry',trials[-1],file=sys.__stdout__,flush=True)
                if not(r['ok']and r['stable']and peak<.45):continue
                a=a[:r['n']]
                assert np.array_equal(z['w'][:cut+1],v['w'][:cut+1])and np.array_equal(z['q'][:cut+1],v['q'][:cut+1])
                check,stat=pack.replay(t,s,row,ee,a,{},validate=v)
                assert stat['error']==0
                return write(v,ee,a,cut,'repair/'+str(t)+'-'+str(s),'short_carry_arc','alternate_ik',{},0.,
                             dict(teacher='basket41/'+case,teacher_used=True))
    for cut in (35,26,18,10,5):
        ramp=sim.ramp(np.arange(1,19)/18)[:,None]
        a=b.astype(float).copy()
        a[:cut]=ctrl[:cut];j=slice(cut,cut+18);a[j]=(1-ramp)*ctrl[j]+ramp*a[j]
        v,r=pack.replay(t,s,row,ee,a,{},strict=False)
        if not r['ok'] or not r['stable']:continue
        assert np.array_equal(z['w'][:cut+1],v['w'][:cut+1])and np.array_equal(z['q'][:cut+1],v['q'][:cut+1])
        a=a[:r['n']]
        check,stat=pack.replay(t,s,row,ee,a,{},validate=v)
        assert stat['error']==0
        return write(v,ee,a,cut,'repair/'+str(t)+'-'+str(s),'outlier_repair'if base['stable']else'unstable_repair','alternate_ik',{},0.,
                     dict(teacher=tag,teacher_used=True))
    raise RuntimeError('unstable branch lacks a verified recovery')
def worker():
    import arm183
    os.nice(10)
    rw.init();pack.init()
    arms=arm183.load(H/'x185/kinematics.npz')
    jobs=read(D/'cpu_jobs.json')
    while not (D/'cpu.stop').exists():
        with (D/'cpu.next').open('r+')as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            i=int(f.read())
            if i>=len(jobs):break
            f.seek(0);f.write(str(i+1));f.truncate();f.flush()
        t,s=jobs[i]
        if (D/'candidate'/(key(t,s)+'.json')).exists():continue
        try:
            with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):r=material(t,s,arms)
            print(t,s,r['prefix_type'],r['cut'],r['n'],flush=True)
        except Exception:
            print('fail',t,s,flush=True);traceback.print_exc()
def collect():
    rw.init()
    first=read(D/'seed.json')['items']
    seen={(r['t'],r['seed'])for r in first}
    extra=[]
    for t,s in rw.failures:
        if (t,s)in seen:continue
        p=D/'candidate'/(key(t,s)+'.json')
        if p.exists():extra.append(read(p))
    extra.sort(key=lambda row:(row['t'],row['seed'])==(2,8))
    rows=first+extra
    assert len({r['control']for r in rows})==len(rows)==len({r['key']for r in rows})
    classes=Counter((r['t'],r['failure'])for r in rows)
    stats=dict(episodes=len(rows),classes=len(classes),starts=sum(len(r['starts'])for r in rows),
         frames=sum(r['n']for r in rows),prefix=Counter(r['prefix_type']for r in rows),
         missing=[list(z) for z in rw.failures if z not in {(r['t'],r['seed'])for r in rows}])
    save(D/'qualified.json',dict(items=rows,**stats));print('qualified',stats,flush=True)
    if len(rows)==124:save(D/'frozen.json',dict(items=rows,**stats))
def run(n=16):
    from cpu import AP,B,cfg
    assert cfg['CUDA_VISIBLE_DEVICES']==''and cfg['VK_DRIVER_FILES']=='/dev/null'
    rw.init()
    (D/'candidate').mkdir(exist_ok=True)
    queue=[(t,s)for t,s in rw.failures if (t,s)not in {(a,b)for a,b,_ in CASES} and not(D/'candidate'/(key(t,s)+'.json')).exists()]
    queue.sort(key=lambda r:(r!=(3,184),any(options(*r)),r))
    save(D/'cpu_jobs.json',queue);(D/'cpu.next').write_text('0')
    ps=[]
    for i in range(min(n,len(queue))):
        with (D/f'cpu-{i}.log').open('ab')as log:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),'worker'],env=dict(cfg,OMP_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',stdin=subprocess.DEVNULL,stdout=log,stderr=log))
    save(D/'cpu.pids',[p.pid for p in ps])
    print('start',len(queue),len(ps),flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    collect()
if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        try:worker();os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    elif sys.argv[1:]==['collect']:collect()
    elif sys.argv[1]=='retry':
        from cpu import AP,B,cfg
        assert cfg['CUDA_VISIBLE_DEVICES']==''and cfg['VK_DRIVER_FILES']=='/dev/null'
        subprocess.run([AP,'-Bu',Path(__file__).resolve(),'single',*sys.argv[2:]],env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),cwd=B/'rpent',check=True)
    elif sys.argv[1]=='single':
        try:
            import arm183
            os.nice(10);rw.init();pack.init()
            arms=arm183.load(H/'x185/kinematics.npz')
            for arg in sys.argv[2:]:
                t,s=map(int,arg.split('-'))
                if (D/'candidate'/(key(t,s)+'.json')).exists():continue
                with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):r=material(t,s,arms)
                print('retried',t,s,r['branch'],flush=True)
            collect();os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:run()
