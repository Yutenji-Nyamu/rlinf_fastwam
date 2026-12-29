"""Same-scene intervention with intact native EE prefixes and independent CPU replay."""
import os,sys,json,traceback,time,contextlib,subprocess,hashlib
from pathlib import Path
import semantic186 as sem
OUT=sem.H/'xremedy186'
def entry(t,s):
    return OUT/'native'/f'{t}-{s}'
def cache(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}
def run(t,s,ref):
    os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    folder=sem.H/'native186/scores'/str(t)/'5'/str(s)
    info=sem.read(folder/'result.json')
    bank=sim.bank(t); row=bank['by_seed'][str(s)]
    assert info['task']==sim.tasks[t] and info['seed']==s and not info['success'] and info['space']=='ee'
    assert row['text']==info['text'] and info['scenes']==bank['sha256']
    with np.load(folder/'tape.npz') as z:
        st,w,u=(z[k] for k in ('states','world','commands'))
    for k,x in [('states',st),('world',w),('commands',u)]:assert sim.digest(x)==info['hashes'][k]
    base=entry(t,s)
    cap=cache(base.with_suffix('.npz'))
    count=len(cap['states'])-1
    orig=np.concatenate([w,st[:,None,26:29],st[:,None,33:36]],1)
    curr=st[1:,:14].astype(float)
    out=OUT/'trial'/base.name
    result=dict(t=t,seed=s,stage=ref['stage'],capture=count,trials=[],x_sha=sim.digest(u))
    def store():
        sem.save(out.with_suffix('.json'),result)
    def test(cut,commands):
        ep=sim.make(t,s,row['episode_info'])
        task=ep.task
        task.actor_pose=True
        try:
            assert task.get_info()==row['episode_info']
            ep.env.set_task_language(row['text'])
            def plan(side):
                def consume(goal):
                    tag=side[0]+str(task.take_action_cnt)+'_'
                    assert np.array_equal(goal,cap[tag+'request'])
                    val=dict(status=cap[tag+'status'].item())
                    if val['status']=='Success':
                        val.update(position=cap[tag+'position'],velocity=cap[tag+'velocity'])
                    return val
                setattr(task.robot,side+'_plan_path',consume)
            plan('left');plan('right')
            def record():
                q,y=sim.measure(ep)
                v=sim.state(ep)
                joints=np.concatenate([v[k] for k in ('qpos_target14','arm_qpos_real12','left_tcp_pose','right_tcp_pose')])
                return joints,y
            track=[record()]
            for a in u[:cut]:
                task.take_action(a.astype(float),action_type='ee')
                track.append(record())
                if task.eval_success:break
            assert len(track)==cut+1 and not task.eval_success
            for a in commands[:task.step_lim-cut]:
                task.take_action(a.astype(float),action_type='qpos')
                track.append(record())
                if task.eval_success:break
            n=len(track)-1
            v,y=map(np.array,zip(*track))
            passed=bool(task.eval_success)
            for _ in range(200):task.scene.step()
            stable=bool(task.check_success())
            j=slice(None,cut+1)
            dr=np.maximum(np.abs(v[j]-st[j]).max(1),np.abs(y[j]-orig[j]).max((1,2)))
            bad=np.flatnonzero(dr>=1e-5)
            ctrl=max(np.abs(v[j]-cap['states'][j]).max(),np.abs(y[j,:-2]-cap['world'][j]).max())
            rec=dict(cut=int(cut),n=n,ok=passed,stable=stable,prefix_abs=float(dr.max()),
                     cpu_gpu_abs=float(ctrl),valid=int(bad[0])-1 if len(bad) else cut,
                     world_mm=float(1000*np.abs(y[j,:-2]-orig[j,:-2]).max()),
                     tcp_mm=float(1000*np.abs(y[j,-2:]-orig[j,-2:]).max()))
            return rec,dict(ee=u[:cut],act=commands[:n-cut],states=v,w=y,after=record()[1])
        finally:sim.close(ep)
    control,x=test(count,[])
    result['control']=control
    available=control['valid']
    if available<5:
        result['status']='prefix_drift';store();return
    def donors():
        tag,path=sem.find(t,s)
        if path is not None:
            yield tag,sem.source(t,s,row,bank['sha256'],tag,path)
        for k,ch in ((180000,5),(177500,5),(200000,5),(177500,7),(177500,8),(177500,6)):
            path=sim.folder(t,s,k,ch)
            key=f'pi{k}-{ch}'
            if tag!=key and path.exists() and sem.read(path/'result.json')['success']:
                yield key,sem.source(t,s,row,bank['sha256'],key,path)
    def close(q,h):
        idx=np.flatnonzero(q[:,6+7*h]<.5)
        return int(idx[0]) if len(idx) else 55
    side=ref.get('side',0)
    xc=close(st,side)
    def plans(a,q,world):
        dc=close(q,side)
        first=min(ref['checkpoints'] or [available])
        if first<=available and first<=len(a)-20:
            yield 'observed',first,first
        if ref['stage'] in ('high_closed','carry_or_release','below_table','handover_or_place',
                            'before_center','alignment_or_hold','lost_object','basket_low','lift_or_hold',
                            'box_up','transport_or_release','not_near_basket'):
            lift=np.flatnonzero(w[:,0,2]-w[0,0,2]>.045)
            alt=np.flatnonzero(world[:,0,2]-world[0,0,2]>.045)
            if len(lift) and len(alt):
                v=min(available,int(lift[0])+8)
                if v>xc:yield 'post_lift',v,int(alt[0])+v-int(lift[0])
        for pre in (19,28):
            k=min(xc-pre,available)
            if k>=5:yield 'preclose'+str(pre),k,dc-xc+k
        yield 'approach',min(available,20),min(available,20)
    exhausted=True
    for i,(tag,(a,q,y)) in enumerate(donors()):
        if i>=3:break
        assert np.max(abs(y[0]-orig[0]))<1e-5
        tried=set()
        for mode,cut,off in plans(a,q,y):
            if (cut,off) in tried or off<0 or off+18>=len(a) or cut<1:continue
            if i and mode not in ('preclose19','approach'):continue
            tried.add((cut,off))
            assert cut<=available
            blend=sim.ramp(np.arange(1,19)/18)[:,None]
            z=a[off:].astype(float).copy()
            z[:18]=curr[cut:cut+18]*(1-blend)+z[:18]*blend
            rec,tr=test(cut,z)
            rec.update(method=mode,source=tag,offset=off,donor_sha=sim.digest(a))
            result['trials'].append(rec)
            if not rec['ok'] or not rec['stable'] or rec['valid']!=cut:continue
            rep,twin=test(cut,z)
            delta=max(float(abs(twin[k]-tr[k]).max()) for k in tr) if rep['n']==rec['n'] else None
            rec.update(replay_n=rep['n'],replay_ok=rep['ok'] and rep['stable'],replay_abs=delta)
            if not rec['replay_ok'] or delta!=0:continue
            assert np.array_equal(tr['ee'],u[:cut])
            out.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(out.with_suffix('.npz'),**tr)
            result.update(status='verified_hybrid',prefix_sha=sim.digest(tr['ee']),suffix_sha=sim.digest(tr['act']))
            store();return
        exhausted=False
    result['status']='no_donor' if exhausted else 'no_verified_branch'
    store()
def work(k,n):
    global np,sim
    import numpy as np
    import rebuild as sim
    from sim_cpu79 import prepare_physics
    sem.np=np;sem.sim=sim
    os.nice(8)
    prepare_physics();sim.init()
    info=sem.read(OUT/'failuremap186.json')
    rows={(r['t'],r['seed']):r for r in info['rows'] if not r['x']}
    todo=sem.read(OUT/'todo.json')
    while True:
        waiting=False
        for t,s,_ in todo[k::n]:
            if (OUT/'cpu.stop').exists():return
            dest=OUT/'trial'/f'{t}-{s}.json'
            if dest.exists():continue
            if not entry(t,s).with_suffix('.json').exists():
                waiting=True;continue
            try:
                with open(os.devnull,'w') as null,contextlib.redirect_stdout(null):run(t,s,rows[t,s])
                print(t,s,sem.read(dest)['status'],flush=True)
            except Exception:traceback.print_exc();raise
        if not waiting or time.time()>float((OUT/'end').read_text())+180:return
        time.sleep(1)
if __name__=='__main__':
    if len(sys.argv)==1:
        from cpu import AP,B,cfg
        env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        n=16;ps=[]
        for k in range(n):
            with (OUT/f'cpu-{k}.log').open('ab')as f:
                ps.append(subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(k),str(n)],
                                        env=env,cwd=B/'rpent',stdin=subprocess.DEVNULL,stdout=f,stderr=f))
        sem.save(OUT/'cpu.pids',[p.pid for p in ps])
        print([p.wait() for p in ps],flush=True)
    else:
        try:work(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
