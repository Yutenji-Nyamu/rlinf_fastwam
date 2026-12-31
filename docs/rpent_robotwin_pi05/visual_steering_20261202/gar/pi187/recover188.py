"""Reproduce pi187 Astra failures and collect interventions in a new pool."""
from pathlib import Path
import sys,os,json,time,traceback,contextlib,fcntl,subprocess
R=Path(__file__).resolve().parent
M=R.parent; G=M.parent; H=G/'handoff182'; D=H/'recover188'
sys.path[:0]=[str(M/x)for x in ('recover187','x186','recovery185','baseline183')]
import cohort187 as old
from semantic186 import read,save,digest
mid=H/'pi187/mid50'
raw=H/'astra187/v2/serial187/ten-mid-gar187-five-50000'
def key(t,s):return f'pi188-{t}-{s}'
def tasks():
    ids=[(t,s)for t,s,p,f,a,n,v in read(mid/'paired-report.json')['rows']if not (p or f or a)]
    assert len(ids)==len(set(ids))==30
    return ids

def repair(t,s):
    nm=key(t,s)
    dest=D/'candidate'/nm
    if dest.with_suffix('.json').exists():return
    b=sim.bank(t);row=b['by_seed'][str(s)]
    d=raw/f'{t}-{s}-pi'
    meta=read(d/'result.json')
    assert meta['seed']==s and not meta['success'] and meta['revision']==read(mid/'pinned.json')['sha256']
    with np.load(d/'executed.npz')as z:
        st,w,cmd=[z[k]for k in ('states','world','commands')]
    a=cmd.astype(float)
    origin=np.concatenate([w,st[:,None,26:29],st[:,None,33:36]],1)
    detail,stage=diag.diagnose(t,w,st)
    empty=np.empty((0,16))
    diagfile=D/'trials'/(nm+'.json')
    info=read(diagfile) if diagfile.exists() else dict(t=t,seed=s,stage=stage,flags=detail['flags'],trials=[])
    def test(act,cut,mode,teacher,at=0):
        cut=int(cut)
        if cut<1 or cut+2>=len(act) or not np.array_equal(act[:cut],a[:cut]):return False
        if not np.isfinite(act).all():return False
        h=digest(act)
        seen=next((z for z in info['trials']if z.get('hash')==h),None)
        if seen:
            if not seen['passed'] and seen['stable'] and not mode.endswith('_hold'):
                return test(np.vstack([act,np.repeat(act[-1:],8,axis=0)]),cut,mode+'_hold',teacher,at)
            return False
        z,res=pack.replay(t,s,row,empty,act,{},strict=False)
        n=res['n'];sent=act[:n]
        drift=float(np.max(abs(z['w'][:cut+1]-origin[:cut+1])))if n>=cut else None
        peak=float((z['w'][:,0,2]-z['w'][0,0,2]).max())
        dq=float(np.abs(np.diff(z['q'][:,[0,1,2,3,4,5,7,8,9,10,11,12]],axis=0)).max())
        item=dict(cut=cut,mode=mode,teacher=teacher,n=n,passed=res['ok'],stable=res['stable'],drift=drift,
                  dq=dq,peak=peak,offset=int(at),hash=h)
        info['trials'].append(item)
        save(diagfile,info)
        if not res['ok'] and res['stable'] and n==len(act) and not mode.endswith('_hold'):
            return test(np.vstack([act,np.repeat(act[-1:],8,axis=0)]),cut,mode+'_hold',teacher,at)
        if not(res['ok']and res['stable']and n>cut and peak<.6 and dq<.73 and drift<1e-5):return False
        twin,check=pack.replay(t,s,row,empty,sent,{},validate=z)
        assert check['error']==0 and check['n']==n
        rec=dict(key=nm,t=t,seed=s,episode=s,cut=cut,n=n,stop=n,valid=True,success=True,stable=True,
            teacher=teacher,branch=mode,mode=mode,prefix_type='pi187_astra_issued',original_error=drift,
            failure=stage,trigger=stage,ref=mode,control=digest(sent),style='recovery',info_ok=True,source='replayed',starts=list(range(cut,n)),
            events=sim.events(z['q'],t),params=row['episode_info'],text=row['text'],task=sim.tasks[t],prefix=digest(sent[:cut]),
            suffix=digest(sent[cut:]),native_sha=digest(cmd),control_space='qpos',cpu_drift=0.,dq_max=dq,peak0_mm=1000*peak,
            shortcut=False,teacher_used=True,prior_eval_ok=False)
        np.savez_compressed(dest.with_suffix('.npz'),**z,act=sent,ee=empty,suffix=sent)
        save(dest.with_suffix('.json'),rec)
        return True
    def close(q):
        z=np.flatnonzero(np.min(q[:,[6,13]],axis=1)<.5)
        return int(z[0])if len(z)else 52
    c=close(st)
    def arms():
        ep=sim.make(t,s,row['episode_info'])
        try:return [sim.Arm(ep.task.robot,k)for k in ('left','right')]
        finally:sim.close(ep)
    if t==1 and 'pushed_before_grip'in info['flags']:
        for j,(kind,scale,cut,v) in enumerate(sim.initial(t,row,a,st[:,:14],origin,[],arms())):
            if j>=2:break
            if test(v,cut,'recenter',float(scale)):return
    if t==0:
        import teacher
        try:
            teacher.SIM=drawer_api
            for kind,ref,cut,v in teacher.drawer(a,origin,dict(row,seed=s,closes=detail['close']),arms()):
                if test(v,cut,kind,str(ref)):return
        except (KeyError,AssertionError,RuntimeError,TypeError,ValueError,IndexError,OSError):
            traceback.print_exc()
    tag,fld=sem.find(t,s)
    variants=[]
    if fld:
        seg,q,world=sem.source(t,s,row,b['sha256'],tag,fld)
        assert np.max(abs(origin[0]-world[0]))<1e-5
        variants.append((tag,seg,q))
    for name,fp in [('recover187',H/'recover187/candidate'/f'react187-{t}-{s}.npz'),
                    ('xrecover186',H/'recoverwide/frames'/f'xrecover186-{t}-{s}'/'execution.npz')]:
        if fp.exists():
            z=pack.load(fp)
            if z['act'].shape[1]==14 and len(z['act'])+1==len(z['q'])and np.max(abs(origin[0]-z['w'][0]))<1e-5:
                variants.append((name,z['act'],z['q']))
    for late,off in [(True,68),(True,36),(False,-12),(False,-19),(False,-28),(False,12),(False,5)]:
        if late and stage not in ('handover_or_place','not_near_basket','transport_or_release','box_up','below_table','lost_object'):continue
        for tag,y,q in variants:
            h=close(q)
            k,j=(c+off,h+off) if late or off<0 else (off,off)
            if min(k,j)<1 or j+18>=len(y):continue
            out=y[j:].astype(float).copy()
            mix=sim.ramp(np.arange(1,19)/18)[:,None]
            out[:18]=a[k:k+18]*(1-mix)+out[:18]*mix
            if test(np.vstack([a[:k],out]),k,'postgrip' if late else 'pregrasp',tag,j):return
    if t==4:
        import teacher
        for kind,ref,k,v in teacher.scan(a,origin,row,arms()):
            if test(v,k,kind,str(ref)):return
    if t==1:
        import teacher
        for kind,ref,k,v in teacher.handover(a,origin,row,arms()):
            if test(v,k,kind,str(ref)):return
    import semrepair186 as alt
    sem.sim=sim;sem.np=np
    for name,fp in alt.options(t,s,sim.tasks[t]):
        if name==tag or not (fp/'result.json').exists() or not read(fp/'result.json')['success']:continue
        try:
            if name in ('native_mid182','native181'):seg=alt.load_native(t,s,row,b['sha256'],fp)[0][0]
            else:seg=sem.source(t,s,row,b['sha256'],name,fp)[0]
        except (AssertionError,ValueError,KeyError,FileNotFoundError):continue
        if digest(seg)not in [digest(v)for n,v,_ in variants]:variants.append((name,seg,None))
    print(nm,[tag for tag,_,_ in variants],file=sys.__stdout__,flush=True)
    variants.sort(key=lambda a:a[0]!='native_x_qtarget'if t==2 else False)
    for cut,blend in [(28,12),(11,11),(7,5),(2,2),(3,9),(1,2),(23,7)]:
        for name,seg,_ in variants:
            if name=='pi180000-5' and t==2:continue
            y=seg.astype(float).copy()
            y[:cut]=a[:cut]
            mix=sim.ramp(np.arange(1,blend+1)/blend)[:,None]
            y[cut:cut+blend]=a[cut:cut+blend]*(1-mix)+y[cut:cut+blend]*mix
            if test(y,cut,f'retry{blend}',name,cut):return
    print('missing',nm,flush=True)
def collect():
    rows=[];missing=[]
    for t,s in tasks():
        f=D/'candidate'/(key(t,s)+'.json')
        if f.exists():rows.append(read(f))
        else:missing.append([t,s])
    assert len({r['control']for r in rows})==len(rows)
    stats=dict(episodes=len(rows),starts=sum(len(r['starts'])for r in rows),frames=sum(r['n']for r in rows),missing=missing)
    save(D/'qualified.json',dict(items=rows,**stats))
    if not missing:save(D/'frozen.json',dict(items=rows,**stats))
    print(stats,flush=True)
def worker():
    global np,pack,sim,sem,diag,drawer_api
    import xremedy186_pack as pack,semantic186 as sem,numpy as np,failuremap186 as diag
    import rebuild
    from unittest.mock import patch
    start=rebuild.init
    def retain():
        global drawer_api
        drawer_api=start()
        return drawer_api
    os.nice(12)
    with patch.object(rebuild,'init',retain):pack.init()
    sim=pack.sim
    for t,s in tasks():
        with (D/'trials'/(key(t,s)+'.lock')).open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if (D/'candidate'/(key(t,s)+'.json')).exists():continue
            print('start',t,s,flush=True)
            try:
                with open(os.devnull,'w')as y,contextlib.redirect_stdout(y):repair(t,s)
                print('end',t,s,flush=True)
            except Exception:traceback.print_exc()
if __name__=='__main__':
    if sys.argv[1]=='worker':
        try:worker();os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    elif sys.argv[1]=='check':collect()
    else:
        from cpu import AP,B,cfg
        env=dict(cfg,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        (D/'candidate').mkdir(parents=True,exist_ok=True);(D/'trials').mkdir(exist_ok=True)
        with (D/'lock').open('a+')as lk:
            fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            ps=[]
            for i in range(int(sys.argv[1])):
                with (D/f'cpu{i}.log').open('ab')as fp:
                    ps.append(subprocess.Popen([AP,'-Bu',__file__,'worker'],cwd=B/'rpent',env=env,
                        stdout=fp,stderr=fp,stdin=subprocess.DEVNULL))
            save(D/'pids.json',[v.pid for v in ps])
            print([v.wait()for v in ps]);collect()
