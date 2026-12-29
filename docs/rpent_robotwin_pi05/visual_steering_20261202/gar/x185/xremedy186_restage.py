"""Native EE path replay then a joint-space teacher. Keep original and recaptured prefixes separate."""
import os, sys, contextlib, traceback, subprocess
from pathlib import Path
import semantic186 as sem
OUT=sem.H/'xremedy186'
CASES=[(2,41),(3,2),(4,118),(0,0),(3,9),(2,15),(0,1957),(2,102),(4,258),(3,143),(0,553),(2,48)]
followup='--followup' in sys.argv
if followup:CASES=[(2,41)]*6+[(3,143)]
target=OUT/('followup' if followup else 'restage')
def run(t,s):
    import numpy as np
    import rebuild as sim
    from sim_cpu79 import prepare_physics
    from teacher import warp
    from scipy.spatial.transform import Rotation
    sem.np=np;sem.sim=sim
    os.nice(11);prepare_physics();sim.init()
    os.environ['SIM_TWIN_TASK']=sim.tasks[t]
    path=sem.H/'native186/scores'/str(t)/'5'/str(s)
    meta=sem.read(path/'result.json')
    bank=sim.bank(t);row=bank['by_seed'][str(s)]
    assert not meta['success'] and meta['space']=='ee' and meta['scenes']==bank['sha256']
    assert meta['text']==row['text'] and meta['task']==sim.tasks[t] and meta['seed']==s
    with np.load(path/'tape.npz')as f:st,w,u=[f[k]for k in ('states','world','commands')]
    for k,x in [('states',st),('world',w),('commands',u)]:assert sim.digest(x)==meta['hashes'][k]
    with np.load(OUT/'native'/f'{t}-{s}.npz')as z:cap={k:z[k]for k in z.files}
    current=cap['states'];cw=cap['world'];n=len(cw)-1
    side=int(cw[0,0,0]>0)
    col=side*7
    def close(q):
        a=np.flatnonzero(q[:,col+6]<.5)
        return int(a[0]) if len(a) else 55
    xc=close(current)
    tag,where=sem.find(t,s)
    a,dq,dy=sem.source(t,s,row,bank['sha256'],tag,where)
    assert np.max(abs(dy[0,:-2]-cw[0]))<1e-5
    dc=close(dq)
    log={'t':t,'seed':s,'source':sim.digest(u),'donor':tag,'donor_sha':sim.digest(a),'trials':[]}
    dest=target/(f'{t}-{s}'+('-'+sys.argv[1] if followup else ''))
    def trial(mode,cut,param=None,raw=None):
        ep=sim.make(t,s,row['episode_info']);task=ep.task;task.actor_pose=True
        try:
            assert task.get_info()==row['episode_info']
            ep.env.set_task_language(row['text'])
            links=[sim.Arm(task.robot,h)for h in ('left','right')]
            def bind(h):
                def load(goal):
                    idx=h[0]+str(task.take_action_cnt)+'_'
                    assert np.array_equal(goal,cap[idx+'request'])
                    ans=dict(status=cap[idx+'status'].item())
                    if ans['status']=='Success':
                        ans.update(position=cap[idx+'position'],velocity=cap[idx+'velocity'])
                    return ans
                setattr(task.robot,h+'_plan_path',load)
            bind('left');bind('right')
            def measure():
                v=sim.state(ep)
                q=np.concatenate([v[k] for k in ('qpos_target14','arm_qpos_real12','left_tcp_pose','right_tcp_pose')])
                return q,sim.measure(ep)[1]
            rows=[measure()]
            for cmd in u[:cut]:
                task.take_action(cmd.astype(float),action_type='ee');rows.append(measure())
            q,y=map(np.array,zip(*rows))
            assert not task.eval_success and task.take_action_cnt==cut
            c=slice(None,cut+1)
            captured=max(float(abs(q-current[c]).max()),float(abs(y[:,:-2]-cw[c]).max()))
            assert captured<1e-5
            original=max(float(abs(q-st[c]).max()),float(abs(y[:,:-2]-w[c]).max()))
            xyz=1000*float(abs(y[:,:-2]-w[c]).max())
            tip=1000*float(abs(y[:,-2:]-st[c][:,[26,27,28,33,34,35]].reshape(len(y),2,3)).max())
            rec=dict(method=mode,cut=cut,param=param,original_abs=original,captured_abs=captured,
                object_mm=xyz,tcp_mm=tip,height_mm=np.round((y[-1,:2,2]-y[0,:2,2])*1000,1).tolist(),
                gap_mm=round(float(np.linalg.norm(y[-1,0]-y[-1,side-2])*1000),1))
            stack=[]
            def play(seq):
                for cmd in seq:
                    if task.eval_success or task.take_action_cnt>=task.step_lim:return
                    stack.append(cmd.copy());task.take_action(cmd.astype(float),action_type='qpos');rows.append(measure())
            def bridge(x,b,rate=.035):
                return sim.bridge(x,b,max(12,int(np.ceil(abs(x-b).max()/rate))))
            start=q[-1,:14].astype(float)
            if raw is not None:play(raw)
            elif mode=='axis':
                p=task.scanner.get_functional_point(0)
                axis=Rotation.from_quat(np.roll(p[3:],-1)).apply([0.,0.,-1.])
                delta=p[:3]-.04*axis-y[-1,1]
                rec['gap_mm']=round(float(np.linalg.norm(delta)*1000),1)
                end=start.copy()
                for i in range(2):
                    j=slice(7*i,7*i+6)
                    end[j]=sim.lift(links[i],start[j],delta*(param if i!=side else param-1))
                end[[6,13]]=0
                play(bridge(start,end,.032));play(np.tile(end,(8,1)))
            elif mode=='basket':
                assert t==2 and s==41 and side==1
                palm=start.copy()
                dx,dy0,dz=[v/1000 for v in param]
                target_point=y[-1,1]+np.array([dx,dy0,dz])
                palm[7:13]=sim.lift(links[1],start[7:13],target_point-y[-1,0])
                play(bridge(start,palm,.022))
                play(np.tile(palm,(4,1)))
                release=palm.copy();release[13]=1.
                play(bridge(palm,release));play(np.tile(release,(10,1)))
                retreat=release.copy()
                retreat[7:13]=sim.lift(links[1],release[7:13],np.r_[.010,0.,.11])
                play(bridge(release,retreat,.026))
                home=retreat.copy();home[7:]=a[-1,7:]
                play(bridge(retreat,home))
                rec.update(place_mm=np.round((rows[-1][1][0]-rows[-1][1][1])*1000,1).tolist())
                dis=rows[-1][1][1]-dy[0,1]
                lift=a.astype(float).copy()
                if np.linalg.norm(dis)>.001:
                    lift[:,:6]=warp(links[0],lift[:,:6],158,201,len(lift),dis)
                lift[:,7:]=home[7:]
                play(bridge(home,lift[162]));play(lift[163:])
                play(np.tile(lift[-1],(12,1)))
            elif mode=='drawer':
                palm=start.copy()
                diff=y[-1,1,:2]-y[-1,0,:2]
                palm[:6]=sim.lift(links[0],start[:6],np.r_[diff,0.])
                play(bridge(start,palm,.024))
                down=palm.copy()
                down[:6]=sim.lift(links[0],palm[:6],np.r_[0.,0.,param])
                play(bridge(palm,down,.028))
                release=down.copy();release[6]=1.
                play(bridge(down,release));play(np.tile(release,(18,1)))
            else:
                z=a.astype(float).copy()
                if mode=='backtrack':
                    end=current[max(15,xc-26),:14].astype(float)
                    play(bridge(start,end))
                    delta=rows[-1][1][:2]-y[0,:2]
                    rec['shift_mm']=np.round(delta*1000,1).tolist()
                    for i in ([0,1] if t==3 else [0]):
                        hand=i if t==3 else side
                        j=slice(7*hand,7*hand+6)
                        if np.linalg.norm(delta[i])>.001:
                            z[:,j]=warp(links[hand],z[:,j],10,dc-6,dc+46,delta[i]*param)
                    off=max(10,dc-27);start=end
                elif mode=='lift':
                    off=int(np.argmin(np.linalg.norm(dy[:,0]-y[-1,0],axis=1)))
                    rec['offset']=off
                else:off=max(0,dc-xc+cut)
                play(bridge(start,z[off]))
                play(z[off+1:])
            passed=bool(task.eval_success)
            q,y=map(np.array,zip(*rows))
            for _ in range(200):task.scene.step()
            rec.update(ok=passed,stable=bool(task.check_success()),n=len(q)-1)
            return rec,dict(ee=u[:cut],act=np.array(stack),states=q,w=y,after=measure()[1])
        finally:sim.close(ep)
    plans=[]
    if t==4 and s==118:plans.extend([('axis',n,x)for x in (.55,.85,.25)])
    if t==0 and s!=1957:plans.extend([('drawer',n,x)for x in (-.09,-.12,-.06)])
    if t==2 and s==41:plans.extend([('lift',j,None)for j in [95,78,68]])
    if t==3 or (t==2 and s!=41):
        dist=np.linalg.norm(current[:,26+col:29+col]-cw[:,0],axis=1)
        separated=np.flatnonzero((dist>.12)&(current[:,6+col]<.5))
        k=int(separated[0]) if len(separated) else n
        plans.extend([('backtrack',k,x)for x in (1.,0.)])
    plans.extend([('prevention',max(8,xc-j),None)for j in (14,20,28,37)])
    if followup:
        if t==2:
            x0=(-45,0,45)[int(sys.argv[1])%3]
            z0=230 if int(sys.argv[1])<3 else 160
            plans=[('basket',95,(x0,y0,z0))for y0 in (0,-25,25)]
        else:plans=[('backtrack',77,0.)]
    for mode,cut,param in plans:
        try:r,tr=trial(mode,cut,param)
        except ValueError as e:
            r=dict(method=mode,cut=cut,param=param,error=str(e)[:80],ok=False)
        log['trials'].append(r)
        if r['ok'] and r['stable']:
            rep,copy=trial(mode,cut,param,tr['act'])
            matched=all(np.array_equal(tr[k],copy[k])for k in tr)
            if rep['ok'] and rep['stable'] and matched:
                r.update(verified=True,prefix=sim.digest(tr['ee']),suffix=sim.digest(tr['act']))
                np.savez_compressed(dest.with_suffix('.npz'),**tr)
        sem.save(dest.with_suffix('.json'),log)
        print(t,s,r,file=sys.__stdout__,flush=True)
        if r.get('verified'):break
if __name__=='__main__':
    if len(sys.argv)==1 or sys.argv[1]=='--followup':
        from cpu import AP,B,cfg
        env=dict(cfg,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        assert env['CUDA_VISIBLE_DEVICES']=='' and env['VK_DRIVER_FILES']=='/dev/null'
        target.mkdir(exist_ok=True)
        ps=[subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),str(k),*sys.argv[1:]],cwd=B/'rpent',env=env)for k in range(len(CASES))]
        print([p.wait()for p in ps],flush=True)
    else:
        try:
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):run(*CASES[int(sys.argv[1])])
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
