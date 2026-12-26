"""Closed-loop failure recovery: same prefix, teacher suffix, retained only after settling."""
from pathlib import Path
import sys,os,json,subprocess,traceback
Z=Path(__file__).resolve().parent
M=Z.parent;G=M.parent
sys.path.insert(0,str(M))
OUT=Z/'repairs';OUT.mkdir(exist_ok=True)
read=lambda f:json.loads(f.read_bytes())

def recover_one(row):
    import numpy as np
    from cabinet_preview75 import api
    from planner119 import Arm
    from route141_replay import recover
    sim=api(); cal=read(G/'eval143/calibration119.json')
    step,c,seed=row['step'],row['ch'],row['seed']
    root=next((G/'handoff174/style-selection159/rollouts').glob(f'style{c}-*-reactive-{step}-*/formal/A'))
    name=f'{step}-{c}-{seed}'
    with np.load(root/f'seed-{seed}/executed142.npz')as z:
        tape=z['issued14'].astype(float);o=z['object_xyz']
        ref=z['qpos_target14']
    cut=row['first'][0][1]
    route=row['first'][0][2]
    if route=='review':
        cut=row['first'][0][0] if row['stable_lift'] else cut
        route='place' if row['stable_lift'] else 'regrasp'
    def test(at,method,axis='x',tilt=False):
        ep=sim['restore'](seed)
        task=ep.task;origin=sim['points'](task).copy()
        traj=[];q=[];state=[]
        def observe():
            st=ep.env._robot_state(ep.sub)
            q.append(st['qpos_target14'].copy())
            state.append(np.r_[sim['points'](task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],st['left_gripper'],st['right_gripper']])
        observe()
        old=task.take_action
        def capture(a,*args,**kwargs):
            traj.append(a.copy());old(a,*args,**kwargs);observe()
        task.take_action=capture
        for a in tape[:at]:capture(a.copy(),action_type='qpos')
        err=float(max(abs(np.asarray(q)[1:]-ref[:at]).max(),abs(np.asarray(state)[1:,:3]-o[:at]).max()))
        assert err<1e-5,err
        assert not task.eval_success
        if method=='open':
            changed=tape[at:at+60].copy();changed[0,6]=1
            for a in changed:
                capture(a.copy(),action_type='qpos')
                if task.eval_success:break
            result={'stages':[[at,'open']]}
        else:
            t=dict(cut=at,first=at,route=method,reason=row['first'][0][3])
            try:result=recover(ep,sim,Arm(task.robot,'left'),origin,t,cal,tape[at:],axis,tilt)
            except ValueError as e:result={'stop':str(e)[:46]}
        ok=bool(task.eval_success)
        for _ in range(200):task.scene.step()
        hold=bool(task.check_success())
        data=dict(seed=seed,step=step,ch=c,cut=at,route=method,axis=axis,tilt=tilt,err=err,ok=ok,hold=hold,n=len(traj),stages=result.get('stages'),stop=result.get('stop'))
        if ok and hold:
            key=name+'-'+method
            np.savez_compressed(OUT/(key+'.npz'),commands=traj,q=q,world=state,meta=json.dumps(data))
        return data
    trial=[]
    if row['stable_lift']:
        choices=[(cut,'place','x',False),(cut,'place','x',True),(max(100,cut-30),'place','x',True),(max(100,cut-50),'place','x',False),(max(100,cut-70),'place','x',True)]
        if route=='release':
            choices.insert(0,(row['open']-1,'open','x',False))
    else:
        early=max(25,row['close']-12)
        choices=[(cut,route,'x',False),(cut,route,'y',False),(cut,route,'y',True),(early,'prevent','x',False),(early,'prevent','y',False)]
    if 'selected' in row:
        best=row['selected']
        choices=[(best['cut'],best['route'],best['axis'],best['tilt'])]
    for opt in choices:
        trial.append(test(*opt))
        (OUT/(name+'.json')).write_text(json.dumps(trial))
        if trial[-1]['ok'] and trial[-1]['hold']:break
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='test':
        try:recover_one(json.loads(sys.argv[2]));os._exit(0)
        except Exception:traceback.print_exc();os._exit(1)
    import runmaterial147 as host
    from concurrent.futures import ThreadPoolExecutor
    assert host.env['CUDA_VISIBLE_DEVICES']=='' and host.env['VK_DRIVER_FILES']=='/dev/null'
    def run(r):
        name=f"{r['step']}-{r['ch']}-{r['seed']}"
        if list(OUT.glob(name+'-*.npz')):return 0
        with (OUT/(name+'.log')).open('a') as f:
            rc=subprocess.call([host.AP,'-Bu',__file__,'test',json.dumps(r)],cwd=host.B/'rpent',env=host.env,stdout=f,stderr=f)
        print(name,rc,flush=True)
        return rc
    tasks=read(Z/'fail.json')['failed']
    if '--selected' in sys.argv:
        selected={(r['ch'],r['seed']):r['trials'][-1]for r in read(Z/'repair180_cases.json')['failed']}
        for r in tasks:r['selected']=selected[r['ch'],r['seed']]
    with ThreadPoolExecutor(7)as pool:assert not any(list(pool.map(run,tasks)))
