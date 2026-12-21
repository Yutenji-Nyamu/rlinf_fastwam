"""Native CPU bridge. No winning label, episode id or future state is passed to the controller."""
import numpy as np
import json,sys,contextlib,io,gc,os
from pathlib import Path
from scipy.spatial.transform import Rotation
from chain110 import Carry
from route141_tilt import HighTilt
from drawer_tools import functions
from fixed_policy import observe
from prefix114 import sparse_open
from route140_retry import reset_grasp, relocate
from planner119 import Arm
from route141 import choose,local

def recover(ep,sim,arm,origin,ticket,cal,proposed,axis='x',tilt=False):
    """Run from a verified, freshly observed prefix; the caller owns the live/copy simulator."""
    task=ep.task
    probe=sim['touched'](task,[task.object,task.cabinet])
    assert task.take_action_cnt==ticket['cut']
    route=ticket['route']
    def now():
        return observe(task,ep.env._robot_state(ep.sub),sim['points'](task),probe())
    start=now()
    q=start['q'].copy()
    out=dict(first_step=ticket['cut']+1,stages=[],reason=ticket['reason'])
    def stage(name):
        out['stages'].append([task.take_action_cnt,name])
    def send(action):
        if task.take_action_cnt>=700:raise ValueError('budget')
        q[:]=action
        task.take_action(q.copy(),action_type='qpos')
    def move(goal,n):
        left=q[:7].copy()
        for j in range(1,n+1):send(np.r_[left+(goal-left)*(j/n),q[7:]])
    def success():
        obj,drawer=sim['points'](task)
        return dict(out,steps=task.take_action_cnt,success=bool(task.eval_success),
                    delta_mm=(1000*(obj-drawer)).round(2).tolist())

    if route=='release':
        if local(route,start,origin)!='release':return dict(out,stop='not_ready')
        a=proposed[ticket['cut']-ticket['first']].copy()
        out['jaw']=round(float(a[6]),4)
        a[6]=1.
        stage('full_open')
        send(a)
        result=success()
        return result
    if route in ('prevent','regrasp'):
        stage('clear')
        release,pose=reset_grasp(q,start['left'])
        move(release,12)
        up=arm.solve(pose,q[:6])
        if up is None:return dict(out,stop='retreat')
        move(np.r_[up,1.],12)
        fresh=now()
        obj=fresh['xyz'][0]
        tip=fresh['left'].copy()
        # Re-estimate the object axes after opening the jaws and clearing the site.
        orientation=Rotation.from_quat(np.roll(task.object.get_pose().q,-1)).as_matrix()
        u=orientation[:,int(np.argmin(abs(orientation[2])))]
        a=np.arctan2(u[1],u[0])+(np.pi/2 if axis=='y' else 0.)
        choices=[Rotation.from_rotvec([0.,0.,a+d])*Rotation.from_rotvec([0.,np.pi/2,0.]) for d in (0.,np.pi)]
        cur=Rotation.from_quat(np.roll(tip[3:],-1))
        tip[3:]=np.roll(min(choices,key=lambda r:(r*cur.inv()).magnitude()).as_quat(),1)
        event=relocate(arm,q,tip,obj,.759-obj[2])
        if event is None:return dict(out,stop='relocate')
        stage('retry')
        (_,_,high),(_,_,low),(_,_,opened),(_,_,closed)=event
        move(np.r_[high,opened],16)
        move(np.r_[low,opened],16)
        move(np.r_[low,opened],2)
        move(np.r_[low,closed],14)
        stage('lift')
        move(np.r_[high,closed],20)
        f=now()
        rise=f['xyz'][0,2]-obj[2]
        out.update(axis=axis,rise_mm=round(1000*float(rise),2),bits=int(f['contacts'][0,0]))
        if rise<.08 or out['bits']!=3:return dict(out,stop='lift')
    if local(route,now(),origin)=='pull':
        stage('pull')
        ref=np.zeros((193,14))
        ref[[105,118,184],7:13]=np.asarray(cal['right'])
        right=sparse_open(task.robot,now()['xyz'][1,0],cal['ref_x'],ref,3)
        start=q[7:].copy()
        for i,b in enumerate(right):
            q[7:]=b
            if i<52:
                t=(i+1)/52
                q[7:13]+=start[:6]*(1-t*t*(3-2*t))
            send(q)
        out['drawer_mm']=round(1000*float(origin[1,1]-now()['xyz'][1,1]),2)
    obs=now()
    if local(route,obs,origin) not in ('center','release','lower'):
        return dict(out,stop=local(route,obs,origin))
    ctrl=(HighTilt if tilt else Carry)(obs,origin,*functions(task.robot))
    for _ in range(min(120,700-task.take_action_cnt)):
        phase=local('place',obs,origin)
        if not out['stages'] or out['stages'][-1][1]!=phase:stage(phase)
        send(ctrl.step(obs))
        obs=now()
        if task.eval_success:break
        # CPU probe: predict a failed handoff from geometry while trying to release.
        # A centered but still elevated object staying by the open hand is caught.
        if ctrl.open and ctrl.i-ctrl.open>=19:
            break
    obj,drawer=obs['xyz']
    gap=np.linalg.norm(obj-obs['left'][:3])
    out.update(aperture=round(float(obs['grip'][0]),3),contact=int(probe()[0,0]),
               distance=round(1000*float(gap),2),opened=ctrl.open,revision=ctrl.reason,
               jam=bool(gap<.05 and obj[2]-drawer[2]>.10 and obs['grip'][0]>.85
                    and ctrl.open and ctrl.i-ctrl.open>=19))
    return success()

def trial(sim,d,seed,ticket,cal,axis='x',tilt=False):
    f=d/f'seed-{seed}'
    ep=sim['restore'](seed)
    start=sim['points'](ep.task).copy()
    arm=Arm(ep.task.robot,'left')
    with np.load(f/'scorer.npz') as data:
        reference=data['step_xyz_tcp_grip_qpos'][:ticket['cut'],1:7].copy()
    n=ticket['first']
    cmds=[np.load(f/f'input-{t:04}.npz')['actions'][:50].astype(float) for t in range(0,n+1,50)]
    error=0.
    for i,cmd in enumerate(np.concatenate(cmds)[:ticket['cut']]):
        ep.task.take_action(cmd.copy(),action_type='qpos')
        error=max(error,float(abs(sim['points'](ep.task).ravel()-reference[i]).max()))
    assert error<1e-5
    try:
        row=recover(ep,sim,arm,start,ticket,cal,cmds[-1],axis,tilt)
    except ValueError as exc:
        row=dict(stop=str(exc)[:70])
    if (ticket['route']=='release' and 'jaw' in row) or tilt:
        for _ in range(200):
            ep.task.robot.set_gripper(1.,'left')
            ep.task.scene.step()
        row['hold']=bool(ep.task.check_success())
        row['after_bits']=int(sim['touched'](ep.task,[ep.task.object,ep.task.cabinet])()[0,0])
    row['error']=error
    return row

if __name__=='__main__':
    from cabinet_preview75 import api
    from route141_contacts import roots
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    g=Path(sys.argv[1])
    folders={str(n):d for n,d in roots(g)}
    folders.update({'44-'+str(r['budget']):g/'guided-selection'/'rollouts'/r['label']/'formal/A'
                    for r in json.loads((g/'guided-selection'/'candidates.json').read_bytes())
                    if r['step']==44000 and r['budget'] in (0,4)})
    tickets=json.loads(sys.argv[4])
    cal=json.loads(sys.argv[5])
    sim=api()
    for key,ticket in list(tickets.items())[int(sys.argv[2])::int(sys.argv[3])]:
        n,seed=key.split('_')
        with contextlib.redirect_stdout(io.StringIO()):
            probes=[]
            def preview(notification,axis,tilt):
                probe=trial(sim,folders[n],int(seed),notification,cal,axis,tilt)
                probes.append(probe)
                return {name:probe[name] for name in ['jam','opened','contact','stop'] if name in probe}
            action=choose(ticket,preview)
            row=dict(action=action,probes=probes)

        print('C141 '+json.dumps([key,row],default=lambda x:x.item()),flush=True)
        gc.collect()
    os._exit(0)
