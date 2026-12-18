"""For the original CPU simulation environment. First argument is the existing size-ranking-1207/cabinet-priority directory.
Then pass direct | via | early | delayed | clock | lateral10 | lateral14 | lateral18 plus seed IDs.
"""
from pathlib import Path
import sys, os, json, numpy as np
p=Path(sys.argv[1]).parents[1]
path=p/'ops/cabinet_cpu_replay.py'
api=dict(__name__='__main__',__file__=str(path))
exec(compile(path.read_text().split('if __name__=="__main__":')[0],str(path),'exec'),api)
api['enable']()
ev=api['EVALUATION']
from cabinet_slots import Drawer, advance_world, handle_position
import io, contextlib
def act(ep,cmd):
    with contextlib.redirect_stdout(io.StringIO()):
        ep.task.take_action(cmd.astype(np.float64),action_type='qpos')
    return ep.env._robot_state(ep.sub),api['points'](ep.task)
from action_bridge import compile_targets, Target
from drawer_tools import functions, place_from_centers, give_targets, may_open

def collect(seed,method):
    ep=api['restore'](seed)
    origin=np.array(api['points'](ep.task)).copy()
    dr=ev/'cabinet-placement75-early-36000-cabinet-train-origin192-v1/formal/A'/f'seed-{seed}'
    chunks=list(map(json.loads,(dr/'chunks.jsonl').read_bytes().splitlines()))
    expected=np.load(dr/'scorer.npz')['step_xyz_tcp_grip_qpos']
    contacts=api['touched'](ep.task,[ep.task.object,ep.task.cabinet])
    largest=0.
    for e in chunks:
        if e['route'][0]=='recenter':break
        with np.load(dr/f"input-{e['start']:04d}.npz")as f:
            for i,cmd in enumerate(f['actions'][:e['end']-e['start']],e['start']):
                st,xyz=act(ep,cmd)
                observed=np.r_[xyz.ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],st['left_gripper'],st['right_gripper'],st['qpos_target14']]
                largest=max(largest,float(np.abs(observed-expected[i,1:]).max()))
    else: raise ValueError("No placement trigger")
    assert largest<1e-5 and not ep.task.eval_success
    start=e['start']

    a=np.array(ep.task.robot.get_left_arm_real_jointState()[:6])
    b=np.array(ep.task.robot.get_right_arm_real_jointState()[:6])
    now=np.array(st['left_tcp_pose'])
    obs=dict(left=now,right=st['right_tcp_pose'],L=a,xyz=xyz,grip=[st['left_gripper'],st['right_gripper']],contacts=contacts())
    rule,targets=give_targets(obs,origin)
    if rule not in ('place','release'):
        return dict(start=start,prefix_error=largest,rule=rule,won=None)
    fk,solver=functions(ep.task.robot)
    targets=place_from_centers(targets,obs,fk)
    v,m=compile_targets(targets,dict(left=a,right=b),solver,fk)
    knots=[(0,a)]+[(i+1,v[i,:6])for i in range(len(m))if m[i,0]]
    if method=='direct' and len(knots)>2:knots=[knots[0],knots[-1]]
    release=None
    q=np.array(st['qpos_target14'],float)
    right=q[7:].copy()
    path=[];physical=[];latch=[]
    revise=None
    cabinet=[l.entity for l in ep.task.cabinet.actor.get_links()]
    hits=[]
    for i in range(1,101):
        before=dict(xyz=xyz,left=st['left_tcp_pose'],contacts=contacts())
        can_open=(rule=='release' or i>knots[-1][0]) if method=='clock' else may_open(before)
        if release is None and can_open:release=i
        if (method in ('early','delayed','clock') or method.startswith("lateral")) and release is None and revise is None and len(physical)>=4 and len(knots)>2:
            diff=xyz[0]-xyz[1]
            contact=any(x[0]==i-1 and (x[2]=='left_camera' or x[2].startswith('fl_link'))for x in hits)
            if method.startswith("lateral") and contact and i==16 and contacts()[0,0]==3 and diff[0]<-.1 and abs(diff[0]-(physical[-6][0]-physical[-6][3]))<.015:
                out=int(method[7:])/100.
                revise=i
                fk,solver=functions(ep.task.robot)
                a=np.array(ep.task.robot.get_left_arm_real_jointState()[:6])
                now=np.array(st['left_tcp_pose'])
                obs=dict(left=now,L=a,xyz=xyz)
                front=now.copy();front[1]+=xyz[1,1]-xyz[0,1]-out
                front[2]+=max(0.,.20-diff[2])
                dest=now.copy();dest[:3]+=xyz[1]-xyz[0]+[0.,0.,.085]
                cross=front.copy();cross[0]=dest[0]
                over=dest.copy();over[2]=front[2]
                poses=place_from_centers([Target('left',t,tuple(w))for t,w in zip([10,26,36,46],[front,cross,over,dest])],obs,fk)
                suf=[];qnow=a
                for g in poses:
                    qnow=solver('left',g.pose,qnow)
                    assert np.linalg.norm(fk('left',qnow)[:3]-g.pose[:3])<.001
                    suf.append((i-1+g.step,qnow))
                knots=[(i-1,a)]+suf
            stalled=abs(xyz[0,2]-physical[-4][2])<.003 and i>=knots[-1][0]+(-4 if method=='early' else 4)
            if contact and stalled and np.max(np.abs(diff[:2]))<.025 and diff[2]>=.12 and contacts()[0,0]==3:
                revise=i
                fk,solver=functions(ep.task.robot)
                a=np.array(ep.task.robot.get_left_arm_real_jointState()[:6])
                now=np.array(st['left_tcp_pose'])
                obs=dict(left=now,L=a,xyz=xyz)
                front=now.copy();front[1]-=.055
                drop=now.copy();drop[:3]+=xyz[1]-xyz[0]+[0.,-.033,.085]
                dest=drop.copy();dest[1]+=.033
                poses=place_from_centers([Target('left',t,tuple(w))for t,w in zip([6,15,21],[front,drop,dest])],obs,fk)
                suf=[];qnow=a
                for g in poses:
                    qnow=solver('left',g.pose,qnow)
                    assert np.linalg.norm(fk('left',qnow)[:3]-g.pose[:3])<.001
                    suf.append((i-1+g.step,qnow))
                knots=[(i-1,a)]+suf
        if release is None:
            q[:6]=[np.interp(i,[k[0] for k in knots],[k[1][j]for k in knots]) for j in range(6)]
            q[6]=0.
        else:q[6]=min(1.,(i-release+1)/14)
        assert np.array_equal(right,q[7:])
        st,xyz=act(ep,q.copy())
        path.append(q.copy().tolist());physical.append(np.r_[xyz.ravel(),st['left_tcp_pose'][:3],st['left_gripper']].tolist())
        latch.append(int(contacts()[0,0]))
        for c in ep.task.scene.get_contacts():
            if not c.points: continue
            x,y=(bb.entity for bb in c.bodies)
            if y in cabinet:x,y=y,x
            if x in cabinet and y not in cabinet and not ('table' in y.name.lower() or 'ground' in y.name.lower()):
                hits.append((i,x.name,y.name))
        if ep.task.eval_success:break
    return dict(start=start,prefix_error=largest,release=release,commands=path,track=physical,rule=rule,contact=latch,hits=hits,revise=revise,won=bool(ep.task.eval_success))

if __name__=='__main__':
    mode=sys.argv[2]
    assert mode in ('direct','via','early','delayed','clock','lateral10','lateral14','lateral18')
    for arg in sys.argv[3:]:
        item=collect(int(arg),mode)
        print(json.dumps(dict(seed=arg,mode=mode,**item),default=lambda a:a.item()))
