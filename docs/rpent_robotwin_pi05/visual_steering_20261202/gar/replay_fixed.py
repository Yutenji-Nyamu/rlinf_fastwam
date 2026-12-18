"""Restore the placement intervention state. Arguments: cabinet-priority, privileged|rgb, seed(s)."""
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
from action_bridge import project
from fixed_policy import Placement,observe
from drawer_tools import functions

def collect(seed,calibration=None):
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

    error_mm=0.
    if calibration is not None:
        from vision107 import DrawerRGB
        camera=json.loads((dr/'initial.json').read_bytes())['camera']
        with np.load(dr/'input-0000.npz') as f:
            tracker=DrawerRGB(f['head'],camera,calibration)
        with np.load(dr/f'input-{start:04d}.npz') as f:
            anchor=tracker.observe(f['head'])['target']
        origin[1]=tracker.initial
        error_mm=float(1000*np.linalg.norm(xyz[1]-anchor))
    def current():
        obs=observe(ep.task,st,xyz,contacts())
        if calibration is not None:obs['xyz'][1]=anchor
        return obs
    obs=current()
    fk,solve=functions(ep.task.robot)
    ctrl=Placement(obs,origin,fk,solve)
    points=[]
    path=[]
    track=[]
    for i in range(1,101):
        prev=ctrl.q.copy()
        cmd=ctrl.step(obs)
        if i==1 or ctrl.revision==i:
            points.append(dict(now=i,anchors=[(t,list(fk('left',q)[:3]))for t,q in ctrl.knots]))
        assert np.array_equal(prev[7:],cmd[7:])
        st,xyz=act(ep,cmd)
        obs=current()
        path.append(cmd.tolist())
        track.append(np.r_[xyz.ravel(),st['left_tcp_pose'][:3],st['left_gripper']].tolist())
        if ep.task.eval_success:break
    return dict(start=start,anchor_error_mm=error_mm,prefix_error=largest,rule=ctrl.rule,revise=ctrl.revision,reason=ctrl.reason,
             release=ctrl.open,won=bool(ep.task.eval_success),commands=path,track=track,tip_knots=points)

if __name__=='__main__':
    if sys.argv[2] not in ("rgb","privileged"):raise ValueError(sys.argv[2])
    cal=json.loads(Path(__file__).with_name("vision107.json").read_bytes())["calibration"] if sys.argv[2]=="rgb" else None
    for seed in sys.argv[3:]:
        print(json.dumps(dict(seed=int(seed),**collect(int(seed),cal)),default=lambda a:a.item()))
