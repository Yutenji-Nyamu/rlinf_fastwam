"""Headless physical preflight for each proposed correction, with the real issued action tape."""
from cabinet_preview75 import api
from cabinet_teacher75 import avoid,action_plan,change,placement
import json,os,sys,numpy as np
from pathlib import Path
def run(sim,seed,kind,cut,rate):
    p=sim['EVALUATION']/f'cabinet-fixed73-recenter-44500-cabinet-train-origin192-v1/formal/A/seed-{seed}'
    original=action_plan(p)
    ep=sim['restore'](seed)
    task=ep.task
    contacts=sim['touched'](task,[task.object,task.cabinet])
    xyz=sim['points']
    origin=xyz(task).copy()
    for cmd in original[:cut]:task.take_action(cmd.astype(np.float64),action_type='qpos')
    err=float(abs(xyz(task).ravel()-np.load(p/'scorer.npz')['step_xyz_tcp_grip_qpos'][cut-1,1:7]).max())
    bits=int(contacts()[0,0])
    if kind=='align':
        prev=max(c["start"]for c in map(json.loads,(p/'chunks.jsonl').read_text().splitlines())if c["start"]<cut)
        st=ep.env._robot_state(ep.sub)
        remaining=np.load(p/f'input-{prev:04d}.npz')['actions'][cut-prev:]
        assert placement(*xyz(task),st['left_tcp_pose'][:3],origin,st['left_gripper'],bits==3,remaining)=='align'
        cmds=avoid(np.load(p/f'input-{cut:04}.npz')['actions'],task.robot.get_left_arm_real_jointState()[:6])
    else:cmds=change(original,cut,(kind,rate,5 if kind=='carry' else 0))[cut:cut+145]
    peak=np.zeros(14)
    for cmd in cmds:
        task.take_action(cmd.astype(np.float64),action_type='qpos')
        after=ep.env._robot_state(ep.sub)['qpos_target14']
        peak=np.maximum(peak,np.abs(after-cmd))
        if task.eval_success:break
    return dict(bits=bits,native=bool(task.eval_success),step=int(task.take_action_cnt),entry=err,
                command=str(cmd.dtype),target=str(after.dtype),diff=peak.tolist())
if __name__=='__main__':
    sim=api()
    seed,kind,cut,rate=sys.argv[2:]
    output=run(sim,int(seed),kind,int(cut),float(rate))
    (Path(sys.argv[1])/f'{seed}.json').write_text(json.dumps(output))
    os._exit(0)
