"""Counterfactuals at the four unsolved placement handoffs. No rendering, no weight changes."""
from cabinet_release75 import action_plan,api
from pathlib import Path
import os,sys,json
import numpy as np

def run(seed):
    sim=api()
    folder=sim['B']/'size-ranking-1207/cabinet-priority'
    src=sim['EVALUATION']/f'cabinet-placement75-route-only-44500-cabinet-train-origin192-v1/formal/A/seed-{seed}'
    trial=folder/f'iteration75/placement75/seed-{seed}'
    record=sim['read'](trial/'chosen.json')
    cut=record['cut']
    teacher=np.load(trial/record['directory']/'issued_teacher.npy')
    actions=action_plan(src)
    orig=np.load(src/'scorer.npz')['step_xyz_tcp_grip_qpos']
    assert len(actions)==len(orig)==700 and len(teacher)==record['stop']-cut
    rows=[]
    for kind in ['as_recorded','arm','jaw','arm_and_jaw','full_teacher']:
        tape=actions[:cut+60].copy()
        n=len(teacher)
        proposal=tape[cut:cut+n]
        if kind=='arm':proposal[:,:6]=teacher[:,:6]
        if kind=='jaw':proposal[:,6]=teacher[:,6]
        if kind=='arm_and_jaw':proposal[:,:7]=teacher[:,:7]
        if kind=='full_teacher':proposal[:]=teacher
        ep=sim['restore'](seed)
        task=ep.task
        err=0.
        for i,cmd in enumerate(tape,1):
            task.take_action(cmd.astype(np.float64),action_type='qpos')
            xyz=sim['points'](task)
            if i<=cut or kind=='as_recorded':
                err=max(err,float(np.abs(xyz.ravel()-orig[i-1,1:7]).max()))
            if task.eval_success:break
        assert err<1.e-5
        if kind=='full_teacher':assert task.eval_success and i==record['stop']
        rows.append(dict(mode=kind,step=i,success=bool(task.eval_success),max_error=err,
                         offset_cm=((xyz[0]-xyz[1])*100).tolist()))
        print(seed,kind,i,task.eval_success,err,flush=True)
    (folder/f'controlled-73/causal77-{seed}.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    run(int(sys.argv[1]))
    os._exit(0)
