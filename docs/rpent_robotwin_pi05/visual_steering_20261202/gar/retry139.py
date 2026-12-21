"""Isolate control changes from the first relevant decision. CPU physics, 300-step primary readout."""
from cabinet_preview75 import api
from cabinet_judge75 import carry_risk
import numpy as np
import json,sys,contextlib,io,os,gc
from pathlib import Path

def run(sim,seed,case,cut,variant):
    src=case/f'seed-{seed}'
    truth=np.load(src/'scorer.npz')['step_xyz_tcp_grip_qpos']
    cmds=np.concatenate([np.load(src/f'input-{j:04}.npz')['actions'][:50] for j in range(0,300,50)]).astype(float)
    tape=cmds.copy()
    if variant=='open':
        tape[cut:,6]=1.
    if variant=='stay_and_open':
        tape[cut:,:6]=tape[cut-1,:6]
        tape[cut:,6]=1.
    if variant=='keep_handle':
        tape[cut:,7:]=tape[cut-1,7:]
    if variant in ('slow','slow_left'):
        # Slow down only the current proposal. The last half has yet to be issued.
        for j in range(7 if variant=='slow_left' else 14):
            tape[cut:,j]=np.interp(np.arange(1,101)/2,np.arange(51),cmds[cut-1:cut+50,j])
    ep=sim['restore'](seed)
    task=ep.task
    origin=sim['points'](task).copy()
    touch=sim['touched'](task,[task.object,task.cabinet])
    poses=[origin];held=[];err=0.;success=None
    for t,cmd in enumerate(tape,1):
        task.take_action(cmd.copy(),action_type='qpos')
        xyz=sim['points'](task).copy()
        poses.append(xyz)
        held.append(int(touch()[0,0]))
        if t<=cut or variant=='original':
            err=max(err,float(np.abs(xyz.ravel()-truth[t-1,1:7]).max()))
        if task.eval_success:
            success=t
            break
    a=np.asarray(poses)
    assert err<1e-5
    risk=None
    if variant=='original':
        risk=carry_risk(a[:cut+51],cut,cmds[cut:cut+50,6],False)
    return dict(seed=seed,cut=cut,variant=variant,changed=int(np.count_nonzero(cmds!=tape)),
        max_object_error=err,alert=risk,first_success=success,
        first_loss=next((j+1 for j in range(cut,len(held)) if held[j]!=3),None),
        final_xy_mm=(1000*(a[-1,0,:2]-a[-1,1,:2])).round(2).tolist(),
        drawer_mm=round(float(1000*(a[0,1,1]-a[-1,1,1])),2))

if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    dirs={int(k):Path(d)for k,d in json.loads(sys.argv[1]).items()}
    sim=api()
    cases=[(223,4,250,['original','open','stay_and_open']),
           (1873,4,200,['original','keep_handle']),
           (1519,0,200,['original','slow','slow_left'])]
    seed,k,cut,variants=cases[int(sys.argv[2])]
    for v in variants:
        with contextlib.redirect_stdout(io.StringIO()):
            row=run(sim,seed,dirs[k],cut,v)
        print('R139 '+json.dumps(row,default=lambda x:x.item()),flush=True)
        gc.collect()
    os._exit(0)
