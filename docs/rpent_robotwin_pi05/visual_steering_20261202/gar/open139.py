"""Single-jaw intervention on the missed trajectories. No model calls after an intervention."""
from cabinet_preview75 import api
import numpy as np, os,sys,io,contextlib,gc,json
from pathlib import Path

def one(sim,folder,seed):
    root=folder/f'seed-{seed}'
    truth=np.load(root/'scorer.npz')['step_xyz_tcp_grip_qpos']
    cmds=np.concatenate([np.load(root/f'input-{j:04}.npz')['actions'][:50] for j in range(0,300,50)]).astype(float)
    opening=np.flatnonzero(cmds[200:,6]>.05)
    if not len(opening):return dict(reason='no_open')
    cut=200+int(opening[0])
    ep=sim['restore'](seed)
    task=ep.task
    probe=sim['touched'](task,[task.object,task.cabinet])
    err=0.
    for i,a in enumerate(cmds[:cut]):
        task.take_action(a.copy(),action_type='qpos')
        err=max(err,float(np.abs(sim['points'](task).ravel()-truth[i,1:7]).max()))
    assert not task.eval_success and err<1e-5
    obj,goal=sim['points'](task)
    both=int(probe()[0,0])
    dx=float(np.abs(obj[:2]-goal[:2]).max())
    dz=float(obj[2]-goal[2])
    ready=bool(both==3 and dx<=.025 and .007<dz<.12)
    a=cmds[cut].copy()
    a[6]=1.
    task.take_action(a,action_type='qpos')
    instant=bool(task.eval_success)
    at_accept=int(probe()[0,0])
    for _ in range(200):
        task.robot.set_gripper(1.,'left')
        task.scene.step()
    final=sim['points'](task)
    return dict(still_valid=bool(task.check_success()),at_accept=at_accept,after=int(probe()[0,0]),
                delta_mm=np.round(1000*(final[0]-final[1]),2).tolist(),first=cut+1,xy_mm=round(dx*1000,3),height_mm=round(dz*1000,3),contact=both,
                old=round(float(cmds[cut,6]),5),max_error=err,ready=ready,success=instant)

if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    root=Path(sys.argv[1])/'guided-selection'
    specs={(c['step'],c['budget']):c['label'] for c in json.loads((root/'candidates.json').read_bytes())}
    sim=api()
    for step,k,seed,*_ in rows[int(sys.argv[2])::int(sys.argv[3])]:
        with contextlib.redirect_stdout(io.StringIO()):
            rec=one(sim,root/'rollouts'/specs[step,k]/'formal/A',seed)
        print('C139 '+json.dumps([f'{step}_{k}_{seed}',rec]),flush=True)
        gc.collect()
    os._exit(0)
