"""Recover physical finger contacts by replaying the actually issued commands, CPU only."""
from pathlib import Path
import sys,os,numpy as np,json,contextlib,gc,io
from cabinet_preview75 import api
from cabinet_slots import handle_position

def restore_one(sim,path,seed):
    with np.load(path/'scorer.npz',allow_pickle=False) as f:
        ref=f['step_xyz_tcp_grip_qpos']
    ep=sim['restore'](seed)
    t=ep.task
    probe=sim['touched'](t,[t.object,t.cabinet])
    handle0=handle_position(t)
    origin=sim['points'](t)
    rows=[]; err=0.; hd=0.
    for start in range(0,min(len(ref),300),50):
        with np.load(path/f'input-{start:04}.npz',allow_pickle=False) as f:
            cmds=f['actions'][:min(len(ref)-start,50)]
        for cmd in cmds:
            t.take_action(cmd.astype(np.float64),action_type='qpos')
            st=ep.env._robot_state(ep.sub)
            xy=sim['points'](t)
            observed=np.r_[xy.ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],
                           st['left_gripper'],st['right_gripper'],st['qpos_target14']]
            err=max(err,float(np.abs(observed-ref[len(rows),1:]).max()))
            if (len(rows)+1)%50==0:
                hd=max(hd,float(np.linalg.norm(handle_position(t)-handle0-(xy[1]-origin[1]))))
            bits=probe()
            rows.append(int(bits[0,0])+4*int(bits[1,1]))
    assert err<1e-5 and len(rows)==min(len(ref),300),(seed,err,len(rows))
    return dict(handle=handle0.tolist(),bar_error=hd,max_error=err,contacts=bytes(rows).hex())

if __name__=='__main__':
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    root=Path(sys.argv[1])/'guided-selection'
    sim=api()
    specs=json.loads((root/'candidates.json').read_bytes())
    jobs=[]
    for spec in specs:
        if spec['step']==44000 and spec['budget'] in (0,4):
            d=root/'rollouts'/spec['label']/'formal/A'
            for path in sorted(d.glob('seed-*')):
                jobs.append((int(path.name[5:]),spec['budget'],path))
    jobs.sort()
    for seed,k,path in jobs[int(sys.argv[2])::int(sys.argv[3])]:
        with contextlib.redirect_stdout(io.StringIO()):
            r=restore_one(sim,path,seed)
        print('C139 '+json.dumps([f'{seed}_{k}',r]),flush=True)
        gc.collect()
    os._exit(0)
