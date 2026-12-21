"""CPU-only replay of archived observations. No simulation command comes from GAR142."""
from collections import Counter
import json
from pathlib import Path
import os,sys
import numpy as np


def verify(root):
    from cabinet_preview75 import api
    sim=api()
    from eval142_planner import Planner
    from gar_policy119 import unpack
    d=root/'guided-selection'
    spec=next(s for s in json.loads((d/'candidates.json').read_bytes())if s['step']==44000 and s['budget']==4)
    out=dict(old_fixture_step=44000,windows=0,states=0,plans=0,max_xyz_error=0.,cases={})
    phases=Counter()
    for seed in (553,61,1258,1176,1008,563,1519,1873):
        folder=d/'rollouts'/spec['label']/'formal/A'/f'seed-{seed}'
        init=json.loads((folder/'initial.json').read_bytes())
        ep=sim['restore'](seed)
        ep.step=0
        ep.meta=init['camera']
        ep.goal=init['goal']
        planner=Planner(ep)
        saved=np.load(folder/'scorer.npz')['step_xyz_tcp_grip_qpos']
        active=[]
        state=ep.env._robot_state(ep.sub)
        for row in map(json.loads,(folder/'chunks.jsonl').read_bytes().splitlines()):
            assert row['start']==ep.step
            with np.load(folder/f'input-{ep.step:04}.npz')as f:
                data=dict(robot_state=state,views=dict(head=dict(rgb=f['head'])))
                acts=f['actions'][:row['end']-row['start']]
            plan=planner.plan(data,4)
            phases[plan['phase']]+=1
            active.append([plan['phase'],plan['progress_pct'],
                           [[v['slot'],v['role']]for v in plan['goals']]])
            for k in range(5):
                os.environ['GAR_BUDGET']=str(k)
                req=dict(task='put_object_cabinet',gar=dict(plan,budget=k,goals=plan['goals'][:k]))
                unpack([req])
                out['plans']+=1
            out['windows']+=1
            for cmd in acts:
                ep.task.take_action(cmd.astype(float),action_type='qpos')
                ep.step+=1
                state=ep.env._robot_state(ep.sub)
                xyz=sim['points'](ep.task)
                err=float(np.max(abs(xyz.ravel()-saved[ep.step-1,1:7])))
                out['max_xyz_error']=max(err,out['max_xyz_error'])
                assert err<1e-5
                planner.record(state,cmd,xyz)
                out['states']+=1
        out['cases'][str(seed)]=active[:6]
        del planner,ep
    out['phases']=dict(phases)
    return out


if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    print('REPLAY142',json.dumps(verify(Path(sys.argv[1]))),flush=True)
