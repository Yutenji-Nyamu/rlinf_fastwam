"""Factual handoff geometry. No lookahead labels are fed to the policy."""
from pathlib import Path
import numpy as np
import json,sys,contextlib,gc,io,os
m=Path(__file__).resolve().parent
def at(sim,seed,cmds):
    ep=sim['restore'](seed)
    task=ep.task
    touch=sim['touched'](task,[task.object,task.cabinet])
    history=[]
    def add():
        r=ep.env._robot_state(ep.sub)
        history.append(np.r_[sim['points'](task).ravel(),r['left_tcp_pose'][:3],r['right_tcp_pose'][:3],
                             r['left_gripper'],r['right_gripper'],touch()[0,0]])
    add()
    for cmd in cmds:
        task.take_action(cmd.copy(),action_type='qpos')
        add()
    return np.array(history)
def jobs(sel):
    for f in sorted((m/'tapes').glob('*.npz')):
        with np.load(f)as z:
            row=json.loads(str(z['meta']))
            yield f.stem,row['seed'],z['commands'][:row['job']['cut']]
    specs=json.loads((sel/'candidates-all.json').read_bytes())
    s=next(x for x in specs if x['step']==48000 and x['mode']=='guided-k0')
    for p in sorted((sel/'rollouts'/s['label']/'formal/A').glob('seed-*/executed142.npz')):
        seed=int(p.parent.name[5:])
        with np.load(p)as z:yield 'test-'+str(seed),seed,z['issued14'][:150]
if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api()
    for i,(k,s,c)in enumerate(jobs(Path(sys.argv[1]))):
        if i%int(sys.argv[3])!=int(sys.argv[2]):continue
        with contextlib.redirect_stdout(io.StringIO()):x=at(sim,s,c)
        np.save(m/'contacts148'/(k+'.npy'),x)
        gc.collect()
    os._exit(0)
