"""Replay each first proposal, then the next one solely to measure a post-closure reference."""
import gc,io,json,contextlib,sys,os
from pathlib import Path
import numpy as np
from cabinet_preview75 import api
from route141_contacts import roots
from route141_width import too_wide
from vision110 import finger_joints,release_risk

def snapshot(task,contact):
    return finger_joints(task.robot),int(contact()[0,0])

def scan(sim,seed,f):
    ep=sim['restore'](seed)
    task=ep.task
    contact=sim['touched'](task,[task.object,task.cabinet])
    empty=finger_joints(task.robot)
    points=sim['points']
    out={}
    def replay(t):
        with np.load(f/f'input-{t:04}.npz',allow_pickle=False) as data:
            cmds=data['actions'][:50]
        real=[]
        for q in cmds:
            task.take_action(q.astype(float,copy=True),action_type='qpos')
            real.append(points(task).copy().ravel())
        return real

    positions=replay(0)
    jaw,bits=snapshot(task,contact)
    out['warn']=too_wide(empty,jaw,bits)
    out['contact50']=bits
    out['min50']=round(float(np.min(jaw-empty))*1000,4)
    # Measurement is frozen. The closure below cannot affect the first-block decision.
    positions.extend(replay(50))
    end,after=snapshot(task,contact)
    out['r100']=release_risk(empty,end)
    out['mean100']=round(float(np.mean(end-empty))*1000,4)
    out['contact100']=after
    with np.load(f/'scorer.npz',allow_pickle=False) as ref:
        out['error']=float(np.max(abs(ref['step_xyz_tcp_grip_qpos'][:100,1:7]-positions)))
    if out['warn'] or out['r100']:
        out['jaw_mm']=(np.asarray([empty,jaw,end])*1000).round(3).tolist()
    assert out['error']<1e-5
    return out

if __name__=='__main__':
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    g=Path(sys.argv[1])
    dirs={str(n):d for n,d in roots(g)}
    dirs.update({'44-'+str(r['budget']):g/'guided-selection'/'rollouts'/r['label']/'formal/A'
                 for r in json.loads((g/'guided-selection'/'candidates.json').read_bytes())
                 if r['step']==44000 and r['budget'] in (0,4)})
    sim=api()
    trials=[(int(f.name[5:]),kind,f) for kind,path in dirs.items() for f in path.glob('seed-*')]
    assert len(trials)==768
    skip=set(json.loads(sys.argv[4])) if len(sys.argv)>4 else set()
    trials=[j for j in sorted(trials) if j[1]+'_'+str(j[0]) not in skip]
    for index,(seed,kind,f) in enumerate(trials[int(sys.argv[2])::int(sys.argv[3])]):
        with contextlib.redirect_stdout(io.StringIO()):
            rec=scan(sim,seed,f)
        print('C141 '+json.dumps([kind+'_'+str(seed),rec]),flush=True)
        if index%3==2:gc.collect()
    os._exit(0)
