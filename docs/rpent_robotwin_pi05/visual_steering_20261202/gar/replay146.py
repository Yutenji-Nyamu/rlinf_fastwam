"""One-coordinate diagnostic replays. Never reuse them as official model episodes."""
from pathlib import Path
import json, os, sys, contextlib, io, gc
import numpy as np

def exercise(sim, root, labels, job):
    step, seed, variant = job
    def get(mode):
        folder=root/'rollouts'/labels[step,mode]/'formal/A'/f'seed-{seed}'
        with np.load(folder/'executed142.npz',allow_pickle=False) as f:
            return f['issued14'].copy(),np.c_[f['object_xyz'],f['drawer_xyz']],f['known14']
    auto,ref,_ = get('guided-k0')
    guided,other,mask = get('reactive')
    if variant=='early':
        t=int(np.flatnonzero(mask[:,6])[0])
        assert np.array_equal(auto[:t],guided[:t])
        q,truth=auto,ref
        new=float(guided[t,6])
    elif variant=='full':
        t=int(np.flatnonzero(mask[:,6])[0])
        q,truth=guided,other
        new=1.
    else:
        raise ValueError(variant)
    before=float(q[t,6])
    ep=sim['restore'](seed)
    task=ep.task
    touch=sim['touched'](task,[task.object,task.cabinet])
    error=0.
    q[t,6]=new
    reached=None
    for i,cmd in enumerate(q[:t+51]):
        if i==t:
            p,drawer=sim['points'](task)
            diff=p-drawer
            start=dict(mm=np.round(1000*diff,2).tolist(),contact=int(touch()[0,0]))
        task.take_action(cmd.copy(),action_type='qpos')
        if i<t:
            error=max(error,float(np.abs(sim['points'](task).ravel()-truth[i]).max()))
            assert not task.eval_success
        if task.eval_success:
            reached=i+1
            break
    assert error<1e-5
    p,drawer=sim['points'](task)
    return dict(step=step,seed=seed,kind=variant,t=t+1,before=before,new=new,pre=start,prefix_error_m=error,
                success_at=reached,checked_through=i+1,end_mm=np.round(1000*(p-drawer),2).tolist())

if __name__=='__main__':
    from cabinet_preview75 import api
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    root=Path(sys.argv[1])
    labels={(e['step'],e['mode']):e['label'] for e in json.loads((root/'candidates-all.json').read_bytes())}
    runs=[(w,i,'early') for w,i in [(48000,572),(50000,572),(45000,733),(50000,1272),(50000,1809)]]
    runs.extend((w,1891,'full')for w in (45000,48000,50000))
    sim=api()
    for job in runs[int(sys.argv[2])::int(sys.argv[3])]:
        with contextlib.redirect_stdout(io.StringIO()):
            out=exercise(sim,root,labels,job)
        print('CHECK146 '+json.dumps(out),flush=True)
        gc.collect()
    os._exit(0)
