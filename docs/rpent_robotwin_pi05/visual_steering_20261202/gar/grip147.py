"""Paired 572 re-observation, with and without the full-open hint. Physics replay."""
import json,os,io,contextlib,sys
from pathlib import Path
import numpy as np
from cabinet_preview75 import api
assert os.environ['CUDA_VISIBLE_DEVICES']==''
root,path,dst=map(Path,sys.argv[1:])
sim=api()
spec=next(x for x in json.loads((root/'candidates-all.json').read_bytes())if x['step']==48000 and x['mode']=='guided-k0')
with np.load(root/'rollouts'/spec['label']/'formal/A/seed-572/executed142.npz')as f:
    auto=f['issued14']
    truth=np.c_[f['object_xyz'],f['drawer_xyz']]
case=json.loads(path.read_bytes())
assert case['seed']==572 and case['t']==241
def evaluate(seq):
    ep=sim['restore'](572)
    err=0
    for i,c in enumerate(auto[:241]):
        ep.task.take_action(c.copy(),action_type='qpos')
        err=max(err,float(abs(sim['points'](ep.task).ravel()-truth[i]).max()))
    assert err==0 and not ep.task.eval_success
    for t,a in enumerate(seq,242):
        ep.task.take_action(a.copy(),action_type='qpos')
        if ep.task.eval_success:return t
    return None
report=[]
for r in case['rows']:
    for kind in ('no','same'):
        a=np.array(r[kind],dtype=auto.dtype)
        assert a.shape==(50,14) and np.isfinite(a).all()
        with contextlib.redirect_stdout(io.StringIO()):
            hit=evaluate(a)
        report.append(dict(seed=572,rng=r['rng'],goal=kind=='same',open_pct=float(a[0,6]*100),success=hit))
        print('pair',report[-1],flush=True)
        dst.with_suffix('.partial').write_text(json.dumps(report))
dst.write_text(json.dumps(report))
os._exit(0)
