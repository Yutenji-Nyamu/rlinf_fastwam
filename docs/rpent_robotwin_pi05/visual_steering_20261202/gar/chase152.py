"""Controlled handoff test. Use stored proposals and teacher candidates, never report these as model wins."""
from pathlib import Path
import json,sys,os,tempfile
from types import SimpleNamespace
H=Path(__file__).resolve().parent
if sys.argv[1]=='check':
    import runmaterial147 as host
    host.env['PYTHONPATH']=str(host.g/'eval152')+':'+host.env['PYTHONPATH']
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2)as ex:
        result=list(ex.map(lambda n:host.call('chase152.py',str(n)),range(5)))
    print('chase-test',result,flush=True)
    assert not any(result)
    sys.exit(0)
sys.path.insert(0,str(H.parent/'eval152'))
import numpy as np
from cabinet_preview75 import api
from reactive142 import Reactive,shutdown
from verify148 import Controller
sim=api()
items=sorted((d for f in H.glob('more152-*.json')for d in json.loads(f.read_bytes())if d['ticket']['route']=='regrasp'),key=lambda d:d['seed'])
r=items[int(sys.argv[2])]
seed=r['seed'];cut=r['ticket']['cut']
with np.load(H/f'more152/{seed}.npz')as z:
    past,tape=z['past'],z['tape']
f,=(H.parent/'one-selection149front').glob(f'rollouts/*/formal/A/seed-{seed}')
ticket=next(x for x in map(json.loads,(f/'reaction.jsonl').read_text().splitlines())if x['outcome']=='rejected')
assert ticket['start']==cut and len(past)==cut
original=np.load(f/f'proposal-{cut:04d}.npy')
ep=sim['restore'](seed)
engine=Reactive(ep.task,ep.env,ep.sub,seed)
calls=[]
def execute(seq):
    for action in seq:
        ep.task.take_action(action.copy(),action_type='qpos')
        engine.observe(action)
def predict(packed):
    req=packed['_collection_request']
    order=target.step-cut
    goals=req['gar']['goals']
    calls.append(dict(delta=order,slots=sorted(x['slot']for x in goals)))
    assert req['gar']['channel']==15
    return dict(request=req,action=tape[order:order+50].copy())
try:
    with tempfile.TemporaryDirectory()as folder:
        target=SimpleNamespace(task=ep.task,env=ep.env,sub=ep.sub,seed=seed,step=cut,out=Path(folder),policy=SimpleNamespace(predict=predict))
        execute(past)
        ctrl=Controller(target,engine);ctrl.channel=15
        def submit(j,proposal):
            gar=ctrl.plan(None,4)
            if j==1:ctrl.ready=ticket['decision']
            req=dict(call=j,noise_seed=j,gar=gar)
            result=ctrl.consider(req,{},dict(request=req,action=proposal),proposal)
            return result[-1]
        act=submit(1,original)
        assert not ctrl.stop(cut+23) and ctrl.stop(cut+24),calls
        execute(act[:24]);target.step+=24
        following=submit(2,tape[24:74])
        trace=[json.loads(s)for s in (target.out/'reaction.jsonl').read_text().splitlines()]
        outcome=[x['outcome']for x in trace]
        assert calls==[dict(delta=0,slots=[12,24]),dict(delta=24,slots=[16,32,48])],calls
        assert outcome==['regenerated','regenerated'],trace
        assert np.array_equal(following,tape[24:74])
        execute(following)
        assert ctrl.recheck==cut+92
        execute(tape[74:])
        initial=bool(ep.task.eval_success)
        for _ in range(200):ep.task.scene.step()
        out=dict(seed=seed,steps=ep.task.take_action_cnt,success=initial,stable=bool(ep.task.check_success()),
                 decisions=calls,exit_mm=trace[0]['attempts'][-1]['metrics']['retreat_mm'],
                 contact=trace[1]['attempts'][-1]['metrics']['contact_end'])
        print('CHASER',out,flush=True)
        (H/f'chase152-{seed}.json').write_text(json.dumps(out))
        ctrl.close()
finally:shutdown()
os._exit(0)
