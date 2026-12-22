"""Execute the actual controller and CPU preview process on identical source-action prefixes.
At the cut, serve the frozen 48k proposals from propose148.py. Never route an unmatched request."""
import json, sys, tempfile, os
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from cabinet_preview75 import api
from reactive142 import shutdown
from verify148 import Controller,reduced

m=Path(__file__).resolve().parent
root=Path(sys.argv[1])
label=next(r['label']for r in json.loads((root/'candidates-all.json').read_bytes())
           if r['step']==48000 and r['mode']=='guided-k0')
sim=api()
def exercise(seed,rng,begin):
    folder=root/'rollouts'/label/'formal/A'/f'seed-{seed}'
    with np.load(folder/'executed142.npz')as v:original=v['issued14'].astype(float)
    with np.load(folder/f'input-{begin:04d}.npz')as v:base=v['actions'][:50].astype(float)
    with np.load(m/f'pred148-{seed}.npz')as pred:
        plans=pred['actions'][:,[143,146,1207].index(rng)]
        d=json.loads(str(pred['decision']))
        at=int(pred['t'])
    choices=[[],d['goals'],*reduced(d['route'],d['goals'])]
    def model(packed):
        req=packed['_collection_request']
        assert req['noise_seed']==rng and scene.step==at
        idx=choices.index(req['gar']['goals'])
        return dict(request=req,action=plans[idx].copy())
    ep=sim['restore'](seed)
    with tempfile.TemporaryDirectory(dir=m)as tmp:
        scene=SimpleNamespace(seed=seed,step=0,task=ep.task,env=ep.env,sub=ep.sub,out=Path(tmp),
                              policy=SimpleNamespace(predict=model))
        c=Controller(scene)
        def run(seq):
            for cmd in seq:
                ep.task.take_action(cmd.copy(),action_type='qpos')
                c.record(None,cmd,None)
                scene.step+=1
                if ep.task.eval_success or c.stop(scene.step):break
            assert scene.step==len(c.engine.commands)==ep.task.take_action_cnt
        def ask(current):
            t=scene.step
            req=dict(call=t,noise_seed=rng,gar=c.plan(None,4))
            assert not req['gar']['goals']
            pack={'_collection_request':req}
            r=dict(action=current,request=req)
            picked,reply,cmd=c.consider(req,pack,r,current)
            assert scene.step==t==ep.task.take_action_cnt and picked==reply['request']==pack['_collection_request']
            assert np.array_equal(cmd,reply['action'])
            return picked['gar']['goals'],cmd
        run(original[:begin])
        assert scene.step==begin
        if at>begin:
            goals,cmd=ask(base)
            assert not goals and c.until==at and np.allclose(cmd[:at-begin],original[begin:at],rtol=0,atol=1e-6)
            run(original[begin:at])
        assert scene.step==at
        goals,cmd=ask(plans[0] if at>begin else base)
        trace=[json.loads(x) for x in (scene.out/'reaction.jsonl').read_text().splitlines()]
        assert all(r['decision'].get('reason')!='preview_error' for r in trace)
        run(cmd)
        initial=sim['points'](ep.task)
        row=dict(seed=seed,noise=rng,cut=at,begin=begin,steps=scene.step,success=bool(ep.task.eval_success),
                 log=[r['outcome']for r in trace],chosen=[a['role']for a in goals],
                 reasons=[a['why']for a in trace[-1]['attempts']],
                 distance_mm=round(float(1000*abs(initial[0][:2]-initial[1][:2]).max()),2))
        c.close()
        return row

if __name__=='__main__':
    try:
        seed,rng,t=map(int,sys.argv[2:])
        row=exercise(seed,rng,t)
        (m/f'bridge148-{seed}-{rng}.json').write_text(json.dumps(row))
        print('RUNTIME',row,flush=True)
    finally:shutdown()
    os._exit(0)
