"""Offline 48k, paired observations. Feed real CPU predictions to the production selection method.
This is a single decision with a physics preview, not an end-to-end episode."""
from pathlib import Path
from types import SimpleNamespace as NS
import json,numpy as np,os,sys,contextlib,io,tempfile
from verify148 import Controller,simulate,reduced
from reactive142 import Preview
from cabinet_preview75 import api

here=Path(__file__).resolve().parent
root=Path(sys.argv[1])
labels={r['mode']:root/'rollouts'/r['label']/'formal/A' for r in json.loads((root/'candidates-all.json').read_bytes()) if r['step']==48000}

def check(sim,path):
    seed=int(path.stem.split('-')[-1])
    with np.load(path)as z:
        decisions=json.loads(str(z['decision']))
        q=z['actions']
        t=int(z['t'])
    assert q.shape[1:]==(3,50,14)
    goals=decisions['goals'];route=decisions['route']
    options=[[],goals,*reduced(route,goals)]
    assert len(options)==len(q)
    with np.load(labels['guided-k0']/f'seed-{seed}'/'executed142.npz')as z:
        past=z['issued14'][:t].astype(float)
        xyz=np.r_[z['object_xyz'][t-1],z['drawer_xyz'][t-1]]
    rows=[]
    for i,rng in enumerate([143,146,1207]):
        world=Preview(sim,seed)
        def query(a,inspect_only=None):
            assert inspect_only is True
            r=simulate(world,past,xyz,a)
            r['success_in_window']=bool(world.ep.task.eval_success)
            return r
        def predict(k):
            x=k['_collection_request']
            assert x['noise_seed']==rng
            j=options.index(x['gar']['goals'])
            return {'action':q[j,i],'request':x}
        with tempfile.TemporaryDirectory(dir=here)as tmp:
            ep=NS(out=Path(tmp),step=t,seed=seed,policy=NS(predict=predict))
            interrupted=decisions['first']<t
            engine=NS(_query=query,plan=lambda *a,**k:[decisions],takeover=lambda *a,**k:[decisions])
            control=Controller(ep,engine)
            control.until=t if interrupted else None
            ask=control.plan(None,4)
            assert not ask['goals']
            req=dict(call=1,noise_seed=rng,gar=ask)
            pack={'_collection_request':req}
            res=predict(pack)
            picked,r,a=control.consider(req,pack,res,res['action'])
            assert r['request']==pack['_collection_request']==picked
            j=options.index(picked['gar']['goals'])
            assert np.array_equal(a,q[j,i])
            trace=json.loads((ep.out/'reaction.jsonl').read_bytes())
            assert trace['extra_calls']==len(trace['attempts'])-1
            rows.append(dict(noise=rng,choice=j,outcome=trace['outcome'],tests=[dict(why=b['why'],**b['metrics'])for b in trace['attempts']]))
    return dict(seed=seed,t=t,route=route,targets=[[a['role']for a in b]for b in options],tests=rows)

def main():
    sim=api()
    for f in sorted(here.glob('pred148-*.npz'))[int(sys.argv[2])::int(sys.argv[3])]:
        out=here/(f.stem.replace('pred','comp')+'.json')
        if out.exists():continue
        with contextlib.redirect_stdout(io.StringIO()):r=check(sim,f)
        print('COMP',r['seed'],[k['choice']for k in r['tests']],flush=True)
        out.write_text(json.dumps(r))
    os._exit(0)
if __name__=='__main__':main()
