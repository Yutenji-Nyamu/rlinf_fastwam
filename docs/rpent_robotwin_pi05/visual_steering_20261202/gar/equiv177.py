"""Check the frozen bypass on logged inputs and the shared controller. Only immutable 50-step proposals."""
from observations177 import np,O,M,json,time,os
from geometry177 import route,choose
import sys,collections
from types import SimpleNamespace
from pathlib import Path
from verifycases176 import Sink,module,plan_of
def branch(row,plan,controller,skip):
    def forbidden(*args,**kwargs):
        raise AssertionError('Unexpected preview or new prediction on a bypassed row')
    sink=Sink()
    decision={'route':'continue'} if skip else row['decision']
    engine=SimpleNamespace(plan=lambda a,budget:[decision],_query=forbidden)
    ep=SimpleNamespace(seed=row['seed'],policy=SimpleNamespace(predict=forbidden),out=sink)
    c=controller(ep,engine)
    c.channel=5;c.begin=row['start']
    req=dict(call=row['call'],noise_seed=row['noise'],gar=plan_of('proposal'))
    packed={}
    out=c.consider(req,packed,None,plan)
    x=json.loads(sink.raw)
    assert x['outcome']==row['outcome']=='autonomous' and x['stop']==row['stop']
    assert x['executed_goals']==row['executed_goals'] and x['attempts']==row['attempts']==[]
    assert np.array_equal(out[2],plan)
    return c.recheck,c.after_clear,c.until,out[0],packed,x['stop'],x['outcome']
def check(tag,directory):
    controller=module(M.parent/'eval174ext/verify148.py','regression').Controller50
    h=M.parent/directory
    with np.load(O/f'{tag}.npz')as data:
        q,l,o,z=(data[k] for k in ['q','left','obs','z'])
    w=np.load(O/f'{tag}_patch.npy')
    wait,lift=choose(q,l,o,w)
    skip=(wait|lift)&(z[:,9]!='1')
    pos=0;calls=0;reasons=collections.Counter();timings=[];n=0
    for s in json.loads((h/'selected152.json').read_bytes()):
        for f in sorted((h/'rollouts'/s['label']/'formal/A').glob('seed-*/reaction.jsonl')):
            rgb0=cam=None
            for row in map(json.loads,f.read_text().splitlines()):
                if (row['attempts'] and row['attempts'][0]['mode']=='fresh') or row['decision']['route']=='reacquire':continue
                i=pos;pos+=1
                assert [str(row['seed']),str(row['start']),s['label'].split('-')[4],str(s['channel'])]==z[i,:4].tolist()
                if not skip[i]:continue
                reasons[row['decision']['route']]+=1
                a=branch(row,q[i,1:],controller,False)
                assert branch(row,q[i,1:],controller,True)==a
                calls+=1
                # Independently run the raw-RGB function on a deterministic subset and the tricky cases.
                if i%41 and not (row['seed']==70 and row['start']==150):continue
                if rgb0 is None:
                    cam=json.loads((f.parent/'initial.json').read_bytes())['camera']
                    with np.load(f.parent/'input-0000.npz')as r:rgb0=r['head']
                with np.load(f.parent/('input-%04d.npz'%row['start']))as r:
                    head=r['head'];wrist=r['wrists'][0];state=r['state'];plan=r['actions']
                assert np.array_equal(plan,q[i,1:])
                t=time.perf_counter()
                name=route(rgb0,head,cam,wrist,state,plan)
                timings.append((time.perf_counter()-t)*1000)
                assert name==('hold' if wait[i] else 'lift')
                n+=1
    assert calls==skip.sum() and pos==len(q)
    return dict(checked=calls,different=0,prior_routes=dict(reasons),direct=n,direct_ms=np.percentile(timings,[50,95]).round(3).tolist())
if __name__=='__main__':
    os.nice(15)
    ok={}
    for tag,name in [('panel','handoff170/style-selection159'),('prior','style-selection152/extension154'),('early','style-selection152')]:
        ok[tag]=check(tag,name)
        print(tag,ok[tag],flush=True)
    (O/'controller177.json').write_text(json.dumps(ok))
