"""Time original and accelerated decision on identical archived actions and matched native states."""
import sys,json,os,io,contextlib,time,statistics as st
from pathlib import Path
H=Path(__file__).resolve().parent
S=H.parent/'style-selection152'
D=H/'rule-samples155'
read=lambda f:json.loads(f.read_bytes())
if sys.argv[1] in ('start','check'):
    import runmaterial147 as host
    from concurrent.futures import ThreadPoolExecutor
    D.mkdir(exist_ok=True)
    host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
    with ThreadPoolExecutor(4)as pool:
        assert list(pool.map(lambda i:host.call('prove155.py',str(i),'4'),range(4)))==[0]*4
    sys.exit()
import numpy as np
from cabinet_preview75 import api
import rules155,reactive142 as native
from verify148 import verdict
sim=api()
engine=Path(native.__file__)
e,c=rules155.change(engine.read_text(),(engine.parent/'verify148.py').read_text())
compile(c,'controller','exec')
scope=dict(vars(native))
exec(compile(e,'proposal','exec'),scope)
def sample():
    rows=read(H/'time155-44000.json')
    chosen=[]
    for route in ('expired','missed','continue','regrasp','place'):
        found=set()
        for row in rows:
            k,seed,ok,t,result,who,why,tm,lost,num,jaw,late,veto,prior,blocked=row
            if t<50 or seed in found or why in ('fresh_after_clear','not_lifted','preview_error'):continue
            keep={'expired':late and not lost,'missed':who=='review'and why=='wide'and not lost,
                'continue':who=='continue'and ok,'regrasp':jaw>0 and not late,'place':who=='place' and result=='regenerated'}
            if not keep[route]:continue
            chosen.append((k,seed,t,route));found.add(seed)
            if len(found)==(6 if route in ('expired','missed')else 3):break
    return chosen
def run(k,seed,t,category):
    name=f'{k}-{seed}-{t}'
    folder=Path(next(e['out']for e in read(S/'runtime-global_step_44000/plan.json')['entries']if e['budget']==k))/f'seed-{seed}'
    with np.load(folder/'executed142.npz')as z:
        past=z['issued14'][:t].astype(float)
        xyz=np.r_[z['object_xyz'][t-1],z['drawer_xyz'][t-1]]
    x=next(json.loads(s)for s in (folder/'reaction.jsonl').read_text().splitlines()if json.loads(s)['start']==t)
    # A deferred intervention inherits its ticket from the preceding window.
    accepted_at=t
    if x['decision'].get('first',t)<t:
        t=x['decision']['first']
        with np.load(folder/'executed142.npz')as z:
            past=z['issued14'][:t].astype(float)
            xyz=np.r_[z['object_xyz'][t-1],z['drawer_xyz'][t-1]]
    f=folder/f'proposal-{t:04d}.npy'
    if f.exists():q=np.load(f).astype(float)
    else:
        with np.load(folder/f'input-{t:04d}.npz')as z:q=z['actions'].astype(float)
    assert q.shape==(50,14)
    times=[];answers=[];probes=[]
    for cls in [native.Preview,scope['Preview']]:
        player=cls(sim,seed)
        real=player.restore
        restored=[]
        def replay(steps):
            restored.append(len(steps))
            return real(steps)
        player.restore=replay
        start=time.monotonic()
        info=player.plan(past,xyz,q[:700-t])
        times.append(round(time.monotonic()-start,4))
        answers.append(json.dumps(info,sort_keys=True,default=lambda v:v.item()))
        probes.append(restored)
    d=info['decision']
    assert d['route']==x['decision']['route'] and d['reason']==x['decision']['reason']
    assert answers[0]==answers[1]
    for i,a in enumerate(x['attempts'][1:]):
        q=np.load(folder/f'candidate-{accepted_at:04d}-{i}.npy')
        if rules155.rejected(d['route'],q):assert a['why']!='accept'
    return [k,seed,accepted_at,category,times,probes,d['route'],d['reason']]
for k,seed,t,category in sample()[int(sys.argv[2])::int(sys.argv[3])]:
    p=D/f'{k}-{seed}-{t}.json'
    if p.exists():continue
    with contextlib.redirect_stdout(io.StringIO()):line=run(k,seed,t,category)
    p.write_text(json.dumps(line))
    print(line,flush=True)
os._exit(0)
