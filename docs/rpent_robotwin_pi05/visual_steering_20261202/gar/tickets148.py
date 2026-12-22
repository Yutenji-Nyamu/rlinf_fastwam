"""Probe the live CPU forecast / handoff API on six frozen prefixes. No model output is written to the task."""
import os,sys,json
from pathlib import Path
import numpy as np
from cabinet_preview75 import api
from reactive142 import Reactive,shutdown
m=Path(__file__).resolve().parent
root=Path(sys.argv[1])
name=next(r['label']for r in json.loads((root/'candidates-all.json').read_bytes()) if r['step']==48000 and r['mode']=='guided-k0')
base=root/'rollouts'/name/'formal/A'
sim=api()
rows=[]
try:
    for s,t in [(871,100),(1242,100),(1692,200),(1681,100),(1519,200),(1891,200),(572,200),(1323,200)]:
        path=base/f'seed-{s}'
        with np.load(path/'executed142.npz')as z:act=z['issued14']
        ep=sim['restore'](s)
        e=Reactive(ep.task,ep.env,ep.sub,s)
        def walk(q):
            ep.task.take_action(q.copy(),action_type='qpos')
            e.observe(q.copy())
        for q in act[:t]:walk(q)
        with np.load(path/f'input-{t:04d}.npz')as z:q=z['actions'][:50].astype(float)
        d=e.plan(q,budget=4)[0]
        assert d.get('reason')!='preview_error',d
        if d.get('pending'):
            for u in act[t:d['cut']]:walk(u)
            d=e.takeover()[0]
        assert d['goals'],d
        t=d['cut']
        assert len(e.commands)==ep.task.take_action_cnt==t
        stored=e._query(act[t:t+50],inspect_only='observed')
        check=e._query(act[t:t+50],inspect_only=True)
        assert not('error'in stored or 'error'in check),(stored,check)
        assert len(e.commands)==ep.task.take_action_cnt==t
        e.close()
        rows.append(dict(seed=s,t=t,decision=d,snapshot=stored,original=check))
        print('TICKET',s,t,d['route'],check['distance_mm'],flush=True)
        (m/'tickets148.json').write_text(json.dumps(rows,indent=1))
finally:shutdown()
