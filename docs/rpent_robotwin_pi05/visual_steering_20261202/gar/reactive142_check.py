"""Run recorded autonomous proposals through the same CPU-only planner used at inference."""
import os,sys,json,time
from pathlib import Path
import numpy as np
from reactive142 import Reactive,HERE,ROOT,_pack,shutdown
from cabinet_preview75 import api
from gar_policy119 import unpack


def run(sim,key):
    root=HERE.parent/'guided-selection'
    ck,b,seed=map(int,key.split('_'))
    label=next(v['label'] for v in json.loads((root/'candidates.json').read_bytes()) if v['step']==ck and v['budget']==b)
    folder=root/'rollouts'/label/'formal/A'/f'seed-{seed}'
    ep=sim['restore'](seed)
    ctrl=Reactive(ep.task,ep.env,ep.sub,seed)
    events=[]
    try:
        for t in range(0,300,50):
            with np.load(folder/f'input-{t:04}.npz') as f:
                q=f['actions'][:50].astype(float)
            d,v,m=ctrl.plan(q,4)
            events.append([t,d['route'],d['cpu_s'],d['preview_error']])
            for c in q[:d['cut']-t]:
                ep.task.take_action(c.copy(),action_type='qpos')
                ctrl.observe(c)
                if ep.task.eval_success:break
            if d.get('pending') and not ep.task.eval_success:d,v,m=ctrl.takeover()
            if d['goals'] or ep.task.eval_success:break
        for k in range(5):
            os.environ['GAR_BUDGET']=str(k)
            r,V,M=_pack(d,d['goals'],k)
            x,y,_=unpack([dict(task='put_object_cabinet',gar=r)])
            assert np.array_equal(x[0],V) and np.array_equal(y[0],M)
        assert d['goals'] and d['preview_error']==0
        return dict(events=events,decision=d)
    finally:ctrl.close()


if __name__=='__main__':
    import traceback
    try:
        sim=api()
        for key in sys.argv[1:]:print('TEST142',key,json.dumps(run(sim,key)),flush=True)
        shutdown()
        os._exit(0)
    except Exception:
        traceback.print_exc()
        os._exit(1)
