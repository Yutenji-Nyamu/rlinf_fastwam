"""Run the actual CPU preview subprocess. Check negatives and off-grid action times."""
import os,sys,json,traceback
from pathlib import Path
import numpy as np
from cabinet_preview75 import api
from reactive142 import Reactive,shutdown,HERE
from reactive142_check import run
from gar_policy119 import unpack


def shifted():
    from route141_all_policy import route
    from route141_all_early import earlier
    for reason in ('earlier_high','earlier_reclose','settle'):
        r=np.zeros((51,15))
        r[:,2]=.19 if reason=='earlier_high' else .10
        r[:,1]=r[:,4]=-.16
        r[43:,-1]=.25
        if reason=='earlier_reclose':
            r[-1,4]=-.09
            r[-1,0]=.12
        for t in (200,237,292):
            row=earlier(np.zeros(6),r,77.,first=t)
            assert row['reason']==reason and row['first']==t
            assert row['cut']==t+(42 if reason=='settle' else 0)
    # Exercise the full dispatch, including the actual length of the prefix.
    for t in (200,237,292):
        history=np.zeros((t+1,19))
        history[-1,2]=.10
        history[-1,1]=history[-1,4]=-.16
        history[-1,17]=3
        q=np.zeros((50,14))
        q[42:,6]=.25
        states=np.tile(history[-1],(50,1))
        states[-1,0]=.052
        states[-1,6]=.052
        states[:-1,8]=.10
        states[-1,8]=.10
        # Suppress the higher priority ejection guard to isolate the secondary forecast.
        from unittest.mock import patch
        with patch('route141_all_policy.screen',return_value=None):
            d=route(history,q,lambda x:(states,lambda:77.),lambda *a:{})
        assert d['reason']=='settle' and d['cut']==t+42,d
    print('SHIFT143 ok',flush=True)


def first(sim,key):
    root=HERE.parent/'guided-selection'
    ck,b,seed=map(int,key.split('_'))
    label=next(v['label'] for v in json.loads((root/'candidates.json').read_bytes()) if v['step']==ck and v['budget']==b)
    f=root/'rollouts'/label/'formal/A'/f'seed-{seed}'
    ep=sim['restore'](seed)
    ctrl=Reactive(ep.task,ep.env,ep.sub,seed)
    try:
        with np.load(f/'input-0000.npz') as data:
            proposal=data['actions'][:50].astype(float)
        d,v,m=ctrl.plan(proposal,4)
        print('FIRST143',key,json.dumps(d),flush=True)
        assert ep.task.take_action_cnt==0 and d['preview_error']==0
        os.environ['GAR_BUDGET']='4'
        a,mask,_=unpack([dict(task='put_object_cabinet',gar=d)])
        assert np.array_equal(a[0],v) and np.array_equal(mask[0],m)
        if seed==61:
            assert d['route']=='reaxis' and d['cut']==0 and m.sum()==12
        else:
            assert d['route']!='reaxis'
    finally:ctrl.close()


if __name__=='__main__':
    try:
        shifted()
        sim=api()
        for key in ('44000_0_61','44000_4_61','44000_4_1895','44000_0_1176'):
            first(sim,key)
        for key in ('45000_0_857','50000_0_1490','45000_0_1895'):
            print('PREVIEW143',key,json.dumps(run(sim,key)),flush=True)
        shutdown()
        print('GUARD143 passed',flush=True)
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        shutdown()
        os._exit(1)
