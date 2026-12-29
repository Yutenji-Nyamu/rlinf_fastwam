"""Training labels only. Read exactly the action issued at t and the registered state at t.
Native EE prefixes have placeholders in act[:cut] and are never eligible targets.
"""
import numpy as np

def aligned(r,raw,fk,encode,source='issued'):
    cut,n=int(r['cut']),int(r['n'])
    assert n>cut>=0 and list(range(cut,n))==list(r['starts'])
    q,act,orig,suffix=(raw[k]for k in ('q','act','ee','suffix'))
    assert q.shape==(n+1,14)and act.shape==(n,14)
    used=len(orig)
    if r['control_space']=='ee_then_qpos':
        assert used==cut and r['prefix_type']in ('original','recaptured')
        assert np.array_equal(q[1:cut+1],act[:cut])
    else:
        assert r['control_space']=='qpos' and used==0
        assert r['prefix_type']in ('alternate_ik','controller_only')
    assert np.array_equal(suffix[cut-used:],act[cut:])
    assert np.isfinite(q).all()and np.isfinite(act).all()
    assert source in ('issued','registered','last_issued','last_registered')
    state=encode(fk.ee(q[cut:n]))
    a=act[cut:n];b=q[cut+1:n+1]
    if source=='issued':goal=encode(fk.ee(a))
    elif source=='registered':goal=encode(fk.ee(b))
    else:
        before,last=(b,a)if source=='last_issued'else(a,b)
        goal=encode(fk.ee(before))
        goal[-1]=encode(fk.ee(last[-1:]))[-1]
    assert state.shape==goal.shape==(n-cut,20)
    return state,goal
