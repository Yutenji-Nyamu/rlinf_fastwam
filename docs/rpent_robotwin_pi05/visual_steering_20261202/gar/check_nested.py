"""Self-contained checks for independent budgets and masked action updates."""
import numpy as np
from nested import thin
from action_bridge import apply_known,visible_targets,Target,compile_targets

def check():
    rng=np.random.default_rng(40)
    for n in [50,100]:
        draft=rng.standard_normal((n,14))
        state=np.zeros(14)
        draft[:,[6,13]]=rng.integers(0,2,size=(n,2))
        small=np.zeros_like(draft,bool)
        for k in [0,1,2,3,4,5,8,12,16,20,n]:
            g,m=thin(state,draft,(k,k,k,k))
            assert np.all(m|~small) and m.sum()==14*k and np.array_equal(g[m],draft[m])
            a=rng.standard_normal((n,32))
            after=apply_known(a,g,m)
            assert np.array_equal(after[:,14:],a[:,14:]) and np.array_equal(after[:,:14][m],draft[m])
            assert np.array_equal(apply_known(after,g,m),after)
            small=m
        g,m=thin(state,draft,(n,0,2,5))
        assert m[:,:6].all() and not m[:,7:13].any() and m[:,6].sum()==2 and m[:,13].sum()==5
        g,m=visible_targets(draft,list(range(1,n+1)),[],[('right',2)],length=n)
        assert m.sum()==n*6+1
        targets=[Target('right',i,jaw=0.) for i in range(1,n+1)]
        v,m=compile_targets(targets,{'left':state[:6],'right':state[:6]},None,None,n)
        assert not v.any() and m.sum()==n and m[:,13].all()
    print('ok 50,100 0..H nested, independent, known, jaw')
if __name__=='__main__':check()
