"""Offline interface prototype for GAR100. No change to the deployed 170 recipe.
Use two adjacent priority slices from one episode. 0=required, 1..4=rank, 5=absent.
Predictions remain 100 steps wide when evaluation executes just the first 50.
"""
import numpy as np


def window(actions, start, stop, priority_a, priority_b, requests):
    """actions[i] is the command after observation i. stop is exclusive."""
    if not 0 <= start < stop <= len(actions):
        raise ValueError('Invalid span or handoff')
    n = min(100, stop-start)
    valid = np.arange(100) < n
    x = actions[start+np.minimum(np.arange(100), n-1)]
    if priority_b is None:
        if n > 50:
            raise ValueError('Second label slice missing')
        priority_b = np.full_like(priority_a, 5)
    priorities = np.stack((priority_a, priority_b))
    requests = np.asarray(requests)
    assert priorities.shape == (2,50,14) and requests.shape == (2,)
    if not np.isin(requests, range(5)).all():
        raise ValueError('At most four requested points per half')
    known = (priorities<=requests[:,None,None]).reshape((100,14)) & valid[:,None]
    return x, valid, known


def budgets(seed, size):
    """One shared free-draw coin. Route marks at rank zero survive that coin."""
    rng=np.random.default_rng(seed)
    p=.55**np.arange(4)
    k=rng.choice(np.arange(1,5),size=(size,2),p=p/p.sum())
    k[rng.random(size)<.10]=0
    return k


def self_test():
    a=np.arange(200*14).reshape(200,14)
    for n in (1,17,49,50,51,63,99,100,137):
        p=np.full((2,50,14),5,np.uint8)
        p[0,0,6]=1
        p[0,49,:6]=0
        p[1,0,7:13]=0
        p[1,49,13]=2
        for k in [(0,0),(1,1),(4,4)]:
            x,v,m=window(a,7,7+n,p[0],p[1] if n>50 else None,k)
            assert v.sum()==min(n,100) and not m[~v].any()
            assert np.array_equal(x[v],a[7:7+min(100,n)])
            assert np.all(x[~v]==a[7+n-1])
            assert bool(m[0,6])==(k[0]>0)
            assert bool(m[49,0])==(n>=50)
            assert bool(m[50,7])==(n>=51)
            assert bool(m[99,13])==(n>=100 and k[1]>=2)
    k=budgets(172,100000)
    assert ((k[:,0]==0)==(k[:,1]==0)).all()
    return dict(boundary_checks=27,free_requests=int((k[:,0]==0).sum()))


if __name__=='__main__':
    print(self_test())
