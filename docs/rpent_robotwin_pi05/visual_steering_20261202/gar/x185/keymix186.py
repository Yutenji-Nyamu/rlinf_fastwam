"""Measure sparse conditioning in the actual plan. Count an arm target once."""
from xdata import Windows,STEPS
from goals186 import sparse
import numpy as np,json

def main():
    w=Windows()
    stats=np.zeros(21,dtype=np.int64)
    counts=np.zeros(5,dtype=np.int64)
    samples=0
    for i in np.linspace(0,STEPS-1,128,dtype=int):
        for r in (0,1):
            ids,_,a,m,v=w.batch(int(i),r)
            p,t,g=m[:,:,[0,10]],m[:,:,[3,13]],m[:,:,[9,19]]
            n=(p|t).sum((1,2))+g.sum((1,2))
            stats+=np.bincount(n,minlength=len(stats))
            counts+=[(p&t).sum(),(p&~t).sum(),(~p&t).sum(),g.sum(),(w.catalog[ids]==2).sum()]
            # Recreate the same policy conditioning from EE goals alone.
            j=(int(i)+r)%len(ids)
            goals=[]
            for h,hand in enumerate(('left','right')):
                c=h*10
                for step in np.flatnonzero((p|t|g)[j,:,h]):
                    one=dict(slot=int(step)+1,arm=hand)
                    if p[j,step,h]:one['xyz']=a[j,step,c:c+3]
                    if t[j,step,h]:one['rot6d']=a[j,step,c+3:c+9]
                    if g[j,step,h]:one['opening']=1.-float(a[j,step,c+9])
                    goals.append(one)
            val,bits=sparse(None,goals)
            assert np.array_equal(bits,m[j]) and np.allclose(val[bits],a[j][bits],rtol=0,atol=1e-7)
            samples+=1
    print(json.dumps(dict(windows=int(stats.sum()),bins=stats.tolist(),roundtrip=samples,
         full_xyz_rotation_grip_required=counts.tolist(),
         one_or_two_given_any=float(stats[1:3].sum()/stats[1:].sum()))))


if __name__=='__main__':main()
