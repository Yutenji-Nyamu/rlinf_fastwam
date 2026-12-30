"""Quantify divergence prior to the first command delta in autonomous/reactive pairs."""
from commands187 import *
def drift(r):
    t,s=r['t'],r['seed']
    a,b=[load_one(t,s,m)[1]for m in ['autonomous','reactive']]
    n=r['first']['commands']
    n=min(r['steps'])if n is None else n
    assert np.array_equal(a['commands'][:n],b['commands'][:n])
    x=a['states'][:n+1]-b['states'][:n+1]
    y=a['world'][:n+1]-b['world'][:n+1]
    world=np.linalg.norm(y,axis=-1).max(1)*1000
    wrist=np.stack([np.linalg.norm(x[:,i:i+3],axis=-1)for i in (26,33)],1).max(1)*1000
    def summarize(values):
        return dict(peak_mm=float(np.max(values)),end_mm=float(values[-1]),peak_step=int(values.argmax()),
                    over_mm=next((int(k)for k in np.flatnonzero(values>1)),None))
    return dict(t=t,seed=s,shared=n,arm=summarize(wrist),obj=summarize(world),
                joint_target=float(abs(x[:,:14]).max()),joint_actual=float(abs(x[:,14:26]).max()))
if __name__=='__main__':
    result=[drift(r)for r in read(D/'commands187.json')]
    assert len(result)==240
    save(D/'drift187.json',result)
    print('done',len(result))