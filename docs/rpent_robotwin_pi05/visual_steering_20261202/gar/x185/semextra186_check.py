"""Recheck accepted command sequences on a fresh reset and 200-step settle."""
import semextra186 as exp
from semextra186 import se,OUT


def verify(t,s,arms,args):
    candidates=[]
    stem=f'{t}-{s}.json'
    for p in sorted(OUT.glob('*/'+stem)):
        z=se.read(p)
        if z.get('sha') and z.get('stable'):
            count=z['guides']+len(z['edits'])
            candidates.append((count,z['n'],p.parent.name,z))
    assert candidates
    trials=[]
    for count,n,tag,z in sorted(candidates):
        a,row,_,w,_,_=exp.scene(t,s,arms,0)
        assert a['source_hash']==z['source_hash']
        cmd=se.np.load(OUT/'actions'/(z['sha']+'.npy'))
        assert se.digest(cmd)==z['sha'] and cmd.shape==(n,14)
        r,_,_=se.sim.replay(t,s,row,cmd,0,w)
        assert r['error']<=1e-5
        trials.append(dict(**r,name=tag,command=z['sha'],planned=n,goals=count))
        if r['ok'] and r['stable'] and r['n']==n:break
    return dict(t=t,seed=s,results=trials,ok=r['ok'],stable=r['stable'] and r['n']==n,n=r['n'])


if __name__=='__main__':exp.main(__file__,verify)
