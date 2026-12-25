"""Stress a tempting shortcut before considering any bypass during approach."""
from offline178 import *
from geometry177 import gates
def trial(tag):
    q,l,xy,o,w,mass,z=read_batch(tag)
    b=gates(q,l,o,w)['free']&(z[:,9]!='1')
    speed=norms(np.diff(l,axis=1)).max(1)
    dist=norms(l[:,:,:2]-xy[:,None])
    clear=((dist>.08)|(l[:,:,2]>.805)).all(1)
    y=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    def result(a):
        return dict(n=int(a.sum()),miss=int(sum(a&y)),examples=z[a&y,:6][:3].tolist())
    return dict(open_high=result(b),clearance=result(b&clear&(speed<.025)))
if __name__=='__main__':print(json.dumps({tag:trial(tag) for tag,h in SOURCES+EXTRA}))
