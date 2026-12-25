"""Break down retained previews by the first condition that required review."""
from offline178 import *
def why(tag):
    q,l,xy,o,w,mass,z=read_batch(tag)
    opened=o[:,1]-o[:,4]
    edge,texture,color=w.T
    witness=(edge>90)&(edge<180)&((texture>60)|(color>500)|(mass>.60))
    checks=[
      ('scheduled',z[:,9]=='1'),
      ('jaw_open_or_changes',q[:,:,6].max(1)>=.2),
      ('not_at_pickup_site',~(norms(l[:,:,:2]-xy[:,None]).max(1)<.03)),
      ('raised_or_drawer_not_in_range',~((l[:,0,2]<.8)&(opened>-.02)&(opened<.11))),
      ('unclear_wrist',~witness),
      ('unsteady',~check(q,l,xy,o,w,mass,z[:,9]=='1'))]
    left=np.ones(len(q),bool);db={}
    changes=np.isin(z[:,6],['prefix','regenerated','fresh_open'])
    cost=z[:,8].astype(float)
    for reason,exclude in checks+[('direct',left.copy())]:
        select=left&exclude
        db[reason]=[int(select.sum()),int((select&changes).sum()),round(float(cost[select].sum()),2)]
        left&=~exclude
    assert db['direct'][0]==int(check(q,l,xy,o,w,mass,z[:,9]=='1').sum())
    if tag in dict(SOURCES):
        with np.load(V/f'{tag}_scene.npz')as a:truth=a['reference_xyz']
        t=z[:,1].astype(int);reset=np.maximum.accumulate(np.where(t==0,np.arange(len(t)),0))
        sel=check(q,l,xy,o,w,mass,z[:,9]=='1')
        d=abs(truth[reset,4]-truth[:,4]-opened)*1e3
        tc=norms(l[:,0]-truth[:,6:9])*1e3
        e=norms(xy-truth[:,:2])*1e3
        j=np.flatnonzero(t==0)[:192]
        assert len(set(z[j,0]))==192
        db['geometry_errors']=dict(rest160_xy=pcts(e[j[32:]]),rest160_under20=int(sum(e[j[32:]]<20)),drawer_over20=[int(sum(d>20)),int(sum(sel&(d>20)))],tcp_over50=[int(sum(tc>50)),int(sum(sel&(tc>50)))])
    return db
if __name__=='__main__': print(json.dumps({tag:why(tag)for tag,h in SOURCES+EXTRA}))
