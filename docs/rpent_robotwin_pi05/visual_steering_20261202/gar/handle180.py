"""Attribution by operation for semantic commands hidden by the old 50-step fallback."""
from pick177 import dataset,out,ds,np,json
import guide174 as guide
def audit():
    d=dataset()
    c,n=d.catalog
    pos=ds.NEW
    phases=['grasp','handle','carry','place','retreat']
    flag=np.zeros(len(n),int)
    target=np.full((len(n),2),-1,int)
    for r in d.info:
        if r['style']=='follow':
            for k,t in enumerate(r['starts']):
                dest=next((v for v in r['goals'] if t<v<=min(t+100,r['stop'])),0)
                if t<=r['common'] and dest-t>50:
                    flag[pos+k]=1+phases.index(r['stage'])
                    target[pos+k]=[dest-t-1,r['col']]
        pos+=len(r['starts'])*(1 if r['style']in ['follow','recovery'] else 2)
    assert (flag>0).sum()==10000
    used=np.concatenate([np.load(out/f'part{j}.npz')['actual']for j in range(3)])
    selected=used.reshape(-1,16,2).transpose(0,2,1)
    bad=np.zeros(len(n),bool)
    idx=np.flatnonzero(flag)
    bad[idx]=c[idx,target[idx,0],[guide.COLUMNS.index(x)for x in target[idx,1]]]!=2
    assert bad.sum()==3746
    missing=np.zeros(len(n),int)
    for step,rank in np.argwhere(bad[selected].any(-1)):
        ids=selected[step,rank]
        ii=np.flatnonzero(bad[ids])
        ticks,cols=target[ids[ii]].T
        y=guide.targets((c,n),ids,1000,int(rank),int(step))
        np.add.at(missing,ids[ii],~y[ii,ticks,cols])
    assert missing.sum()==48581
    result={p:dict(starts=int((flag==i).sum()),displaced=int(bad[flag==i].sum()),
        sampled=int((flag[used]==i).sum()),omitted=int(missing[flag==i].sum()))for i,p in enumerate(phases,1)if (flag==i).any()}
    print(result)
    (out.parent/'round180/handle180.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':audit()
