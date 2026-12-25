"""Compare window positions within trajectories, phase key eligibility and actual per-rank counters."""
from pick177 import np,ds,json,out,dataset,J,W
def run():
    d=dataset();total=len(d.priority)
    ch=ds.channel_index(d)
    tr=np.full(total,-1,int);tm=tr.copy()
    p=0
    for j,r in enumerate(d.rows):
        (a,b),=r['spans']
        tr[p:p+b-a]=j;tm[p:p+b-a]=np.arange(a,b)
        p+=b-a
    assert p==20068
    tr[p:ds.BASE]=np.arange(108,120)
    tm[p:ds.BASE]=0
    tr[ds.BASE:ds.NEW]=tr[:ds.RAW];tm[ds.BASE:ds.NEW]=tm[:ds.RAW]
    for i,(j,k,_) in enumerate(d.pairs,ds.NEW):
        tr[i]=120+j;tm[i]=d.info[j]['starts'][k]
    eligible=np.zeros(total,bool)
    for lines in d.route:
        for start,n,shift,size in lines:
            eligible[start+shift:start+shift+size]=True
    assert eligible.sum()==16503 and tr.min()==0 and tm.min()==0
    rows=[];aa=[];bb=[]
    for k in range(3):
        f=np.load(out/f'part{k}.npz');a,b=f['actual'],f['mixed']
        aa.append(a);bb.append(b)
        slots=np.load(W/f'active/32-{k}/slots.npy')
        assert np.all(slots[eligible]>=0)
        start,end=ds.edges(32)[k:k+2]
        common=tr[a]==tr[b]
        dist=abs(tm[a]-tm[b])
        rows.append(dict(step_start=start,step_stop=end,cache_slots=len(np.unique(slots[slots>=0])),
            required_slots=len(np.unique(slots[a])),eligible_key=int((slots[eligible]>=0).sum()),
            full_same=int((a==b).sum()),cross_episode=int((~common).sum()),within2=int((common&(dist<=2)).sum()),
            common_max_shift=int(dist[common].max())))
    a=np.concatenate(aa);b=np.concatenate(bb)
    common=tr[a]==tr[b]
    same=np.where(common,abs(tm[a]-tm[b]),-1)
    stats=dict(rows=rows,shift={str(k):int((same==k).sum()) for k in (-1,0,1,2)},above2=int((same>2).sum()),
            key_coverage=len(np.unique(a[eligible[a]])),mixed_key_coverage=len(np.unique(b[eligible[b]])),
            valid=round(float(d.catalog[1][a].mean()),4),mixed_valid=round(float(d.catalog[1][b].mean()),4))
    live=[]
    for rank in range(2):
        r=json.loads((J/f'train143-{rank}.json').read_bytes())
        step=r['step'];start=step-sum(r['hist'])//16
        idx=a[32*start+rank:32*step:2]
        actual=np.bincount(ch[idx],minlength=11).tolist()
        live.append(dict(rank=rank,start=start,step=step,channel_matches=actual==r['channels152'],cached=r['cache']['warm_batches'],batches=r['cache']['batches'],conflicts=r['cache']['conflicts']))
    stats['live']=live
    (out/'stages177.json').write_text(json.dumps(stats,indent=2))
    print(live)
if __name__=='__main__':run()
