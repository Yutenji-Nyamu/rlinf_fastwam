"""Recover optimization-step co-occurrence and true single-target exposure from the formal X plan."""
from exposure import *
def main():
    w=Windows()
    hit={r['name']:r for r in read(folder/'cost.json')['rows']}
    rows=read(folder/'exposure.json')['rows']
    targets=np.zeros(len(w.starts),dtype=bool)
    for r in rows:
        for br in r['branches']:targets[br['k']]=True
    visited=defaultdict(list)
    for step,idx in np.argwhere(targets[w.draws]):
        visited[int(w.draws[step,idx])].append((int(step),int(idx)))
    grouped=defaultdict(list)
    pairs=[]
    examples=[]
    for r in rows:
        if r['name'] not in hit: continue
        kind='drawer_order' if r['stage'].startswith('0-order')else ('paired_order' if r['stage'].endswith('-order') else 'local')
        ids=[br['k']for br in r['branches']]
        draws=[visited[k]for k in ids]
        assert all(len(v)==br['draws']for v,br in zip(draws,r['branches']))
        together={i for i,j in draws[0]} & {i for i,j in draws[1]}
        j=r['slot']-1
        a,b=[w.action[w.starts[k]+j]for k in ids]
        hand=next(t for t in range(2)if w.catalog[ids[0],j,t]==2)
        rot=slice(hand*10+3,hand*10+9)
        gap6=float(np.linalg.norm(a[rot]-b[rot]))
        item=dict(name=r['name'],both=len(together),counts=[len(v)for v in draws],rotation6_gap=gap6)
        grouped[kind].append(item);pairs.append(item)
        if r['name'] in ('104-handle-near','0-carry-near','3-00-order-split','4-00-order-split'):
            item['true_single']=[]
            for k,hits in zip(ids,draws):
                n=0
                for st,ix in hits:
                    used,state,action,mask,valid=w.batch(st,ix%2)
                    t=ix//2
                    assert used[t]==k and mask[t,j,hand*10:hand*10+9].all()
                    n+=int(mask[t].sum()==9)
                item['true_single'].append(n)
            examples.append(item)
    out={}
    for kind,rr in grouped.items():
        out[kind]=dict(n=len(rr),pairs_same_step=sum(r['both']>0 for r in rr),cooccurrences=sum(r['both'] for r in rr),
          median_draws=float(np.median([sum(r['counts']) for r in rr])),
          rot6_quantile_10_50_90=np.quantile([r['rotation6_gap'] for r in rr],[.1,.5,.9]).tolist())
    doc=dict(summary=out,examples=examples)
    print(doc)
    (folder/'jointstep.json').write_text(json.dumps(doc,allow_nan=False))
if __name__=='__main__':main()
