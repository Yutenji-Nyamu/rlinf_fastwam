"""Ensure replay keys and random target draws agree with the live two-rank telemetry."""
from pick177 import np,ds,json,out,dataset,J,W
import guide174
d=dataset()
c=ds.channel_index(d)
k=np.load(out/'part1.npz')['actual'].reshape(-1,16,2)
logs=[]
for rank in range(2):
    r=json.loads((J/f'train143-{rank}.json').read_bytes())
    step=r['step'];start=step-sum(r['hist'])//16
    assert start==33500
    h=np.zeros(9,dtype=int)
    for i in range(start,step):
        mask=guide174.targets(d.catalog,k[i-start,:,rank],1000,rank,i)
        h+=np.bincount(mask[:,:,[0,7,6,13]].sum((1,2)),minlength=9)
    assert h.tolist()==r['hist']
    assert np.bincount(c[k[:step-start,:,rank].ravel()],minlength=11).tolist()==r['channels152']
    logs.append(dict(start=start,step=step,rank=rank,hist=h.tolist(),cached=r['cache']['warm_batches'],conflicts=r['cache']['conflicts']))
(out/'hists177.json').write_text(json.dumps(logs))
print(logs)
