"""CPU replay only. Compare full availability for focus draws, without changing the training job."""
import numpy as np, json, sys, inspect, textwrap, multiprocessing as mp
from pathlib import Path
from response159 import W,D,read
M=Path(__file__).resolve().parent
G=M.parent
P=G/'preview159'
def piece(r):
    lo,hi=r
    obs=np.fromiter((bank.index(i) for i in range(lo,hi)),dtype=np.int64,count=hi-lo)
    alt=np.fromiter((new(bank,i) for i in range(lo,hi)),dtype=np.int64,count=hi-lo)
    assert np.all((obs==alt)|(decision[obs]&decision[alt]))
    lr=sched[:,lo//32:hi//32].repeat(32,axis=1)
    def stat(idx):
        return np.stack([np.bincount(idx,minlength=N)[decision],*[np.bincount(idx,weights=curve,minlength=N)[decision] for curve in lr]])
    return stat(obs),stat(alt),int((obs!=alt).sum())
def main():
    global bank,new,decision,sched,N
    sys.path.insert(0,str(P))
    import train142 as tr,style_data152 as ds
    for name in ['style_data152.py','retry_data148.py']:
        assert (P/name).read_bytes()==(G/'train159-32-12'/name).read_bytes()
    _,cfg=tr.prepare('run')
    cfg.runner.max_steps=100000
    bank=ds.metadata(cfg);N=len(ds.channel_index(bank))
    assert bank.width==32 and bank.start==0
    orig=textwrap.dedent(inspect.getsource(ds.Render.index))
    modified=orig.replace('start+edge+pick(size,self.phase[start]+edge)','start+edge+int(rng.integers(size))')
    assert modified!=orig
    box=dict(vars(ds));exec(modified,box);new=box['index']
    with np.load(D/'pixel-index158.npz')as z:pix={k:z[k]for k in z}
    info=read(D/'manifest159.json')
    decision=np.zeros(N,bool)
    for route in bank.route:
        for st,n,edge,num in route:decision[st+edge:st+edge+num]=True
    assert decision.sum()==6503
    t=np.arange(100000)
    sched=np.stack([np.where(t<1000,10*(t+1)/1001,1+4.5*(1+np.cos(np.pi*np.minimum(t,h)/h))) for h in [30000,100000]])
    edges=ds.edges(32)
    runs=[]
    for a,b in zip(edges,edges[1:]):
        mid=(a+b)//2;runs.extend([(a*32,mid*32),(mid*32,b*32)])
    with mp.get_context('fork').Pool(3)as pool:results=pool.map(piece,runs)
    out=[];total=np.zeros((2,3,int(decision.sum())))
    for part in range(3):
        slots=np.load(W/f'active/32-{part}/slots.npy')
        book=set();keys=set();pos=ds.NEW
        for row in info:
            if row['style']=='recovery':pos+=len(row['starts']);continue
            for i,at in enumerate(row['starts']):
                vals=pix[row['key']][i,1:]
                for v in vals:
                    if slots[pos]>=0:book.add(v)
                    if decision[pos]:keys.add(v)
                    pos+=1
        assert pos==N
        a,b,diff=[x+y for x,y in zip(*results[part*2:part*2+2])]
        assert a[0].sum()==b[0].sum()
        total[0]+=a;total[1]+=b
        out.append(dict(segment=part+1,original=int((a[0]>0).sum()),new=int((b[0]>0).sum()),draws=int(a[0].sum()),changed=diff,
           keys=len(keys),added=len(keys-book),extra_gib=round(len(keys-book)*(17842176+3145728+36)/2**30,3),
           mean_lr=(sched[:,edges[part]:edges[part+1]].mean(1)*2.5e-6).tolist()))
    quant=[0,10,50,90,100]
    print(json.dumps(dict(parts=out,percentiles=quant,
      mean_lr_units=[[np.percentile(a[i]/a[0]*2.5,quant).round(3).tolist() for a in total]for i in (1,2)], key_min_only=[[int(np.sum(np.isclose(a[i],a[0]))) for a in total]for i in (1,2)],
      visits=[np.percentile(a[0],quant).tolist() for a in total])))
if __name__=='__main__':main()
