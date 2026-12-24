"""Compare staged starts against identical random keys with unrestricted picking. CPU only."""
import os,sys,types,textwrap,inspect,collections,json
from pathlib import Path
import multiprocessing as mp
M=Path(__file__).resolve().parent
G=M.parent
P=G/'preview159'
import numpy as np
def run_piece(r):
 a,b=r
 ids=np.fromiter((bank.index(i)for i in range(a,b)),dtype=np.int64,count=b-a)
 freeids=np.fromiter((free(bank,i)for i in range(a,b)),dtype=np.int64,count=b-a)
 return np.bincount(ids,minlength=N),np.bincount(freeids,minlength=N),int((ids!=freeids).sum()),int((channel[ids]!=channel[freeids]).sum())
def main():
 global bank,free,channel,N
 active=G/'train159-32-12'
 for fn in ['style_data152.py','retry_data148.py']:
  assert (P/fn).read_bytes()==(active/fn).read_bytes()
 sys.path.insert(0,str(P))
 import train142 as tr,style_data152 as ds
 _,cfg=tr.prepare('run')
 cfg.runner.max_steps=100000
 bank=ds.metadata(cfg);channel=ds.channel_index(bank);N=len(channel)
 src=textwrap.dedent(inspect.getsource(ds.Render.index))
 a=src.index('        delta=');b=src.index('    if draw<20:')
 src=src[:a]+'        return int(rng.integers(n))\n'+src[b:]
 box=dict(vars(ds));exec(src,box);free=box['index']
 assert bank.width==32 and bank.start==0
 labels=np.array([0,0,1,1,2,2,3,3,4,4,5])[channel]
 edges=ds.edges(32)
 decision=np.zeros(N,bool)
 blockdata=[]
 stages=collections.defaultdict(list)
 for route in bank.route:
  for start,n,edge,num in route:
   decision[start+edge:start+edge+num]=True
   r=bank.info[bank.pairs[start-ds.NEW][0]]
   stages[r['stage']].append((start,edge,num))
 assert decision.sum()==6503
 out=[];rs=[]
 for i in range(3):
  a,b=edges[i]*32,edges[i+1]*32
  mid=(a+b)//2;rs.extend([(a,mid),(mid,b)])
 with mp.get_context('fork').Pool(3)as p:vals=p.map(run_piece,rs)
 all_c=np.zeros(N,np.int64);all_u=all_c.copy()
 for i in range(3):
  c,u,changed,channels=[x+y for x,y in zip(*vals[i*2:i*2+2])]
  all_c+=c;all_u+=u
  rates=np.bincount(labels,weights=c).astype(int)
  slots=np.load(G/f'handoff159/active/32-{i}/slots.npy')
  assert np.all((slots>=0)|(np.arange(N)<ds.NEW)|(c==0))
  var=decision&(c>0)
  out.append(dict(start=edges[i],end=edges[i+1],n=int(c.sum()),changed=changed,channel_mismatch=channels,
    count=rates.tolist(),pct=(100*rates/c.sum()).round(4).tolist(),
    decision_keys=int(var.sum()),decision_hits=int(c[decision].sum()),free_keys=int((u[decision]>0).sum()),
    free_decision=int(u[decision].sum()),groups=sum(any(np.any(var[start+edge:start+edge+n])for start,_,edge,n in route)for route in bank.route),
    follow_represented=int((c[labels==5]>0).sum()),stage_hits={k:sum(int(c[j+b:j+b+n].sum())for j,b,n in v)for k,v in stages.items()}))
 assert np.bincount(channel,weights=all_c).astype(int).tolist()==json.loads((M/'draw159.json').read_bytes())['channels']
 def stats(c):
  keys=c[decision]
  return dict(keys=int(np.count_nonzero(keys)),hits=int(keys.sum()),pcts=np.percentile(keys,[0,10,50,90,100]).round(1).tolist(),
    rkeys=int(np.count_nonzero(c[labels==5])),target_step_mean=round(float((bank.priority[decision]==0).sum()/6/len(keys)),4))
 counts=[sum((v[2]for v in rows),0) for rows in stages.values()]
 metrics=dict(parts=out,staged=stats(all_c),unrestricted=stats(all_u),names=['normal','fast','careful','lift_high','recovery','follow'])
 print(metrics,flush=True)
 (G/'handoff168/draw168.json').write_text(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
