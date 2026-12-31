"""Restage actual pi187 sampling and compare normalized weights. No trainer changes."""
import numpy as np,json,sys,os
from pathlib import Path
W=Path(__file__).resolve().parent
G=W.parents[1]
D=G/'main187-joint-64-12'
J=G/'handoff182/pi187/joint185'
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
sys.path.insert(0,str(D))
import guide182
import torch
torch.set_num_threads(1)
c,n=table=np.load(J/'catalog.npy',mmap_mode='r'),np.load(J/'lengths.npy',mmap_mode='r')
a=np.load(J/'draws64.npy',mmap_mode='r').reshape(-1,64)
draws=np.linspace(0,80999,1000).round().astype(int)
res=[]
for k in draws:
    ids=a[k]
    b=np.zeros((64,160,14),bool)
    for ub in (0,1):
        for rank in (0,1):
            si=slice(ub*32+rank,ub*32+32,2)
            b[si]=guide182.targets(table,ids[si],1000,rank,int(k*2+ub))
    valid=(np.arange(160)<n[ids,None])[:,:,None]
    marks=b&valid
    strength=marks.astype(float)
    for shift,value in [(1,.75),(2,.25)]:
        strength[:,:-shift]=np.maximum(strength[:,:-shift],marks[:,shift:]*value)
        strength[:,shift:]=np.maximum(strength[:,shift:],marks[:,:-shift]*value)
    for scale in [1,2,3,4,6]:
        a1=(1+(scale-1)*strength)*valid
        frac=(a1*marks).sum((1,2))/a1.sum((1,2))
        total=(a1*(strength>0)).sum((1,2))/a1.sum((1,2))
        if k%10==0:
            base=guide182.weighted(torch.tensor(marks.astype(float)),torch.tensor(valid[:,:,0]),torch.tensor(marks),scale)
            assert abs(float(base)-frac.mean())<1e-6
        res.append([scale,frac.mean(),total.mean()])
q=np.array(res)
report=dict(draws=len(draws),windows=64*len(draws),seed=1000,stats=[dict(scale=int(s),exact=f[0],including_neighbors=f[1])for s in np.unique(q[:,0])for f in [q[q[:,0]==s,1:].mean(0)]])
print(json.dumps(report))
(W/'weights189.json').write_text(json.dumps(report))
