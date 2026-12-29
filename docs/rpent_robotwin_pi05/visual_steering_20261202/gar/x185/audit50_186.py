"""No CUDA. Check the resumed and final optimizer inputs for both ranks."""
import json, os, hashlib
from pathlib import Path
import numpy as np
import torch
from train185 import CHANGE, RUN, progress, rates
from xdata import D, Windows, STEPS, BATCH, read, digest
from joint186 import reader, labels_cpu

def audit():
    assert not torch.cuda.is_available()
    plan=read(D/'prepared50.json')
    w=Windows()
    assert STEPS==50000 and BATCH==256
    assert digest(D/'draws50.npy')==plan['draws']
    assert np.array_equal(w.draws[:30000].ravel(),np.load(D/'draws.npy').ravel())
    source=reader(0)
    out=[]
    for step in (CHANGE,CHANGE+1,30000,30001,45000,50000):
        for rank in (0,1):
            ids,state,targets,mask,valid=w.batch(step-1,rank)
            a,b,c,d=labels_cpu(source,ids)
            assert np.array_equal(ids,w.draws[step-1,rank::2])
            assert np.isfinite(c).all() and d[:,0].all() and np.isfinite(targets).all()
            assert valid.shape==(128,160) and mask.shape==targets.shape==(128,160,20)
            out.append(dict(rank=rank,step=step,lr=rates(step-1)[0],new=int((ids>=824493).sum()),
                ids=hashlib.sha256(ids.tobytes()).hexdigest(),mask=int(mask.sum())))
    k=read(D/'extension-base/latest.json')
    assert k['step']==CHANGE
    for kind in ['step','optimizer']:
        state=torch.load(D/'extension-base'/f'{kind}-{CHANGE:06d}.pt',map_location='cpu',weights_only=True,mmap=True)
        if kind=='optimizer':
            assert np.allclose([g['lr'] for g in state['param_groups']],rates(CHANGE-1),rtol=1e-9,atol=1e-14)
        else:
            assert state['draws']==plan['parent_30k'] and state['step']==CHANGE and state['window']==160
    assert abs(rates(STEPS-1)[0]-1e-5)<1.e-12
    receipt=dict(step=CHANGE,end=STEPS,batch=BATCH,windows=STEPS*BATCH,old=plan['parent_30k'],
        updated=plan['draws'],extra=plan['added_draws'],tests=out,passed=True)
    print(json.dumps(receipt))
if __name__=='__main__':audit()
