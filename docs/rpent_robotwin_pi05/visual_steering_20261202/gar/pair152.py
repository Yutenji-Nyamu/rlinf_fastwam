"""Replay pair coverage and produce two-rank expected counters without initializing GPUs."""
from pathlib import Path
import sys,os,subprocess,hashlib
H=Path(__file__).resolve().parent
G=H.parent
B=G.parents[2]
D=G/'train152'
sys.path[:0]=[str(D),str(B/'training'),str(B/'rlinf'),str(B/'ops')]
if __name__=='__main__' and sys.argv[1]=='check':
    import time
    for _ in range(540):
        if (H/'frames152/manifest.json').is_file():break
        time.sleep(5)
    else:raise TimeoutError('waiting for validated archive')
    from gar_priority117 import PY
    os.execve(PY,[str(PY),'-Bu',__file__,'test'],dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=':'.join(sys.path[:4])))
import train142
import style_data152 as ds
import numpy as np,torch,json
from omegaconf import OmegaConf,open_dict
from collections import Counter,defaultdict
from gar_worker117 import targets
H=Path(__file__).resolve().parent
def audit():
    _,cfg=train142.prepare('check')
    data=ds.metadata(cfg)
    counts=dict(raw=0,styles=0,added=0,recovery=0)
    channels=ds.channel_index(data)
    snapshot={}
    cases=defaultdict(Counter)
    points=np.zeros(5,dtype=np.int64)
    for step in range(3000):
        for rank in range(2):
            ids=np.array([data.index(step*32+i)for i in range(rank,32,2)])
            ds.record_channels(counts,channels,ids)
            mask=targets(data.priority,ids,cfg.actor.seed,rank,step)
            points+=np.bincount(mask[:,:,[0,6,7,13]].sum((1,2)).astype(np.int64),minlength=5)
            for i in np.flatnonzero(channels[ids]==9):
                j,pos,_=data.pairs[ids[i]-ds.NEW]
                r=data.info[j]
                if r['tag']!='regrasp' or pos not in (0,24):continue
                event=cases[str(r['seed'])]
                if pos==0:
                    ok=int(bool(mask[i,11,6] and mask[i,23,:6].all()))
                    event['exit']+=1;event['exit_both']+=ok
                    event['exit_exact']+=int(ok and mask[i].sum()==7)
                else:
                    ok=int(bool(mask[i,15,:6].all() and mask[i,31,:6].all() and mask[i,47,6]))
                    event['refresh']+=1;event['refresh_exact']+=ok
        if (step+1)%100==0:
            snapshot[step+1]=dict(channels=list(counts['channels152']),points=points.tolist())
    assert len(cases)==5
    totals=sum(cases.values(),Counter())
    assert all(r['refresh_exact']>0 and r['exit_exact']>0 for r in cases.values())
    result=dict(steps=3000,by_seed=cases,total=totals,snapshots=snapshot)
    print(dict(total=totals,first500=snapshot[500]),flush=True)
    (H/'pair152.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':audit()
