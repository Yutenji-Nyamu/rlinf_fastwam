"""Replay GAR174 exact and unrestricted sampling. Never build feature banks or take optimizer steps."""
from pathlib import Path
import sys,os,json,copy
os.nice(12)
import numpy as np
from build174 import T,M,W,J,read
sys.path.insert(0,str(T))
import train142 as tr,style_data152 as ds
from omegaconf import OmegaConf
out=M/'round177'
def dataset():
    cfg=OmegaConf.load(sorted(J.glob('launches/*/size_ranking.yaml'))[0])
    assert cfg.actor.seed==1000 and cfg.actor.global_batch_size==32 and not cfg.actor.fill159
    D=ds.metadata(cfg)
    assert D.start==0 and not D.probe and D.fill is None and D.parts==3
    return D
def run(part):
    ds0=dataset()
    flat=copy.copy(ds0)
    flat.parts=1
    l,r=ds.edges(32)[part:part+2]
    actual=np.empty((r-l)*32,np.int32)
    mixed=np.empty_like(actual)
    for k,i in enumerate(range(l*32,r*32)):
        actual[k]=ds0.index(i)
        mixed[k]=flat.index(i)
        if k%250000==0:print(part,k,flush=True)
    slots=np.load(W/f'active/32-{part}/slots.npy')
    assert (slots[actual]>=0).all()
    ch=ds.channel_index(ds0)
    assert (ch[actual]==ch[mixed]).all()
    np.savez(out/f'part{part}.npz',actual=actual,mixed=mixed)
    print('done',part,len(actual),int((actual!=mixed).sum()))
if __name__=='__main__':run(int(sys.argv[1]))
