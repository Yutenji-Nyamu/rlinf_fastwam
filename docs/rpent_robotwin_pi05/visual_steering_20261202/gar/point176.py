"""Read the selected three targets and check the identity of the camera and joint inputs for one recorded sample."""
from build174 import T,W,J,M,read,write
import numpy as np,sys,os,time
sys.path.insert(0,str(T))
import train142 as tr,style_data152 as ds,guide174 as guide
from omegaconf import OmegaConf
def run():
    cfg=OmegaConf.load(sorted(J.glob('launches/*/size_ranking.yaml'))[-1])
    assert cfg.actor.seed==1000 and cfg.actor.global_batch_size==32 and not cfg.actor.fill159
    D=ds.metadata(cfg)
    c,n=D.catalog
    step,rank=3,1
    keys=np.array([D.index(i) for i in range(32*step+rank,32*step+32,2)])
    known=guide.targets(D.catalog,keys,1000,rank,step)[:,:,[0,7,6,13]]
    for y,idx in enumerate(keys):
        if not (c[idx,48,1]==2 and known[y].sum()==3):continue
        j,k,_=D.pairs[idx-ds.NEW]
        r=D.info[j];t=r['starts'][k]
        print({a:str(b)[:160]for a,b in r.items()if a not in ('guide','starts','path')})
        print(y,t,[[int(a+1),int(b),int(c[idx,a,b]),bool(known[y,a,b])]for a,b in np.argwhere(c[idx]>0)])
        for z in D.info:
            if z['style']=='follow' and z['seed']==r['seed'] and z['col']==7 and t in z['starts']:
                q=np.load(M/'dense158'/z['key']/'q.npy')
                rgb=np.load(M/'dense158'/z['key']/'rgb.npy',mmap_mode='r')[t]
                import hashlib
                print(z['key'],hashlib.sha256(rgb.tobytes()+q[t].tobytes()).hexdigest()[:10],np.rad2deg(q[t+49,7:13]).round(2).tolist())
run()
