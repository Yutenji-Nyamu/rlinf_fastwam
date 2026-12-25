"""Preview only. Derive the count histogram using the real available events and RNG of GAR 174."""
from build174 import T,W,J,M,read,write
import numpy as np,sys
sys.path.insert(0,str(T))
import train142 as tr,style_data152 as ds,guide174 as guide
from omegaconf import OmegaConf
def run():
    cfg=OmegaConf.load(sorted(J.glob('launches/*/size_ranking.yaml'))[-1])
    assert cfg.actor.seed==1000 and cfg.actor.global_batch_size==32 and not cfg.actor.fill159
    D=ds.metadata(cfg)
    c,n=D.catalog
    steps=5200
    result={}
    for a,q in [(8,.68),(20,.68),(20,.80)]:
        w=q**np.arange(a); prob=np.r_[.1,.9*w/w.sum()]
        bins=np.zeros(a+1,int)
        events=fill=0
        for step in range(steps):
            keys=np.asarray([D.index(i) for i in range(step*32,step*32+32)])
            for rank in range(2):
                ids=keys[rank::2];x=c[ids]
                k=np.random.default_rng([174,cfg.actor.seed,rank,step]).choice(a+1,len(ids),p=prob)
                k=np.maximum(k,x.max((1,2))==2)
                k=np.minimum(k,2*n[ids]+(x[:,:,2:]>0).sum((1,2)))
                hits=np.minimum(k,(x>0).sum((1,2)))
                events+=int(hits.sum());fill+=int((k-hits).sum())
                bins+=np.bincount(k,minlength=a+1)
        if a==8:
            assert np.array_equal(bins,np.sum(read(M/'round175/observed.json')['bins'],0))
            assert fill==84186
        result[str(a)+'-'+str(q)]=dict(bins=bins.tolist(),mean=(events+fill)/(steps*32),over8=int(bins[9:].sum()),
                       semantic=events,extra=fill,batches=steps,total=steps*32)
    write(M/'round175/preview.json',result)
if __name__=='__main__':run()
