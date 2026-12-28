"""Round-trip the actual 185 loader against recorded commands on CPU before applying FK."""
import os,sys,json
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
G=HERE.parents[1]
ROOT=G/'handoff182'
DECK=G/'pilot185-64-12'

def inverse(cfg):
    from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from style_data152 import get
    ref=get(Path(cfg.actor.mix142))['all'][0]['root']
    model=cfg.actor.model
    c=get_openpi_config(model.openpi.config_name,model_path=model.model_path,
            repo_id=resolve_lerobot_repo_id(ref),data_kwargs=model.openpi_data)
    dc=c.data.create(c.assets_dirs,c.model)
    assert model.openpi.config_name=='pi05_sidney_robotwin' and not dc.use_quantile_norm
    assert len(dc.data_transforms.inputs)==1 and not dc.data_transforms.inputs[0].adapt_to_pi
    stats=dc.norm_stats['actions']
    return tuple(torch.tensor(x[:14],dtype=torch.float32) for x in (stats.std+1.e-6,stats.mean))

def check():
    import pyarrow.parquet as pq
    sys.path.insert(0,str(DECK))
    from train142 import prepare
    from style_data152 import loader
    from fk185 import clean_joints
    _,cfg=prepare('check')
    cfg.data.num_workers=0
    scale,offset=inverse(cfg)
    X=ROOT/'x185'
    sources=json.loads((X/'sources.json').read_bytes())
    lookup=np.load(X/'lookup.npy',mmap_mode='r')
    # Pilot contains a smaller immutable episode list than the full 182 registry.
    # Only legacy indices [0,33540) are shared. Reconstruct later IDs from this copy.
    manifest=json.loads((ROOT/'smoke/dense158/manifest159.json').read_bytes())
    offsets=[33540]
    for row in manifest:
        copies=1 if row['style'] in ('follow','recovery') else 2
        offsets.append(offsets[-1]+len(row['starts'])*copies)
    assert offsets[-1]==json.loads((ROOT/'smoke/population.json').read_bytes())['expanded']
    offsets=np.array(offsets)
    scope=set()
    maxerr=0.
    count=0
    torch.manual_seed(185)
    for rank in [0,1]:
        it=iter(loader(cfg,2,rank)[0])
        for j in range(4):
            obs,act,n,keys=next(it)
            a=torch.as_tensor(act,dtype=torch.float32)
            noise=torch.randn_like(a)
            q=clean_joints(noise,noise-a,1.,scale,offset).numpy()
            for j,key in enumerate(keys):
                k=int(key)
                if k<33540:
                    idx,t,_,_=lookup[k]
                    kind,path=sources[idx]
                else:
                    idx=int(offsets.searchsorted(k,side='right')-1)
                    row=manifest[idx]
                    copies=1 if row['style'] in ('follow','recovery') else 2
                    t=row['starts'][(k-offsets[idx])//copies]
                    kind,path=row['source'],row['folder']
                scope.add(kind)
                length=int(n[j])
                if kind=='parquet':
                    table=pq.read_table(path,columns=['action'],use_threads=False)
                    ref=np.asarray(table['action'].slice(int(t),length).to_pylist())
                else:
                    ref=np.load(Path(path)/'q.npy',mmap_mode='r')[t+1:t+1+length]
                assert ref.shape==(length,14),(int(key),idx,t,length,kind,ref.shape)
                maxerr=max(maxerr,float(abs(ref-q[j,:length]).max()))
                count+=length
    result=dict(windows=128,commands=count,source=sorted(scope),max_abs=maxerr)
    print(result,flush=True)
    assert maxerr<2.e-6
    (ROOT/'pi185/inverse.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    if '--child' not in sys.argv:
        import subprocess
        sys.path.insert(0,str(HERE.parent/'five182'))
        from build182 import env,B,PY
        subprocess.run([PY,'-Bu',__file__,'--child'],env=dict(env(DECK),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2'),cwd=B,check=True)
    else:
        assert not torch.cuda.is_available()
        check()
