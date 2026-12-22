"""Real CPU preprocessing test before the complete manifest exists. Aligned prompt toggle."""
from pathlib import Path
import sys,os,subprocess,hashlib
H=Path(__file__).resolve().parent
G=H.parent
B=G.parents[2]
D=G/'train152'
sys.path[:0]=[str(D),str(B/'training'),str(B/'rlinf'),str(B/'ops')]
if __name__=='__main__' and sys.argv[1]=='check':
    from gar_priority117 import PY
    os.execve(PY,[str(PY),'-Bu',__file__,'test'],dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',PYTHONPATH=':'.join(sys.path[:4])))
import train142
import style_data152 as ds
import numpy as np,torch,json
from omegaconf import OmegaConf,open_dict
cfg=OmegaConf.load(max((Path(json.loads((G/'finished.json').read_bytes())['raw']).parents[2]/'gar149a-one/launches').glob('*/size_ranking.yaml')))
cfg.data.num_workers=0
import capture152 as cap
from unittest.mock import patch
import tempfile
with tempfile.TemporaryDirectory(dir=H) as t:
    tmp=Path(t);bank=tmp/'frames152';bank.mkdir()
    for name in ['bank148','bank148.json']:(tmp/name).symlink_to(H/name)
    info=[]
    for j,r in enumerate(cap.recipes()):
        f=H/'frames152'/(r['key']+'.npz')
        if f.is_file():
            with np.load(f)as z:
                r=json.loads(str(z['meta']))
                for x in ['q','rgb']:np.save(bank/(r['key']+'-'+x+'.npy'),z[x])
        else:
            r['starts']=np.rint(np.linspace(0,r['n']-1,40)).astype(int).tolist()
            if r['style']=='recovery':r.update(targets=[],starts=[r['cut']])
            else:
                with np.load(H/r['path'])as z:r['events']=json.loads(str(z['events']))
        r['stop']=r['n'];info.append(r)
    (bank/'manifest.json').write_text(json.dumps(info))
    ds.configure(cfg,tmp)
    data=ds.metadata(cfg)
    print('metadata',len(data.priority),data.index(0),data.index(1),flush=True)
    from openpi.training import data_loader as dl
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
    ref=data.rows[0]['root'];model=cfg.actor.model
    c=get_openpi_config(model.openpi.config_name,model_path=model.model_path,repo_id=resolve_lerobot_repo_id(ref),data_kwargs=model.openpi_data)
    dc=c.data.create(c.assets_dirs,c.model)
    raw=dl.create_torch_dataset(dc,c.model.action_horizon,c.model)
    src=ds.Sources(bank,info,ds.table(info),raw)
    print('raw',src[0]['prompt'],flush=True)
    source=dl.transform_dataset(src,dc)
    a,b,c,d=[source[k] for k in (0,13460,13461,13462)]
    print('tags',a.keys(),a['actions'].shape,a['tokenized_prompt'][:14],b['tokenized_prompt'][:14],flush=True)
    assert np.array_equal(b['actions'],c['actions'])and not np.array_equal(b['tokenized_prompt'],c['tokenized_prompt'])
    for k in range(3):
        ix=ds.NEW+80*k
        print(info[k]['style'],data.lengths[ix-ds.BASE],data.priority[ix].min(),flush=True)
    print('pilot passed',flush=True)
    import collections
    print('pilot order',collections.Counter('normal' if ds.BASE<=n<ds.NEW else 'style' if n>=ds.NEW else 'recovery' if n>=ds.RAW else 'drop'for n in [data.index(j)for j in range(32)]),flush=True)
    for rank in (0,1):
        assert any(data.index(j)>=ds.BASE for j in range(rank,32,2))
    # Check the 149 continuation origin before switching.
    assert len(data.priority)==ds.NEW+len(data.pairs)
