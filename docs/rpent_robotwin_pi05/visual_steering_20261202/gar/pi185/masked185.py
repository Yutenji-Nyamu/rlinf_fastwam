"""Read-only comparison of the 185 cache. Store digests, never a frame, state or K/V."""
from pathlib import Path
import sys, json, os, hashlib
import numpy as np
from cross185 import views, read


def paths(root, part):
    path=root/'active'/f'64-{part}'
    slots=path/'slots.npy'
    assert hashlib.sha256(slots.read_bytes()).hexdigest()==read(path/'map.json')['sha']
    order=np.load(path/'order.npy')
    assert np.array_equal(np.load(slots)[order],np.arange(len(order)))
    return path,order


def source_data(d):
    base=d.parents[3]
    sys.path[:0]=[str(x) for x in [d,base/'training',base/'rlinf',base/'ops',
                      base/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar']]
    from omegaconf import OmegaConf
    os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',JAX_PLATFORMS='cpu')
    from style_data152 import Sources,table,read as info_for,BASE
    from openpi.training import data_loader as dl
    from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from gar_shared130 import digest
    cfg=OmegaConf.load(sorted(d.glob('trials/*/probe152/launches/*/size_ranking.yaml'))[-1])
    ref=read(d/'mix143.json')['all'][0]['root']
    model=cfg.actor.model
    c=get_openpi_config(model.openpi.config_name, model_path=model.model_path,
                         repo_id=resolve_lerobot_repo_id(ref),data_kwargs=model.openpi_data)
    dc=c.data.create(c.assets_dirs,c.model)
    info=info_for(cfg)
    ds=dl.transform_dataset(Sources(info,table(info),dl.create_torch_dataset(dc,160,c.model)),dc)
    def valid_tokens(frame,ia,ib):
        b=ds[int(frame)-BASE]
        mask=np.asarray(b['tokenized_prompt_mask'],bool)
        assert all(b['image_mask'].values()) and len(b['image_mask'])==3 and len(mask)==200
        n=int(mask.sum())
        assert mask[:n].all() and not mask[n:].any()
        def tag(slot):
            return digest((int(slot),np.asarray(b['tokenized_prompt'],'i8').tobytes(),
                           mask.tobytes(),b'\x01',b'\x01',b'\x01')).hex()
        return 768+n,tag(ia),tag(ib)
    return valid_tokens


def measure(blobs,slot,n,tag):
    index,ready,kv,image=blobs
    assert index[slot,0]==1 and index[slot,1:].tobytes().hex()==tag
    assert ready[slot].all()
    x=kv[slot].reshape(18,2,968,512)
    def sha(t):return hashlib.sha256(np.ascontiguousarray(t)).hexdigest()
    return dict(used=sha(x[:,:,:n]),padding=sha(x[:,:,n:]),image=sha(image[slot]))


def first(d,root,dst):
    path,a=paths(root,3)
    _,b=paths(root,4)
    v=views(path)
    common,i,j=np.intersect1d(a,b,assume_unique=True,return_indices=True)
    ok=np.where((common>=33540)&(v[0][i,0]==1))[0]
    assert len(ok)>=128
    selected=ok[np.linspace(0,len(ok)-1,128,dtype=int)]
    valid_tokens=source_data(d)
    data=[]
    for u in selected:
        x,y=int(i[u]),int(j[u])
        n,ta,tb=valid_tokens(a[x],x,y)
        data.append(dict(target=y,n=n,tag=tb,frame=int(a[x]),sha=measure(v,x,n,ta)))
    pairs=[]
    for x in (1131,1199):
        for slot in (x,x+1):
            n,ta,_=valid_tokens(a[slot],slot,slot)
            assert measure(v,slot,n,ta)
        r=v[2][x:x+2].reshape(2,18,2,968,512)
        assert np.array_equal(r[0,0],r[1,0]) and np.array_equal(v[3][x],v[3][x+1])
        different=(r[0]!=r[1]).any(axis=(0,1,3))
        pairs.append(dict(slots=[x,x+1],valid=n,valid_changed=int(different[:n].sum()),
                          padding_changed=int(different[n:].sum())))
    dst.write_text(json.dumps(dict(pairs=pairs,data=data)))
    print(len(data),max(z['target'] for z in data),pairs,flush=True)


def second(root,dst):
    path,b=paths(root,4)
    v=views(path)
    rec=read(dst)['data']
    matches=dict(used=0,padding=0,image=0)
    for z in rec:
        i=z['target']
        assert b[i]==z['frame']
        got=measure(v,i,z['n'],z['tag'])
        for key in matches:matches[key]+=int(got[key]==z['sha'][key])
    return dict(rows=len(rec),matched=matches)
