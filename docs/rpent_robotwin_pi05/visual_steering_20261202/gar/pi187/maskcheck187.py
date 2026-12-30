"""Read-only check of the actual 187 input masks and K/V. Adapted from pi185/masked185 and cross185."""
from pathlib import Path
import sys, json, os, hashlib,time
import numpy as np
R=Path(__file__).resolve().parent
G=R.parents[1]
T=G/'handoff182/pi187'
J=T/'joint185'
D=G/'main187-joint-64-12'
F=R.parent/'five182'
PREV=R/'reference-kv187.json'
read=lambda p:json.loads(p.read_bytes())
def views(path):
    lease=read(path/'lease.json')
    def view(name,size):
        file,dev,ino,n=lease[name]
        with open(file,'rb') as src:
            st=os.fstat(src.fileno())
            assert st.st_uid==os.getuid() and (st.st_dev,st.st_ino,st.st_size)==(dev,ino,n)
            assert n==size*lease['slots']
            return np.memmap(src,mode='r',dtype='u1',shape=(lease['slots'],size))
    return [view(k,n) for k,n in [('index',33),('ready',3),('data',17842176),('features',3145728)]]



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



def first():
    path,a=paths(J,1)
    _,b=paths(J,2)
    v=views(path)
    common,i,j=np.intersect1d(a,b,assume_unique=True,return_indices=True)
    ok=np.where((common>=33540)&(v[0][i,0]==1))[0]
    assert len(ok)>=128 and read(path/'lease.json')['active']
    selected=ok[np.linspace(0,len(ok)-1,128,dtype=int)]
    print(len(ok),'common frames',flush=True)
    valid_tokens=source_data(D)
    data=[]
    for u in selected:
        x,y=int(i[u]),int(j[u])
        n,ta,tb=valid_tokens(a[x],x,y)
        data.append(dict(target=y,n=n,tag=tb,frame=int(a[x]),sha=measure(v,x,n,ta)))
    assert len(data)==128
    PREV.write_text(json.dumps(dict(data=data)))
    print('reference',len(data),flush=True)
def second():
    path,b=paths(J,2)
    v=views(path)
    rec=read(PREV)['data']
    matches=dict(used=0,padding=0,image=0)
    for z in rec:
        i=z['target']
        assert b[i]==z['frame']
        got=measure(v,i,z['n'],z['tag'])
        for key in matches:matches[key]+=int(got[key]==z['sha'][key])
    return dict(rows=len(rec),matched=matches)
def watch():
    old=read(G/'handoff182/pi185/masked185-5.json')
    assert len(read(PREV)['data'])==128
    print('waiting for segment 3',flush=True)
    stop=time.monotonic()+10800
    while time.monotonic()<stop:
        p=read(F/'foreground.json')
        if p.get('name')=='pi187_train' and p.get('part')==2 and p['phase']=='run':
            report=dict(reference_185=old,actual_187=second(),checked_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            print(report,flush=True)
            (R/'checkedkv187.json').write_text(json.dumps(report))
            return
        if p.get('part',0)>2:raise RuntimeError('missed cache')
        time.sleep(15)
    raise TimeoutError('cache check')
if __name__=='__main__':
    if sys.argv[1]=='first':first()
    elif sys.argv[1]=='watch':watch()
