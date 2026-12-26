"""The previous GAR/OpenPI path for the drawer plus four other full-episode sources."""
import numpy as np,torch,hashlib,json,functools
from pathlib import Path
from functools import partial
from unittest.mock import patch
from omegaconf import OmegaConf,open_dict
import size_pools
import retry_data148 as prev
from guide182 import H
from frames182 import Pixels
RAW=13460
BASE=20080
NEW=BASE+RAW
STYLES=('normal','fast','careful','lift_high')
HERE=Path(__file__).resolve().parent
def get(p):return json.loads(p.read_bytes())
def mark(text,style):return 'Style: '+style+'. '+text if style else text
def path():return Path(get(HERE/'active159.json')['map']).parents[2]
def edges(w):return get(path()/f'draws{w}.json')['edges']
def block(step,width):
    import bisect
    return bisect.bisect_right(edges(width),step)-1

class Sources:
    def __init__(self,info,lookup,original):
        self.map=lookup;self.rows=info;self.normal=original
    def __len__(self):return len(self.map)+RAW
    @functools.lru_cache(maxsize=64)
    def episode(self,j):
        r=self.rows[j];p=Path(r['folder'])
        rgb=Pixels(p) if r['source']=='replayed' else np.load(p/'rgb.npy',mmap_mode='r')
        q=np.load(p/'q.npy',mmap_mode='r')
        return rgb,q
    def __getitem__(self,i):
        if i<RAW:
            d=dict(self.normal[i]);d['prompt']=mark(str(d['prompt']),'normal')
            return d
        j,k,drop=map(int,self.map[i-RAW])
        r=self.rows[j];t=r['starts'][k]
        rgb,q=self.episode(j)
        a=q[np.minimum(np.arange(1,H+1)+t,r['stop'])]
        style='' if drop or r['style'] in ('recovery','follow')else r['style']
        d={'observation.state':torch.from_numpy(np.array(q[t],np.float32)),'action':torch.from_numpy(np.array(a,np.float32)),'prompt':mark(r['text'],style)}
        for v,x in zip(('cam_high','cam_left_wrist','cam_right_wrist'),rgb[t]):
            d['observation.images.'+v]=torch.from_numpy(x.copy()).permute(2,0,1).float()/255
        return d

def table(info):
    return np.concatenate([np.column_stack([np.full(n*mul,i,dtype='i4'),np.arange(n*mul,dtype='i4')//mul,np.arange(n*mul,dtype='i4')%mul])
             for i,r in enumerate(info)for n in [len(r['starts'])] for mul in [1+int(r['style']in STYLES)]])

class Render(prev.Retry):
    def __init__(self,*args,info,style_source=None,fill=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.style=style_source;self.info=info
        self.width=int(args[5] if len(args)>5 else kwargs.get('global_batch',32))
        self.start=self.start//32*self.width;self.count=self.count//32*self.width
        self.pairs=table(info)
        self.catalog=tuple(np.load(path()/(f+'.npy'),mmap_mode='r')for f in ('catalog','lengths'))
        self.priority=self.catalog[0];self.lengths=self.catalog[1][BASE:]
        self.fill=fill
        self.draws=np.load(path()/f'draws{self.width}.npy',mmap_mode='r')
        assert len(self.priority)==NEW+len(self.pairs)
    def index(self,ix):
        if self.fill is not None:return int(self.fill[ix%len(self.fill)])
        return int(self.draws[(self.start+int(ix))%len(self.draws)])
    def __getitem__(self,ix):
        frame=self.index(ix)
        if frame<BASE:return super().__getitem__(ix)
        return dict(self.style[frame-BASE],size_action_count=np.int32(self.lengths[frame-BASE]),size_visual_frame=np.int64(frame))
def read(cfg):
    x=(Path(cfg.actor.retry_root148)/'dense158/manifest159.json').read_bytes()
    assert hashlib.sha256(x).hexdigest()==cfg.actor.dataset152
    return json.loads(x)
def order(cfg):
    if cfg.actor.get('fill159',False):return np.load(Path(cfg.actor.map159).parent/'order.npy')
def metadata(cfg):
    pools=get(Path(cfg.actor.mix142))
    return Render(pools,{r['root']:None for r in pools['all']},int(cfg.actor.seed),0,cfg.runner.max_steps,int(cfg.actor.global_batch_size),info=read(cfg),fill=order(cfg))
def configure(cfg,root):
    root=path()
    cfg=prev.configure(cfg,root)
    info=(root/'dense158/manifest159.json').read_bytes()
    with open_dict(cfg.actor):
        cfg.actor.dataset152=hashlib.sha256(info).hexdigest()
        cfg.actor.new152=get(root/'population.json')['expanded']-NEW
        cfg.actor.speed152='original'
    return cfg
def loader(cfg,world,rank):
    from openpi.training import data_loader as dl
    from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    copy=OmegaConf.create(OmegaConf.to_container(cfg,resolve=False))
    copy.data.size_manifest=cfg.actor.mix142
    root=Path(cfg.actor.retry_root148)
    ref=get(Path(cfg.actor.mix142))['all'][0]['root']
    model=cfg.actor.model
    c=get_openpi_config(model.openpi.config_name,model_path=model.model_path,repo_id=resolve_lerobot_repo_id(ref),data_kwargs=model.openpi_data)
    dc=c.data.create(c.assets_dirs,c.model)
    info=read(cfg)
    create=dl.create_torch_dataset
    source=Sources(info,table(info),create(dc,H,c.model))
    f=partial(Render,extra=prev.attach(cfg,root),info=info,style_source=dl.transform_dataset(source,dc),fill=order(cfg))
    with patch.object(dl,'create_torch_dataset',lambda dc,h,model:create(dc,H,model)),patch.object(size_pools,'PoolWindows',f):
        return size_pools.build_loader(copy,world,rank)
def channel_index(data):
    channels=np.empty(len(data.priority),dtype=np.uint8)
    channels[:RAW]=1;channels[RAW:BASE]=8;channels[BASE:NEW]=0
    table0=np.asarray([10 if r['style']=='follow' else 9 if r['style']=='recovery' else 2*STYLES.index(r['style'])for r in data.info],dtype='u1')
    channels[NEW:]=table0[data.pairs[:,0]]+data.pairs[:,2]
    return channels
def record_channels(stats,lookup,keys):
    idx=torch.as_tensor(keys).detach().cpu().numpy().reshape(-1)
    bins=np.bincount(lookup[idx],minlength=11)
    stats['follow']=stats.get('follow',0)+int(bins[10])
    stats['raw']+=int(bins[:8].sum()+bins[10])
    stats['styles']+=int(bins[:8:2].sum())
    stats['recovery']+=int(bins[8:10].sum())
    stats['added']+=int(((idx>=18823)&(idx<BASE)).sum())
    old=stats.get('channels152',[0]*11)
    stats['channels152']=[a+b for a,b in zip(old,bins.tolist())]
