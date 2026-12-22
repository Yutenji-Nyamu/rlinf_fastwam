"""Sampler overlay for the one-step GAR recipe, preserving the exact old item stream outside the boost."""
import hashlib,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import size_pools
from omegaconf import OmegaConf
from train142_data import Windows
from pool140_index import select
OLD=20068
N=12
EVENTS=(('clear_open',12,6),('clear',24,0),('approach_pick',40,0))

def changed_index(seed,absolute,targets):
    # Select a random position in each block of 100 draws. Avoid bias to a fixed DDP rank.
    block,offset=divmod(absolute,100)
    rng=np.random.default_rng([148,seed,block])
    if int(rng.integers(100))==offset:
        return int(targets[int(rng.integers(len(targets)))])
    return None

class Captured:
    """One real observation and 50 expert commands. No synthetic images at steps 101..149."""
    def __init__(self,root,info):
        self.examples=[]
        for r in info['rows']:
            f=root/(r['key']+'.npz')
            assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256']
            with np.load(f,allow_pickle=False)as a:
                self.examples.append((a['rgb'],a['state'],a['actions'],str(a['task'])))
    def __len__(self):return len(self.examples)
    def __getitem__(self,k):
        rgb,state,actions,task=self.examples[k]
        item={'observation.state':torch.from_numpy(state.copy()),'action':torch.from_numpy(actions.copy()),'prompt':task}
        for view,image in zip(('cam_high','cam_left_wrist','cam_right_wrist'),rgb):
            item['observation.images.'+view]=torch.from_numpy(image.copy()).permute(2,0,1).float()/255
        return item

def attach(cfg,root):
    from openpi.training import data_loader as dl
    from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    h=hashlib.sha256((root/'bank148.json').read_bytes()).hexdigest()
    info=json.loads((root/'bank148.json').read_bytes())
    assert len(info['rows'])==N and info['steps']==50 and info['cut']==100
    # The recovery bank gets a distinct name and size. The original and earlier recovery banks stay intact.
    assert cfg.actor.addition143.endswith(h)
    model=cfg.actor.model
    ref=json.loads(Path(cfg.actor.mix142).read_bytes())['all'][-1]['root']
    config=get_openpi_config(model.openpi.config_name,model_path=model.model_path,
        repo_id=resolve_lerobot_repo_id(ref),data_kwargs=model.openpi_data)
    dc=config.data.create(config.assets_dirs,config.model)
    return dl.transform_dataset(Captured(root/'bank148',info),dc)

class Retry(Windows):
    def __init__(self,*args,extra=None,**kw):
        super().__init__(*args,**kw)
        self.extra=extra
        mask=self.priority<=4
        v=mask[:,[11,23,39],[6,0,0]].all(1)&(mask.sum((1,2))==13)
        self.focus=np.r_[np.flatnonzero(v),np.arange(OLD,OLD+N)]
        assert len(self.focus)==16
        pattern=np.full((N,50,14),5,dtype=np.uint8)
        for rank,(_,t,j)in enumerate(select(EVENTS,0,50,4),1):
            pattern[:,t-1,j:j+(1 if j==6 else 6)]=rank
        self.priority=np.concatenate((self.priority,pattern))
        # Each new observation names one independent 50-step answer. Do not let
        # neighbouring frame IDs shorten the valid horizon to 12, 11, ..., 1.
        positions=np.arange(OLD,OLD+N,dtype=np.int64)
        self.blocks=np.vstack((self.blocks,np.c_[positions,positions+50]))
        self.offsets=np.r_[self.offsets,positions]
    def index(self,ix):
        new=changed_index(self.seed,self.start+ix,self.focus)
        return super().index(ix) if new is None else new
    def at(self,frame):
        if frame<OLD:return super().at(frame)
        if not OLD<=frame<OLD+N:raise IndexError(frame)
        return 'retry148',dict(root='retry148',offset=frame-OLD,events=EVENTS),0,50
    def __getitem__(self,ix):
        frame=self.index(ix)
        if frame<OLD:
            _,r,t,n=super().at(frame)
            item=self.datasets[r['root']][r['offset']+t]
        else:
            item=self.extra[frame-OLD]
            n=50
        return dict(item,size_action_count=np.int32(n),size_visual_frame=np.int64(frame))

def metadata(cfg):
    pools=json.loads(Path(cfg.actor.mix142).read_bytes())
    return Retry(pools,{r['root']:None for r in pools['all']},int(cfg.actor.seed),0,cfg.runner.max_steps)

def loader(cfg,world,rank):
    from functools import partial
    copy=OmegaConf.create(OmegaConf.to_container(cfg,resolve=False))
    copy.data.size_manifest=cfg.actor.mix142
    data=attach(cfg,Path(cfg.actor.retry_root148))
    with patch.object(size_pools,'PoolWindows',partial(Retry,extra=data)):
        return size_pools.build_loader(copy,world,rank)

def configure(cfg,root):
    from omegaconf import open_dict
    h=hashlib.sha256((root/'bank148.json').read_bytes()).hexdigest()
    with open_dict(cfg.actor):
        cfg.actor.retry_root148=str(root)
        if not cfg.actor.addition143.endswith(h):
            cfg.actor.addition143+='-retry-'+h
    return cfg
