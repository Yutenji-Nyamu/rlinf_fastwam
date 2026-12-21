"""One source of truth for normal and recovery windows. Datasets are OpenPI-transformed by root."""
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from aligned141 import guide
from curriculum116 import probabilities
from label114 import draw_mask
from pool140_index import select
from size_pools import PoolWindows

BASE=Path(__file__).parent
POOLS=('retry75','placement75','prevent113','reopen113')


def source(job):
    cfg=yaml.safe_load(max(job.glob('launches/*/resolved.yaml')).read_bytes())
    return json.loads(Path(cfg['data']['size_manifest']).read_bytes()),cfg['actor']['model']['openpi_data']


def records(jobs, annotations=None):
    raw,norm=source(jobs/'gar117-guided')
    if raw!=source(jobs/'gar117-raw')[0] or list(raw)!=['raw']:
        raise ValueError('Official manifests disagree')
    labels=json.loads((BASE/'label114.json').read_bytes())['events']
    assert len(raw['raw'])==len(labels)==50
    rows=[]
    for i,(row,label)in enumerate(zip(raw['raw'],labels)):
        assert label['episode']==i and row['scene']==f'official-{i}'
        rows.append(dict(row,pool='raw',episode=i,events=label['spans']))
    if annotations is None:
        annotations=json.loads((BASE/'pool140d_labels.json').read_bytes())['episodes']
    by_episode={(r['pool'],r['episode']):r for r in annotations}
    assert len(annotations)==len(by_episode)==39
    for pool in POOLS:
        manifest,settings=source(jobs/f'slot2-{pool}-256-adamw')
        assert settings==norm and manifest['raw']==raw['raw']
        # "critical" is an interval view of the same official trajectories.
        for i,row in enumerate(manifest['recovery']):
            item=by_episode.pop((pool,i))
            meta=json.loads((Path(row['root'])/f'annotations/episode_{i:06d}.json').read_bytes())
            if not meta['success'] or meta['seed']!=item['seed'] or meta['spans']!=row['spans'] or row['spans']!=[item['span']]:
                raise ValueError((pool,i,'Mismatched recovery boundaries'))
            rows.append(dict(row,pool=pool,episode=i,events=item['targets'],prefix=meta['prefix']))
    assert not by_episode
    return rows,norm


def transformed(rows,model):
    from openpi.training import data_loader as dl
    from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    datasets={}
    for root in sorted({r['root']for r in rows}):
        config=get_openpi_config(model.openpi.config_name,model_path=model.model_path,
                                 repo_id=resolve_lerobot_repo_id(root),data_kwargs=model.openpi_data)
        dc=config.data.create(config.assets_dirs,config.model)
        ds=dl.create_torch_dataset(dc,config.model.action_horizon,config.model)
        datasets[root]=dl.transform_dataset(ds,dc)
    return datasets


class Mixed(PoolWindows):
    """Default is uniform by trajectory. Pass recovery_fraction=0 for exact raw-only draws."""
    def __init__(self,rows,datasets,seed,start_step,stop_step,*,recovery_fraction=None):
        if recovery_fraction is not None and not 0<=recovery_fraction<=1:
            raise ValueError('Need a fraction in [0,1]')
        self.fraction=recovery_fraction
        self.rows=rows
        super().__init__({'all':rows},datasets,seed,start_step,stop_step,32,True)
        # Identical to PoolWindows.__getitem__ cache IDs. Never flatten across different roots.
        self.blocks=[]
        self.priority=[]
        for row in rows:
            (a,b),=row['spans']
            if not 0<=a<b:raise ValueError((a,b))
            base=(self.vision_root_ids[row['root']]<<40)+row['offset']
            self.blocks.append([base+a,base+b])
            starts=np.arange(a,b)
            grid=np.full((b-a,50,14),5,np.uint8)
            if row['pool']=='raw':
                for k in range(4,0,-1):
                    grid[draw_mask(row['events'],starts,k)]=k
            else:
                for j,t in enumerate(starts):
                    for rank,(_,step,col)in enumerate(select(row['events'],t,b,4),1):
                        grid[j,step-t-1,col:col+(1 if col in (6,13) else 6)]=rank
            self.priority.append(grid)
        self.priority=np.concatenate(self.priority)
        self.blocks=np.asarray(self.blocks,np.int64)
        self.offsets=np.r_[0,np.cumsum(self.blocks[:,1]-self.blocks[:,0])[:-1]]
        order=self.blocks[:,0].argsort()
        self.blocks=self.blocks[order]
        self.offsets=self.offsets[order]
        if (self.blocks[1:,0]<self.blocks[:-1,1]).any():
            raise ValueError('Duplicate root/frame')
        self.normal=[r for r in rows if r['pool']=='raw']
        self.recover=[r for r in rows if r['pool']!='raw']

    def locate(self,ix):
        if self.fraction is None:return super().locate(ix)
        pos=self.start+ix
        group=self.recover if np.random.default_rng([141,self.seed,pos]).random()<self.fraction else self.normal
        rng=np.random.default_rng([self.seed,pos])
        row=group[rng.integers(len(group))]
        (a,b),=row['spans']
        frame=a+int(rng.integers(b-a))
        return row['pool'],row,frame,min(50,b-frame)

    def prepare(self,actions,keys,step,rank,*,budget=None):
        """Use on normalized CPU actions from the same minibatch and its size_visual_frame keys."""
        ids=np.asarray(keys,dtype=np.int64)
        j=np.searchsorted(self.blocks[:,0],ids,side='right')-1
        if (j<0).any() or (ids>=self.blocks[j,1]).any():
            raise ValueError('Outside a supervised interval')
        lookup=ids-self.blocks[j,0]+self.offsets[j]
        if budget is None:
            rng=np.random.default_rng([117,self.seed,rank,step])
            budget=rng.choice(5,len(ids),p=probabilities())
        k=np.broadcast_to(np.asarray(budget),(len(ids),))
        if not np.isin(k,np.arange(5)).all():raise ValueError('Expected budgets 0-4')
        known=torch.from_numpy(self.priority[lookup]<=k[:,None,None])
        n=torch.from_numpy(np.minimum(50,self.blocks[j,1]-ids))
        times=torch.arange(50)[None,:]
        valid=times<n[:,None]
        a=torch.as_tensor(actions,dtype=torch.float32,device='cpu')
        if a.shape!=(len(ids),50,32):raise ValueError('Need OpenPI 50x32 targets')
        # The transformed loader may already contain the handoff tail. Replace it
        # before it can influence even an unscored output through self-attention.
        answer=a[torch.arange(len(a))[:,None],torch.minimum(times,n[:,None]-1)]
        return answer,known,valid,guide(answer,known,valid)

    def batches(self,rank,workers=0):
        """B32 on two ranks. Yield OpenPI observation, answer, known, valid, guide, frame IDs."""
        from openpi.training import data_loader as dl
        from openpi.models.model import Observation
        sampler=torch.utils.data.DistributedSampler(self,num_replicas=2,rank=rank,shuffle=False)
        source=dl.TorchDataLoader(self,local_batch_size=16,sampler=sampler,
                                  num_workers=workers,framework='pytorch')
        for step,batch in zip(range(self.start//32,(self.start+len(self))//32),source):
            keys=batch.pop('size_visual_frame')
            lengths=batch.pop('size_action_count')
            x,m,ok,condition=self.prepare(batch.pop('actions'),keys,step,rank)
            if not torch.equal(ok.sum(1),torch.as_tensor(lengths)):
                raise ValueError('Loader and mask disagree on valid lengths')
            yield Observation.from_dict(batch),x,m,ok,condition,keys
