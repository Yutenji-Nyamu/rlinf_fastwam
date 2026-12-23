"""Direct text conditioning, sharing the original observation/action preprocessing and teacher masks."""
import numpy as np,torch,hashlib,json
from pathlib import Path
from functools import partial
from unittest.mock import patch
from omegaconf import OmegaConf,open_dict
from label114 import draw_mask
import size_pools
import retry_data148 as prev
RAW=13460
BASE=20080
NEW=BASE+RAW
STYLES=('normal','fast','careful','lift_high')
def mark(text,style):
    return 'Style: '+style+'. '+text if style else text

class Sources:
    def __init__(self,path,info,lookup,original):
        self.map=lookup
        self.normal=original
        self.rows=info
        self.h=path
        self.arr={}
    def __len__(self):return len(self.map)+RAW
    def __getitem__(self,i):
        if i<RAW:
            d=dict(self.normal[i])
            d['prompt']=mark(str(d['prompt']),'normal')
            return d
        j,k,drop=self.map[i-RAW]
        r=self.rows[j]
        if j not in self.arr:
            folder=self.h/r['key']
            self.arr[j]=tuple(np.load(folder/(x+'.npy'),mmap_mode='r')for x in ('rgb','q'))
        rgb,q=self.arr[j]
        t=r['starts'][k]
        act=q[np.minimum(np.arange(1,51)+t,r['stop'])]
        style=''if drop or r['style'] in ('recovery','follow')else r['style']
        d={'observation.state':torch.from_numpy(q[t].copy()),'action':torch.from_numpy(act.copy()),'prompt':mark(r['text'],style)}
        for v,a in zip(('cam_high','cam_left_wrist','cam_right_wrist'),rgb[t]):
            d['observation.images.'+v]=torch.from_numpy(a.copy()).permute(2,0,1).float()/255
        return d

def table(info):
    return [(j,k,drop)for j,r in enumerate(info)for k in range(len(r['starts']))for drop in range(1 if r['style'] in ('recovery','follow') else 2)]

# One rate for the whole batch. The four tagged streams and recovery each get 16%.
FOLLOW_RATE=.20
DECISION_RATE=.50

def hint_table(r,times):
    # A full trajectory remains available. A route goal is mandatory whenever visible.
    n=len(times)
    result=np.full((n,50,14),5,np.uint8)
    valid=(np.arange(50)[None,:]+times[:,None])<r['stop']
    if r.get('events'):
        for k in range(4,0,-1):result[draw_mask(r['events'],times,k)]=k
    result[~valid]=5
    j=r['col']
    for i,(t,goal) in enumerate(zip(times,r['guide'])):
        if goal==0:continue
        # The distinguishing target gets the first slot. Additional targets follow the old schedule.
        at=goal-t-1
        assert 0<=at<50 and valid[i,at]
        result[i]=np.minimum(5,result[i]+1)
        result[i,at,j:j+6]=0
    return result

def edges(width):
    return (0,33500,66500,100000) if width==32 else (0,25000,50000,75000,100000)
def block(step,width):
    import bisect
    return bisect.bisect_right(edges(width),step)-1
def order(cfg):
    if cfg.actor.get('fill159',False):
        return np.load(Path(cfg.actor.map159).parent/'order.npy')
    return None

class Render(prev.Retry):
    def __init__(self,*args,info,style_source=None,probe=False,fill=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.style=style_source;self.probe=probe
        self.width=int(args[5] if len(args)>5 else kwargs.get('global_batch',32))
        self.start=self.start//32*self.width
        self.count=self.count//32*self.width
        self.parts=3 if self.width==32 else 4
        self.phase={}
        self.info=info
        self.fill=fill
        self.pairs=table(info)
        self.alt={k:{}for k in STYLES[1:]}
        self.rec=[];self.route={};self.follow=[]
        self.engage=[]
        pos=NEW
        mask=[];spans=[]
        for r in info:
            times=np.array(r['starts']);n=len(times)
            if r['style']!='recovery':
                self.phase[pos]=(r['starts'][0]+r['seed'])%self.parts
            out=np.full((n,50,14),5,np.uint8)
            if r['style']=='follow':
                out=hint_table(r,times)
                begin,end=r['focus']
                assert int(times[0])<=begin<=end<int(r['stop'])
                part=self.route.setdefault(r['group'],[])
                part.append((pos,n,begin-int(times[0]),end-begin+1))
                self.follow.extend(range(pos,pos+n))
                mul=1
            elif r['style']=='recovery':
                for i,t in enumerate(times):
                    h=0
                    for when,col in r['targets']:
                        if 0<=when-t-1<50 and h<4:
                            h+=1
                            out[i,when-t-1,col:col+(1 if col==6 else 6)]=h
                    self.rec.append(pos+i)
                    if t==r['cut'] or (r['tag']=='regrasp'and t==r['cut']+24):self.engage.append(pos+i)
                mul=1
            else:
                for k in range(4,0,-1):
                    out[draw_mask(r['events'],times,k)]=k
                self.alt[r['style']][r['episode']]=(pos,n)
                mul=2
            spans.extend(np.repeat(np.minimum(50,r['stop']-times),mul))
            mask.append(out.repeat(mul,axis=0))
            pos+=n*mul
        self.route=list(self.route.values())
        assert len(self.route)==93 and len(self.follow)>60000
        self.priority=np.concatenate([self.priority,self.priority[:RAW],*mask])
        self.keys=sorted(self.alt['fast'])
        assert pos==NEW+len(self.pairs)==len(self.priority)
        assert len(self.keys)==34 and all(sorted(s)==self.keys for s in self.alt.values())
        self.lengths=np.array([min(50,int(e)-t) for j,e in enumerate(self.ends[:50]) for t in range(int(self.blocks[j,0]),int(e))]+spans)
        idx=np.arange(BASE,pos)
        self.blocks=np.vstack([self.blocks,np.c_[idx,idx+self.lengths]])
        self.offsets=np.r_[self.offsets,idx]
        # Any semantic event beyond official success is invalid even if the expert tape originally ran longer.
        suffix=self.priority[BASE:]
        suffix[np.arange(50)[None,:]>=self.lengths[:,None]]=5
    def index(self,ix):
        if self.fill is not None:return int(self.fill[ix%len(self.fill)])
        pos=self.start+int(ix)
        if self.probe:pos%=128
        part=block(pos//self.width,self.width)
        # Exactly one focused recovery draw per 100, counted inside the recovery share.
        special=prev.changed_index(self.seed,pos,self.focus)
        if special is not None:return special
        rng=np.random.default_rng([159,self.seed,pos])
        draw=int(rng.integers(99))
        def pick(n,offset=0):
            delta=(part-offset)%self.parts
            if delta>=n:return 0
            return delta+self.parts*int(rng.integers(1+(n-1-delta)//self.parts))
        if draw<20:
            rows=self.route[int(rng.integers(len(self.route)))]
            start,n,edge,size=rows[int(rng.integers(len(rows)))]
            if rng.random()<DECISION_RATE:
                return start+edge+pick(size,self.phase[start]+edge)
            return start+pick(n,self.phase[start])
        if draw<35:
            if rng.random()<len(self.rec)/(6608+len(self.rec)):
                pool=self.engage if rng.random()<.25 else self.rec
                return int(pool[rng.integers(len(pool))])
            return RAW+(pick(6608,RAW) if self.width==64 else int(rng.integers(6608)))
        mode=(draw-35)//16
        drop=int(rng.random()<.05)
        if mode==0:
            f=pick(RAW) if self.width==64 else int(rng.integers(RAW))
            return f if drop else BASE+f
        j=self.keys[int(rng.integers(len(self.keys)))]
        start,count=self.alt[STYLES[mode]][j]
        return start+2*pick(count,self.phase[start])+drop
    def __getitem__(self,ix):
        f=self.index(ix)
        if f<BASE:return super().__getitem__(ix)
        item=self.style[f-BASE]
        return dict(item,size_action_count=np.int32(self.lengths[f-BASE]),size_visual_frame=np.int64(f))
def read(cfg):
    x=(Path(cfg.actor.retry_root148)/'dense158/manifest159.json').read_bytes()
    assert hashlib.sha256(x).hexdigest()==cfg.actor.dataset152
    return json.loads(x)
def metadata(cfg):
    pools=json.loads(Path(cfg.actor.mix142).read_bytes())
    return Render(pools,{r['root']:None for r in pools['all']},int(cfg.actor.seed),0,cfg.runner.max_steps,int(cfg.actor.global_batch_size),
                  info=read(cfg),probe=cfg.runner.max_steps==12,fill=order(cfg))
def configure(cfg,root):
    cfg=prev.configure(cfg,root)
    info=(root/'dense158/manifest159.json').read_bytes()
    with open_dict(cfg.actor):
        cfg.actor.dataset152=hashlib.sha256(info).hexdigest()
        cfg.actor.new152=len(table(json.loads(info)))
        cfg.actor.speed152=json.loads((root/'speed152.json').read_bytes())if (root/'speed152.json').is_file()else 'original'
    return cfg
def loader(cfg,world,rank):
    from openpi.training import data_loader as dl
    from rlinf.data.storage.lerobot import resolve_lerobot_repo_id
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    copy=OmegaConf.create(OmegaConf.to_container(cfg,resolve=False))
    copy.data.size_manifest=cfg.actor.mix142
    path=Path(cfg.actor.retry_root148)
    mx=json.loads(Path(cfg.actor.mix142).read_bytes())
    ref=mx['all'][0]['root']
    model=cfg.actor.model
    c=get_openpi_config(model.openpi.config_name,model_path=model.model_path,repo_id=resolve_lerobot_repo_id(ref),data_kwargs=model.openpi_data)
    dc=c.data.create(c.assets_dirs,c.model)
    info=read(cfg)
    raw=dl.create_torch_dataset(dc,c.model.action_horizon,c.model)
    source=Sources(path/'dense158',info,table(info),raw)
    f=partial(Render,extra=prev.attach(cfg,path),info=info,style_source=dl.transform_dataset(source,dc),probe=cfg.runner.max_steps==12,fill=order(cfg))
    with patch.object(size_pools,'PoolWindows',f):return size_pools.build_loader(copy,world,rank)

def channel_index(data):
    # Adjacent bins per style: text present, then hidden. Recoveries have no style.
    channels=np.empty(len(data.priority),dtype=np.uint8)
    channels[:RAW]=1
    channels[RAW:BASE]=8
    channels[BASE:NEW]=0
    for i,(j,_,hidden) in enumerate(data.pairs,NEW):
        style=data.info[j]['style']
        channels[i]=10 if style=='follow' else 9 if style=='recovery' else 2*STYLES.index(style)+hidden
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
