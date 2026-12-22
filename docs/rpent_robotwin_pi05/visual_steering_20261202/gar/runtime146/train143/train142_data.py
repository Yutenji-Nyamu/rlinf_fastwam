"""Uniform supervised starts. Keep original 0..13459 frame IDs for the official bank."""
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import numpy as np
from omegaconf import OmegaConf
import size_pools
from mix141 import Mixed, records

RAW = 13460
REC = 5363 + 1245


def manifest(jobs):
    rows, _ = records(jobs)
    roots = sorted({r['root'] for r in rows if r['pool']!='raw'})
    # The cache is tied to the recovery files, frame order, transforms and the frozen model.
    h = hashlib.sha256()
    for root in roots:
        for path in sorted(p for p in Path(root).rglob('*') if p.is_file()):
            stat = path.stat()
            h.update(f'{path} {stat.st_size} {stat.st_mtime_ns}\n'.encode())
    body = json.dumps({'all': rows},sort_keys=True,ensure_ascii=False)
    h.update(body.encode())
    here=Path(__file__).parent.parent
    assert json.loads(body)==json.loads((here/'train142/mix142.json').read_bytes())
    source=here/'recovery142'
    more=json.loads((source/'teachers/route142_manifest.json').read_bytes())['rows']
    assert len(rows)==89 and len(more)==19
    assert len({r['scene'] for r in more})==19 and sum(len(r['events']) for r in more)==88
    added=hashlib.sha256(json.dumps(more,sort_keys=True).encode())
    offset=0
    for i,r in enumerate(more):
        assert r['episode']==i and r['offset']==offset and r['pool']=='recovery142'
        assert r['spans'][0][0]==0 and Path(r['root'])==source/'teachers'
        offset+=r['spans'][0][1]
        added.update(hashlib.sha256((source/f'teachers/data/chunk-000/episode_{i:06d}.parquet').read_bytes()).digest())
    assert offset==1245
    return json.dumps({'all':rows+more},sort_keys=True,ensure_ascii=False),h.hexdigest(),added.hexdigest()


class Windows(Mixed):
    def __init__(self, pools, datasets, seed, start_step, stop_step, global_batch=32, vision_keys=True):
        assert tuple(pools)==('all',) and global_batch==32 and vision_keys
        rows = pools['all']
        super().__init__(rows,datasets,seed,start_step,stop_step)
        self.ends = np.cumsum([r['spans'][0][1]-r['spans'][0][0] for r in rows])
        assert len(rows)==108 and self.ends[88]==18823 and self.ends[49]==RAW and self.ends[-1]==RAW+REC
        for row,end in zip(rows[:50],self.ends):
            assert row['pool']=='raw' and row['offset']+row['spans'][0][1]==end
        # One contiguous frame index per *valid* start, independent of source offsets.
        self.blocks = np.stack([np.r_[0,self.ends[:-1]],self.ends],axis=1)
        self.offsets = self.blocks[:,0]

    def index(self,ix):
        return int(np.random.default_rng([self.seed,self.start+ix]).integers(RAW+REC))

    def at(self,frame):
        ep = self.ends.searchsorted(frame,side='right')
        row = self.rows[ep]
        left = int(self.ends[ep])-frame
        return row['pool'],row,row['spans'][0][1]-left,min(50,left)

    def locate(self,ix):
        return self.at(self.index(ix))

    def __getitem__(self,ix):
        frame = self.index(ix)
        _,r,t,n = self.at(frame)
        item = self.datasets[r['root']][r['offset']+t]
        return dict(item,size_action_count=np.int32(n),size_visual_frame=np.int64(frame))


def loader(cfg,world,rank):
    copy = OmegaConf.create(OmegaConf.to_container(cfg,resolve=False))
    copy.data.size_manifest = cfg.actor.mix142
    with patch.object(size_pools,'PoolWindows',Windows):
        return size_pools.build_loader(copy,world,rank)


def metadata(cfg):
    pools = json.loads(Path(cfg.actor.mix142).read_bytes())
    datasets = {r['root']:None for r in pools['all']}
    return Windows(pools,datasets,int(cfg.actor.seed),0,cfg.runner.max_steps)
