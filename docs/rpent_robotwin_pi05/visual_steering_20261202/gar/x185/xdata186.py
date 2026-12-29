"""GAR 186 X-VLA data deck. Deploy as review146/x186/xdata.py beside x185.

Keep the accepted 185 X encoding and the actual window IDs from pi185.
Only the new post-takeover suffixes need additional EE conversion.
"""
from pathlib import Path
import hashlib
import importlib.util
import os
import time
import numpy as np

X = Path(__file__).resolve().parent
A = X.parent / 'five182'
G = X.parents[1]
H = G / 'handoff182'
POOL = H / 'joint185'
D = H / 'x186'
WEIGHTS = D / 'base'
KIN = D / 'kinematics.npz'
STEPS, BATCH = 30000, 256
GUIDE_SEED = 1000
SPLIT = tuple(float(i) for i in os.getenv('X186_POSE_MIX', '0.5,0.25,0.25').split(','))
assert len(SPLIT) == 3 and min(SPLIT) >= 0 and abs(sum(SPLIT)-1) < 1e-8
DRAW = 'b922f68a66bcf441cc50183b16550058e73767cab562b8e9c93e610fa20403a8'
MANIFEST = '9e7a1de2c4ad3acc836471f34d97261e6de5d92dd520a5e6af98d9bd05dd1a45'
OLD_N = 599683

# Load the same 185 frame reader and kinematics privately. Its globals must
# point at our new table, including when a forkserver reader imports this file.
spec = importlib.util.spec_from_file_location('_xread185', X.parent/'x185/xdata.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
old.D = D
read, write, digest, UPSTREAM = old.read, old.write, old.digest, old.UPSTREAM
resize = old.resize


class Frames(old.Frames):
    pass


class FK(old.FK):
    def __init__(self, path=KIN):
        super().__init__(path)


def source_dir():
    names = ('base/model.safetensors','kinematics.npz','lookup.npy','actions.npy','proprio.npy',
             'draws.npy','sources.json','prompts.json','prepared.json')
    return next(d for d in (H/'x185b128',H/'x185') if all((d/n).is_file() for n in names))


def prepare():
    from xmodel import encode
    t = time.monotonic()
    D.mkdir(exist_ok=True)
    marker = D/'prepared.json'
    if marker.exists():
        meta = read(marker)
        assert (meta['batch'],meta['steps'],meta['version']) == (BATCH,STEPS,186)
        assert meta['draws']==digest(D/'draws.npy') and meta['base']==UPSTREAM
        assert meta['source_draws']==DRAW and meta['manifest']==MANIFEST
        assert tuple(meta['pose_mix'])==SPLIT
        print('verified X186 inputs',meta)
        return
    assert not (D/'run/latest.json').exists()
    src = source_dir()
    for name in ('base','kinematics.npz'):
        if not (D/name).exists():
            (D/name).symlink_to((src/name).resolve(strict=True))
        assert (D/name).samefile(src/name)
    assert digest(WEIGHTS/'model.safetensors') == UPSTREAM
    oldmeta = read(src/'prepared.json')
    assert oldmeta['base']==UPSTREAM and oldmeta['starts']==OLD_N
    assert oldmeta['draws']==digest(src/'draws.npy')
    assert digest(POOL/'dense158/manifest159.json') == MANIFEST
    pop = read(POOL/'population.json')
    rows = read(POOL/'dense158/manifest159.json')
    sources = read(src/'sources.json')
    prompts = read(src/'prompts.json')
    extra = rows[len(sources)-108:]
    assert rows[:-86]==read(H/'joint/dense158/manifest159.json')
    assert len(sources)==2713 and len(extra)==86 and extra==read(H/'recovery185/pi185-candidate.json')['items']
    assert pop['episodes']==2799 and pop['starts']-12==617684
    stream = np.load(POOL/'draws64.npy',mmap_mode='r').reshape(-1)
    assert len(stream)==8000000 and hashlib.sha256(stream).hexdigest()==DRAW
    ids = stream[:STEPS*BATCH]
    assert ids.min()>=0 and ids.max()<pop['expanded']
    assert not np.any((20068<=ids)&(ids<20080))
    oldload = lambda name: np.load(src/(name+'.npy'),mmap_mode='r')
    tables, states, actions = [oldload('lookup')], [oldload('proprio')], [oldload('actions')]
    first = len(tables[0])
    assert states[0].shape==(first,20) and actions[0].shape==(OLD_N,20)
    lengths = np.load(POOL/'lengths.npy')
    assert first+18001==pop['expanded']==len(lengths)
    fk = FK()
    count = OLD_N
    for row in extra:
        assert row['source']=='replayed' and row['style']=='recovery'
        assert row['success'] and row['stable'] and row['stop']==row['n']
        a,b = row['cut'],row['stop']
        assert row['starts']==list(range(a,b)) and a<b
        folder = Path(row['folder'])
        q = np.load(folder/'q.npy',mmap_mode='r')[a:b+1]
        assert q.shape==(b-a+1,14) and np.isfinite(q).all()
        ee = encode(fk.ee(q))
        assert ee.shape==(b-a+1,20) and np.isfinite(ee).all()
        if row['text'] not in prompts:
            prompts.append(row['text'])
        table = np.empty((b-a,4),dtype=np.int32)
        table[:,0],table[:,1] = len(sources),np.arange(a,b)
        table[:,2],table[:,3] = prompts.index(row['text']),np.arange(count,count+b-a)
        assert np.array_equal(lengths[first+count-OLD_N:first+count-OLD_N+b-a],
                              np.minimum(160,np.arange(b-a,0,-1)))
        sources.append([row['source'],str(folder)])
        tables.append(table)
        states.append(ee[:-1])
        actions.append(ee[1:])
        count += b-a
    assert count==617684 and len(sources)==2799
    lookup = np.concatenate(tables)
    assert (lookup[ids,3]>=0).all() and (lengths[ids]>0).all()
    assert np.array_equal(lookup[first:,3],np.arange(OLD_N,count))
    for name,value in [('lookup',lookup),('proprio',np.concatenate(states)),
                       ('actions',np.concatenate(actions)),('draws',ids)]:
        np.save(D/(name+'.npy'),value,allow_pickle=False)
    write(D/'sources.json',sources)
    write(D/'prompts.json',prompts)
    # One sequence ID can index both a style-tagged and plain observation.
    # The column for physical labels is independent of that style duplication.
    roles = ['normal','fast','careful','lift_high','recovery','follow']
    ep_task = np.array([0]*108+[r['t'] for r in rows],dtype='i1')
    ep_role = np.array([0]*50+[4]*58+[roles.index(r['style']) for r in rows],dtype='i1')
    tasks = ep_task[lookup[ids,0]]
    kinds = ep_role[lookup[ids,0]]
    # Legacy normals and recoveries are identified by their published ranges.
    legacy = ids<old.NEW
    kinds[legacy] = 0
    kinds[(ids>=old.RAW)&(ids<20068)] = 4
    distinct = np.unique(ids)
    result = dict(version=186,batch=BATCH,steps=STEPS,episodes=len(sources),starts=count,
                  draws=digest(D/'draws.npy'),base=UPSTREAM,manifest=MANIFEST,source_draws=DRAW,
                  pose_mix=list(SPLIT),mask_seed=GUIDE_SEED,active=len(distinct),
                  prefix_gib=round(len(distinct)*409600/2**30,3), windows=len(ids),
                  mean_valid=float(lengths[ids].mean()),by_task=np.bincount(tasks).tolist(),
                  by_category=np.bincount(kinds).tolist(),added_draws=int(np.sum(ids>=first)),
                  added_episodes=len(np.unique(lookup[ids[ids>=first],0])),
                  seconds=round(time.monotonic()-t,3))
    assert sum(result['by_task'])==sum(result['by_category'])==STEPS*BATCH
    write(marker,result)
    print('prepared X186',result)


def guide_mask(catalog,valid,rank,step,split=SPLIT):
    """Keep the 185 times and required branch cells. Only split optional arm poses."""
    from guide182 import choose
    picked = np.zeros_like(catalog,dtype=bool)
    for k in range(8):
        sl = slice(k*16,(k+1)*16)
        picked[sl] = choose(np.random.default_rng([182,GUIDE_SEED,rank,8*step+k]),
                            catalog[sl],valid[sl])
    mask = picked[:,:,[0]*9+[2]+[1]*9+[3]]
    if split[0]<1:
        rng = np.random.default_rng([186,GUIDE_SEED,rank,step])
        for arm,c in ((0,0),(1,10)):
            r,s = np.nonzero(picked[:,:,arm] & (catalog[:,:,arm]!=2))
            v = rng.random(len(r))
            pos_only = (v>=split[0]) & (v<split[0]+split[1])
            rot_only = v>=split[0]+split[1]
            mask[r[pos_only],s[pos_only],c+3:c+9] = False
            mask[r[rot_only],s[rot_only],c:c+3] = False
    return np.ascontiguousarray(mask)


class Windows:
    def __init__(self):
        # Both ranks retain these arrays in DRAM throughout training.
        self.catalog = np.load(POOL/'catalog.npy')
        self.length = np.load(POOL/'lengths.npy')
        self.starts = np.load(D/'lookup.npy')[:,3].copy()
        self.action = np.load(D/'actions.npy')
        self.state = np.load(D/'proprio.npy')
        self.draws = np.load(D/'draws.npy').reshape(STEPS,BATCH)
        self.offsets = np.arange(160)[None,:]
        assert tuple(read(D/'prepared.json')['pose_mix'])==SPLIT

    def batch(self, step, rank):
        ids = self.draws[step,rank::2].copy()
        n = self.length[ids,None]
        valid = self.offsets<n
        from semguide186 import mask_for
        mask = mask_for(self,ids,valid,rank,step)
        index = self.starts[ids,None] + np.minimum(self.offsets,n-1)
        return ids,self.state[ids],self.action[index],mask,valid
