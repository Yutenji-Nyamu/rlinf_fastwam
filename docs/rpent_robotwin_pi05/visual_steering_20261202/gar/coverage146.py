"""Replay mask draws with the actual data loader and compare intervention timing, on CPU."""
import collections,json,sys
from pathlib import Path
import numpy as np

def main():
    from gar_worker117 import probabilities
    from train142_data import metadata
    from omegaconf import OmegaConf
    train,job,selection,result=map(Path,sys.argv[1:])
    read=lambda p:json.loads(p.read_bytes())
    seed=read(job/'recipe.json')['seed']
    cfg=OmegaConf.create(dict(actor=dict(mix142=str(train/'mix143.json'),seed=seed),runner=dict(max_steps=50000)))
    data=metadata(cfg)
    prob=probabilities()
    occ=np.zeros((20068,5),dtype=np.int32)
    stages={}
    def pattern(row,k):
        x,y=np.where(row[:,[0,6,7,13]]<=k)
        return tuple((int(t+1),int([0,6,7,13][j])) for t,j in zip(x,y))
    tags=[[pattern(row,k) for k in range(5)] for row in data.priority]
    for step in range(50000):
        frames=np.fromiter((data.index(step*32+j)for j in range(32)),int)
        for rank in range(2):
            k=np.random.default_rng([117,seed,rank,step]).choice(5,16,p=prob)
            np.add.at(occ,(frames[rank::2],k),1)
        if step+1 not in (45000,48000,50000):continue
        support=collections.Counter()
        samples=collections.Counter()
        types=collections.Counter()
        extra=collections.Counter()
        for i,v in enumerate(tags):
            support.update(set(v))
            for k,signature in enumerate(v):
                samples[signature]+=int(occ[i,k])
                types[len(signature)]+=int(occ[i,k])
                if i>=18823:extra[signature]+=int(occ[i,k])
        spec=next(a for a in read(selection/'candidates-all.json')if a['step']==step+1 and a['mode']=='reactive')
        root=selection/'rollouts'/spec['label']/'formal/A'
        records=[]
        for path in sorted(root.glob('seed-*/reaction.jsonl')):
            for line in path.read_bytes().splitlines():
                event=json.loads(line)
                if event['outcome'] not in ('regenerated','reobserved'):continue
                d=event['decision']
                sig=tuple(sorted((g['slot'],g['offset'])for g in d['goals']))
                records.append(dict(seed=event['seed'],t=event['start'],route=d['route'],signature=sig,
                    starts=support[sig],draws=samples[sig],draws_new=extra[sig]))
        stages[step+1]=dict(draws=types,additional=int(occ[18823:].sum()),records=records)
        print(step+1,types,len(records),sum(1 for x in records if x['draws']==0))
    assert int(occ[18823:].sum())==99213
    assert sum(len(x['records'])for x in stages.values())==86
    result.write_text(json.dumps(stages,indent=2)+'\n')

if __name__=='__main__':main()
