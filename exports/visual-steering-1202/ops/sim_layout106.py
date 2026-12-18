"""Audit the scope of cross-wave rendering reuse. Never reuse pixels or run a GPU.
Input is a fixed escrow of 192 scenes from sim_scope79 and their request order.
"""
import json,sys,os
from collections import Counter, OrderedDict
from pathlib import Path
from hashlib import sha256
import numpy as np


def hits(keys,width,cards):
    """Match only within each card. The seed list per wave stays unchanged."""
    assert len(keys)%(width*cards)==0
    def route(rows):
        direct=remap=0
        sizes=[1,2,4,8,12,16,24,27]
        misses={k:0 for k in sizes}
        for c in range(cards):
            cache={k:OrderedDict() for k in sizes}
            prior=[]
            for wave in range(0,len(rows),width*cards):
                chunk=rows[wave+c*width:wave+(c+1)*width]
                direct+=sum(x==y for x,y in zip(prior,chunk))
                remap+=sum((Counter(prior)&Counter(chunk)).values())
                prior=chunk
                for spec in chunk:
                    for k,od in cache.items():
                        if spec not in od:misses[k]+=1
                        od[spec]=True
                        od.move_to_end(spec)
                        if len(od)>k:od.popitem(last=False)
        return dict(total=len(rows),unchanged_lane=direct,same_wave_reassigned=remap,
            serial_lru_misses=misses)
    return route(keys)


def main(out,bank):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    seeds=json.loads(bank.read_bytes())['seeds']
    assert len(set(seeds))==len(seeds)==192
    root=out.parent/'survey79'
    per_asset,first,body=[],[],[]
    keys,common=set(),set()
    for seed in seeds:
        case=root/str(seed)
        spec=json.loads((case/'events.json').read_bytes())
        key=spec['digest']
        per_asset.append(key)
        common.add(sha256(json.dumps(spec['events'][:-1],sort_keys=True).encode()).hexdigest())
        with np.load(case/'frames.npz') as frames:
            bodies=frames['bodies']
            cameras=frames['cameras']
            assert frames['steps'][0]==0
            first.append(sha256(key.encode()+bodies[0].tobytes()+cameras[0].tobytes()).hexdigest())
            body.append(sha256(key.encode()+bodies[0,:-1].tobytes()+cameras[0].tobytes()).hexdigest())
            for b,c in zip(bodies,cameras,strict=True):
                keys.add(sha256(key.encode()+b.tobytes()+c.tobytes()).hexdigest())
    result=dict(templates=len(set(per_asset)),common_prefix=len(common),first=len(set(first)),
                first_without_target_pose=len(set(body)),unique_view_keys=len(keys),
                seed_order_hash=sha256(str(seeds).encode()).hexdigest(),
                TE_2x48=hits(per_asset,48,2),TG_2x12x8=hits(per_asset,12,2))
    print(result)
    (out/'layout.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
