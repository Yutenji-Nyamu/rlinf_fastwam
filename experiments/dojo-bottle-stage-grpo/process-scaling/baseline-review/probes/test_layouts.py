"""Replay the deployed sampler on CPU, including interrupted and retried waves."""
import json
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from resume_layouts import advance_layout_rng
formal=Path(sys.argv[1])
plan=json.loads((formal/"plan.json").read_bytes())
sys.path.insert(0,str(Path(plan["training_source"])/"rlinf/envs/robodojo"))
from protocol import grouped_indices,layout_pools
cfg=json.loads((formal/"native-g5.json").read_bytes())
pools=layout_pools(cfg["layout_root"],cfg["task"])
n=len(pools["train"])
out={"pool_size":n,"eval_pool_size":len(pools["eval"]),"cards":{}}
seen=[];ideal=[];next_ids=[]
for gpu,rank in ((5,0),(6,1)):
    def draw(rng):
        return grouped_indices(n,32,8,rng)[::8]
    continuously=np.random.RandomState(42+rank)
    sequence=[draw(continuously) for _ in range(132)]
    # Exact next layout at four checkpoints, including two consecutive retries.
    checked=[]
    for cp in (0,10,53,65):
        for attempt in range(2):
            resumed=np.random.RandomState(42+rank)
            advance_layout_rng(resumed,cp,2,4,n)
            assert [draw(resumed) for _ in range(2)]==sequence[2*cp:2*cp+2]
        checked.append(cp)
    eval_rng=np.random.RandomState(42+rank)
    a=grouped_indices(len(pools["eval"]),16,1,eval_rng,rank*16,fixed=True)
    assert a==list(range(16*rank,16*(rank+1)))
    next_ids+=sequence[130]
    out["cards"][gpu]={"checkpoints":checked,"first_wave":sequence[0],"expected_next_at_65":sequence[130],"full_groups":32,"independent_eval_ids":a}
    ideal+=sum(sequence[:130],[])
out["uninterrupted_65"]={"groups":len(ideal),"unique":len(set(ideal)),"counts":[Counter(ideal)[i] for i in range(n)]}
print(json.dumps(out))
