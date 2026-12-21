"""Count exact matches for the archived drawer evaluations. Never run a policy or reuse a score."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,sys
import numpy as np

def keys(row,root):
    with np.load(root/('input-%04d.npz'%row['start']),allow_pickle=False) as block:
        def digest(keys):
            h=sha256()
            for k in keys:
                t=block[k]
                h.update(repr((k,t.shape,t.dtype.str)).encode())
                h.update(t.tobytes())
            return h.digest()
        image=digest(('model_head','wrists'))
        state=digest(('state',))
        actions=digest(('actions',))
    return (image,state,row['instruction']),actions

def measure(g):
    sel=g/'guided-selection'
    specs=json.loads((sel/'candidates.json').read_bytes())
    cases={(r['step'],r['budget']):sel/'rollouts'/r['label']/'formal/A' for r in specs}
    assert len(cases)==15
    totals=Counter()
    bins={}
    seeds=sorted(p.name for p in next(iter(cases.values())).glob('seed-*'))
    assert len(seeds)==192
    for name in seeds:
        seen=set()
        first=set()
        prev={}
        for (step,k),root in sorted(cases.items()):
            d=root/name
            chunks=list(map(json.loads,(d/'chunks.jsonl').read_bytes().splitlines()))
            bucket=bins.setdefault(str(k),Counter())
            if not k: prefix={}
            linked=True
            for i,c in enumerate(chunks):
                obs,actions=keys(c,d)
                role=(step,i,obs,c['noise_seed'],json.dumps(c['gar']['goals'],sort_keys=True))
                if role in prev:
                    totals['exact_same_request']+=1
                    totals['same_output']+=int(prev[role]==actions)
                    totals['same_request_slot'+str(i)]+=1
                prev[role]=actions
                if i==0: first.add(obs)
                req=(c['noise_seed'],json.dumps(c['gar']['goals'],sort_keys=True))
                if not k: prefix[i]=(obs,req,actions)
                if k and linked:
                    linked=i in prefix and prefix[i][:2]==(obs,req)
                for tally in (totals,bucket):
                    tally['calls']+=1
                    tally['obs_seen']+=int(obs in seen)
                    tally['later_obs_seen']+=int(i>0 and obs in seen)
                    if k and linked:
                        tally['same_prefix_requests_vs_zero']+=1
                        tally['same_prefix_actions_vs_zero']+=int(actions==prefix[i][-1])
                if k and linked and actions!=prefix[i][-1]:linked=False
                seen.add(obs)
        totals['unique_reset_inputs']+=len(first)
        totals['seeds_with_one_reset_input']+=int(len(first)==1)
    return dict(episodes=len(seeds)*len(cases),total=totals,by_budget=bins)

if __name__=='__main__': print(json.dumps(measure(Path(sys.argv[1]))))
