"""Reapply an early rejection to recorded candidate commands and verify the original selection."""
import sys,os,contextlib,subprocess,time,collections
from switch155 import W,S,M,read,write
if sys.argv[1] in ('start','check'):
    import runmaterial147 as host
    sys.exit(host.call('compare155.py'))
from rules155 import rejected
import numpy as np
from pathlib import Path
import json
obs=[]
for step in [44000,50000]:
    base=S/f'runtime-global_step_{step}'
    assert (base/'verified.json').exists()
    groups=collections.Counter()
    for e in read(base/'plan.json')['entries']:
        out=Path(e['out'])
        for folder in sorted(out.glob('seed-*')):
            for row in (folder/'reaction.jsonl').read_bytes().splitlines():
                r=json.loads(row)
                t=r['start'];d=r['decision'];route=d['route']
                for i,b in enumerate(x for x in r['attempts'] if x['mode']=='guided'):
                    q=np.load(folder/f'candidate-{t:04d}-{i}.npy')
                    groups['all']+=1
                    skip=rejected(route,q)
                    if skip:
                        assert b['why'] in ('unsafe_path','closed_on_exit')
                        groups['skip']+=1;groups['prior_'+b['why']]+=1
                    elif b['why']=='accept':groups['accept']+=1
    obs.append(dict(step=step,**groups))
write(M/'gates155.json',obs);print(obs)
