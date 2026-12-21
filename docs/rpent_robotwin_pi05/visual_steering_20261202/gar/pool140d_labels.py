"""Build the recovery-event training index from pool140d, independent of rollout success."""
from collections import Counter
from pathlib import Path
import json
import sys
from pool140_index import select, labels, verify


def annotations(base, observations):
    look={(e['k'],e['i']):e for e in observations}
    assert len(look)==len(observations)==len(base)
    records=[]
    distribution=Counter()
    count=0
    for src in base:
        key=src['pool'],src['episode']
        e=look.pop(key)
        assert e['seed']==src['seed'] and e['boundary']==src['span'][1]
        a,b=src['span']
        parts=src['parts']
        if src['pool']=='retry75':
            if e['variant']=='one':
                t=e['points'][0]
                parts=[p for p in parts if p[0] not in ('approach_pick','pick')]
                parts.append(['pick',e['start'],t,0])
                parts.sort(key=lambda p:(p[1],p[2],p[3]))
            assert [p[2] for p in parts if p[0] in ('approach_pick','pick')]==e['points']
        for role,start,end,col in parts:
            assert a<=start<end<=b
        targets=labels(parts,a)
        count+=len(targets)
        for t in range(a,b):
            events=select(targets,t,b,999)
            distribution[len(events)]+=1
            for budget in range(5):
                assert select(targets,t,b,budget)==events[:budget]
        records.append(dict(pool=key[0],episode=key[1],seed=src['seed'],span=[a,b],parts=parts,targets=targets))
    assert not look
    return dict(targets=count,windows=dict(sorted(distribution.items())),episodes=records)


if __name__=='__main__':
    root=Path(__file__).parent
    data=annotations(json.loads((root/'pool140_results.json').read_bytes())['episodes'],
                     json.loads((root/'pool140d_adaptive.json').read_bytes()))
    if '--verify' in sys.argv:
        data.update(verify(data['episodes'],map(json.loads,sys.stdin)))
    print(json.dumps(data,separators=(',',':')))
