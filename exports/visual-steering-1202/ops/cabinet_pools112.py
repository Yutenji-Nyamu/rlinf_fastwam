"""Build collection specifications; load only when native files have been prepared."""
from pathlib import Path
import json
import numpy as np
from size_pools import PoolWindows


def read(p):return json.loads(p.read_bytes())


def make(cp,rows):
    base=read(cp/'iteration75/prevent75/manifest.json')
    selected={}
    for r in sorted(rows,key=lambda v:v['cut']):
        if not (r['matched'] and r['native'] and r['stable'] and r['max_act_state_error']==0):continue
        slot,=r['spans112']
        seed=r['seed']
        if slot['prompt']=='reopen' and 'joint93-mix108b' in r['source']:continue
        selected.setdefault((slot['prompt'],seed),dict(**slot,seed=seed,trace=r['source'],
            action_sha256=r['cut_sha256'],end=r['total']))
    windows=[]
    for i,row in enumerate(base['raw']):
        source=read(cp/f'review-v2/episode_{i:06d}.json')
        span=source['segments'][1]
        assert span['phase']=='open' and span['start']<source['handle']<span['stop']
        windows.append(dict(row,spans=[[span['start'],span['stop']]]))
    output={}
    for phase in ('prevent','reopen'):
        prior=base['recovery'] if phase=='prevent' else []
        critical=base['critical'] if phase=='prevent' else windows
        offset=0
        add=[]
        for (label,seed),meta in sorted(selected.items()):
            if label!=phase:continue
            add.append(dict(**meta,scene=f'{phase}112-{seed}',offset=offset))
            offset+=meta['end']
        fresh=[dict(scene=v['scene'],root='pending-native-'+phase,offset=v['offset'],
                    spans=[[v['start'],v['stop']]])for v in add]
        pools=dict(raw=base['raw'],critical=critical,recovery=prior+fresh)
        batches=[]
        for pos in (0,500,24997):
            ds=PoolWindows(pools,{},1000,pos,pos+3)
            n={k:0 for k in pools}
            for j in range(len(ds)):
                k,v,t,w=ds.locate(j)
                assert any(a<=t and t+w<=b for a,b in v['spans'])and 1<=w<=50
                n[k]+=1
            assert n==dict(raw=16,critical=32,recovery=48)
            batches.append(n)
        output[phase]=dict(previous=len(prior),collect=add,counts={k:sum(b-a for v in seq for a,b in v['spans'])
                            for k,seq in pools.items()},draws=batches)
    return output


def action_label(state_after):
    """Match the existing teacher capture: next target rather than the unclipped request."""
    return np.asarray(state_after['qpos_target14'],dtype=np.float32)


def verify_episode(spec,rows,annotations):
    """Validate an incoming native recording in collection order before adding its window."""
    import hashlib
    a,b=spec['start'],spec['stop']
    values=np.asarray(rows,dtype='<f4')
    if (annotations['seed']!=spec['seed'] or not annotations['native_success'] or
            annotations['handoff']!=spec['entry'] or annotations['spans']!=[[a,b]] or
            values.shape!=(spec['end'],14) or
            hashlib.sha256(values[a:b].tobytes()).hexdigest()!=spec['action_sha256']):
        raise ValueError('Recorded episode does not match the approved replay')
    return dict(scene=spec['scene'],offset=spec['offset'],spans=[[a,b]])


if __name__=='__main__':
    import sys
    print(json.dumps(make(Path(sys.argv[1]),read(Path(sys.argv[2]))),indent=2))
