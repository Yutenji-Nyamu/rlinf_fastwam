"""Replay the three recorded paired smoke cases before and after adopting separate control axes."""
from pathlib import Path
import json,sys
import numpy as np
from control176 import modes,primary,SCALES
M=Path(__file__).resolve().parent
O=M/'round176'
def audit():
    name=O/'cfg_before.py'
    old=(name if name.exists() else M/'cfg175.py').read_text()
    scope={}
    exec(old[old.index('def mix('):old.index('def run(checkpoint')],scope)
    smoke=M/'round175/cfgsmoke175.npz'
    z=np.load(smoke)
    tab=json.loads(smoke.with_suffix('.json').read_bytes())
    checks=0;out={}
    for r in tab['rows']:
        style,key=r['style'],r['key']
        u,s,g,b=[z[f'{key}-{label}-{k}'] for label,k in [('untagged',0),(style,0),('untagged',1),(style,1)]]
        ref=dict(scope['mix'](u,s,g,b));new=dict(modes(u,s,g,b))
        assert list(new)[0]=='separate-1-1' and set(ref)==set(new)
        for k,v in new.items():
            assert np.array_equal(v,ref[k])
            checks+=1
        out[style]=dict(max_abs_separate_minus_joint_1=float(np.max(np.abs(new['separate-1-1']-b))),scores=primary(tab['summary'])[style])
    assert checks==42 and len(out)==3
    print(json.dumps(dict(checks=checks,scales=SCALES,cases=out)))
if __name__=='__main__':audit()
