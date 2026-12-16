"""RoboDojo full warm-up replay. Exit the entire Kit process between waves."""
from pathlib import Path
import sys

def plan(key, shards=None):
    if key not in ('DE','DG'):
        raise ValueError(key)
    remaining=shards if shards is not None else {'DE':7,'DG':6}[key]
    if remaining<1:
        raise ValueError(remaining)
    # Four workers are a multiple of both tape cycles (2 and 4).
    return [min(4,remaining-i) for i in range(0,remaining,4)]

def run(root,key,shards=None):
    from sim_width65 import s,wave
    from sim_reset67 import local_diagnostics
    out=[]
    prev=s.bound
    s.bound=local_diagnostics(prev)
    try:
        for i,n in enumerate(plan(key,shards)):
            label=f'{key}-full-{i}'
            out.append(wave(root,key,n,label))
    finally:
        s.bound=prev
    return out

if __name__=='__main__':
    path=Path(sys.argv[1])
    run(path,sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else None)
