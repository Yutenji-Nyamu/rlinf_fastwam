"""Re-evaluate each issued initial action chunk with CPU physics only."""
import numpy as np
from cabinet_route112 import forecast

def trial112(sim,item,dst,reference,ref_x,cal):
    seed=sim['read'](sim['B']/'public/cabinet-train-origin192-v1.json')['seeds'][item]
    f=dst/f'seed-{seed}'
    with np.load(f/'input-0000.npz')as x: a=x['actions']
    old=sim['read'](f/'slot-events.json')['checks'][0]['alert']
    out=forecast(sim,seed,a)
    return dict(seed=seed,old=old,cut=out['cut'],risk=out['risk'],won=sim['read'](f/'result.json')['native_success'])

if __name__=='__main__':
    import json,sys,os
    from cabinet_preview75 import api
    sim=api()
    dest=sim['EVALUATION']/'cabinet-joint93-mix108b-36000-40000-34500-cabinet-train-origin192-v1/formal/A'
    items=list(range(192))
    for item in items[int(sys.argv[1])::int(sys.argv[2])]:
        print(json.dumps(trial112(sim,item,dest,None,None,None)),flush=True)
    os._exit(0)
