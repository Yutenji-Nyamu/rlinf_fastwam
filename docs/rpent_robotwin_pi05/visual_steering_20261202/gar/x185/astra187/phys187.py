"""Astra + 180k. Re-run original, CPU control and CPU edited commands. Do not replay any future suffix after an edit."""
from pathlib import Path
import os,sys,json,time
import numpy as np
from sim_cpu79 import prepare_physics
prepare_physics()
import world182 as sim
sim.init()
here=Path(__file__).resolve().parent
pi=here.parent/'joint/scores/180000'
def one(ticket):
    case=sim.read(ticket)
    t,s=case['t'],case['seed']
    d=pi/str(t)/'5'/str(s)
    result=sim.read(d/'result.json')
    f=here/'cpu'/ticket.stem
    packet=sim.read(here/'packets'/ticket.stem/'manifest.json')
    if case['status']=='regenerate' and not (f/'audit.json').exists():return
    j=len(case['decisions'])-1
    start=packet['frames'][j]['start']
    with np.load(d/'tape.npz')as a:
        cmd=a['commands']
        last=a['raw'][packet['frames'][j]['raw']]
        baseline=a['states'][:,:14]
    bank=sim.read(sim.D/'tasks'/sim.tasks[t]/'bank.json')
    opts=dict(seed=s,params=bank['by_seed'][str(s)]['episode_info'])
    compare=dict(original=last)
    if case['status']=='regenerate':
        with np.load(f/'cpu.npz')as pair:
            compare.update({k:pair[k] for k in ('control','guided')})
    out=here/'replay'/ticket.stem
    out.mkdir(parents=True,exist_ok=True)
    for k,proposal in compare.items():
        report=out/(k+'.json')
        if report.exists():continue
        sequence=np.vstack((cmd[:start],proposal))[:result['limit']]
        begin=time.monotonic()
        info,actual=sim.play(t,s,sequence,meta=opts)
        n=min(start if k!='original' else packet['frames'][j]['end'],info['n'])
        err=float(np.max(abs(actual['q'][:n+1]-baseline[:n+1])))
        info.update(start=start,elapsed=round(time.monotonic()-begin,3),history_match_steps=n,history_max=err,
                    terminal=info['success'] or info['n']>=result['limit'],source=case['status'])
        np.savez_compressed(out/(k+'.npz'),**actual)
        print(ticket.stem,k,info,flush=True)
        sim.write(report,info)
if __name__=='__main__':
    for file in sorted((here/'reviews').glob('*-pi.json'),key=lambda p:(p.stem not in ('0-816-pi','1-152-pi'),p.stem)):one(file)
