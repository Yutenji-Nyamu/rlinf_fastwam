"""Reproduce both ranks' channel and guide histograms from the frozen batch plan. Never changes training."""
from pathlib import Path
import sys,json
import numpy as np
from guide182 import targets,COLUMNS

A=Path(__file__).resolve().parent
G=A.parents[1]
def read(f):return json.loads(f.read_bytes())
def check(mode,worker,root=None):
    c=read(worker/'recipe.json')
    w=c['batch'];half=c['micro']
    assert w==2*half==32 and c['horizon']==160
    home=root or G/'handoff182'/mode
    stream=np.load(home/f'draws{w}.npy',mmap_mode='r')
    data=tuple(np.load(home/(key+'.npy'),mmap_mode='r') for key in ('catalog','lengths'))
    # Prompt visible/hidden occupy adjacent slots for the four labeled channels.
    kinds=['normal','fast','careful','lift_high','recovery','follow']
    mapping=[np.repeat(1,13460),np.repeat(8,6620),np.zeros(13460,dtype=int)]
    episodes=read(home/'dense158/manifest159.json')
    for row in episodes:
        k=kinds.index(row['style'])
        mapping.append(np.tile(([k*2,k*2+1] if k<4 else [9 if k==4 else 10]),len(row['starts'])))
    channels=np.concatenate(mapping)
    assert len(channels)==len(data[1])
    report=[]
    for r in [0,1]:
        current=read(worker/('train143-%d.json'%r))
        n=current['step']
        count=sum(current['hist'])
        assert count==sum(current['channels152']) and count%half==0
        start=n-count//half
        assert 0<=start<n and current['rank']==r
        if mode!='smoke':assert n*w<=len(stream)
        sample=stream[(np.arange(start*w+r,n*w,2)%len(stream))].reshape(-1,half)
        by_role=np.bincount(channels[sample].ravel(),minlength=11)
        by_goal=np.zeros(21,'i8')
        for step,idx in enumerate(sample,start):
            selected=targets(data,idx,c['seed'],r,step)[...,COLUMNS]
            by_goal+=np.bincount(selected.sum((1,2)),minlength=21)
        assert by_role.tolist()==current['channels152'],('channels',r,start,n)
        assert by_goal.tolist()==current['hist'],('targets',r,start,n)
        report.append(dict(rank=r,after=start,through=n,windows=count,channels=by_role.tolist(),hints=by_goal.tolist()))
    return report
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='smoke':job=Path(read(G/'train182-smoke-32-12/passed143.json')['job'])
    else:
        from build182 import JOBS
        job=JOBS/{'joint':'gar182-five','single':'gar182-drawer'}[mode]
    result=check(mode,job)
    print(json.dumps(result))
