"""Render complete, pre-action three-view demonstrations from frozen successful tapes."""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import hashlib,json,os,sys,subprocess,time,traceback,resource,shutil,threading
from concurrent.futures import ThreadPoolExecutor
from switch155 import M,G,B,read,write,sample
D=M/'dense158'
F=M/'follow-bank154'
def digest(path):
    with open(path,'rb')as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
        return h.hexdigest()
def commands(r):
    if r['style']!='follow':
        with np.load(M/r['path'])as z:return z['commands'][:r['n']]
    with np.load(F/(r['group']+'.npz'))as z:a,b=z['commands_a'],z['commands_b']
    return (a if r['branch']==0 else b if r['branch']==1 else a+.5*(b-a))[:r['n']]
def plan():
    from capture155 import items
    D.mkdir(exist_ok=True)
    rows=[]
    hist={r['key']:r for r in read(M/'frames152/manifest.json')}
    styles={r['key']:r for r in read(M/'frames155/manifest.json') if r['style'] in ('fast','lift_high','careful')}
    for a in items():
        r=styles[a['key']]
        assert r['n']==a['n'] and r['sha256']==a['sha256']
        rows.append({k:r[k] for k in ('key','style','n','seed','text','episode','path','sha256','events')})
    groups=read(F/'manifest.json')['pairs']
    for r in groups:
        name=r['name']; src=hist[r['key']]
        assert digest(F/(name+'.npz'))==r['sha256']
        with np.load(F/(name+'.npz'))as z:
            a,b=z['commands_a'],z['commands_b']
            d=int(np.where((a!=b).any(axis=1))[0][0])
            assert a.shape==b.shape and d>=r['start']
        mid=read(M/'interval157'/(name+'-0.5.json'))
        flex=mid['success']and mid['settled']and mid['nearest_deg']>=1.
        for q in ([0,.5,1]if flex else [0,1]):
            n=mid['n']if q==.5 else int(r['attempts'][-1][-1][int(q)][0])
            cut=src.get('cut',0)
            item=dict(key=name+'-'+str(int(2*q)),group=name,branch=q,style='follow',stage=r['stage'],
                      seed=r['seed'],text=r['text'],n=n,stop=min(src['stop'],n) if cut else n,
                      cut=cut,common=d,anchor=r['start'],goals=[r['start']+v for v in r['events']],
                      col=r['offset'],sha256=r['sha256'],events=src.get('events',{}))
            assert cut<=item['anchor']<=d<item['goals'][0]<=item['stop']<=len(a)
            rows.append(item)
    assert len(rows)==len(set(r['key'] for r in rows))==370
    for r in rows:
        tape=commands(r)
        assert len(tape)==r['n'] and tape.shape[1]==14 and np.isfinite(tape).all()
        r['control']=hashlib.sha256(tape.tobytes()).hexdigest()
    if (D/'plan.json').exists():assert read(D/'plan.json')==rows
    else:write(D/'plan.json',rows)
    print('plan',len(rows),sum(r['n']for r in rows),flush=True)
    return rows

if __name__=='__main__':plan()
