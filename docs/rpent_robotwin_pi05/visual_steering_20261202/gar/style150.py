"""Offline study of existing successes. Never send retimed controls to the environment."""
import itertools,json
from pathlib import Path
from collections import defaultdict
import numpy as np
H=Path(__file__).resolve().parent
S=H.parent/'one-selection143'
def read(p):return json.loads(p.read_bytes())
def norm(x):return np.linalg.norm(x,axis=1)
trials=defaultdict(list)
def calc(a):
    n=len(a['step'])
    assert np.array_equal(a['step'],np.arange(1,n+1))
    left=a['left_tcp_xyz'];right=a['right_tcp_xyz']
    obj=a['object_xyz'];drawer=a['drawer_xyz'];handle=a['handle_xyz']
    q=a['issued14']
    assert q.shape==(n,14)
    delta=lambda x:np.diff(x,axis=0,prepend=x[:1])
    speeds=np.c_[norm(delta(left)),norm(delta(right))]
    gr=np.clip(q[:,[6,13]],0,1)
    switch=np.max(abs(delta(gr)),axis=1)>.02
    keep=np.convolve(switch.astype(int),np.ones(7),mode='same')>0
    dist=np.c_[norm(left-obj),norm(right-handle)]
    open_drawer=drawer[0,1]-drawer[:,1]>.12
    near_dst=open_drawer & (norm(obj[:,:2]-drawer[:,:2])<.07)
    active=speeds>.001
    # This proxy only screens lengths. Contact and link clearance require physical replay.
    near=np.any(active & (gr>.5) & (dist<=.07),axis=1) | (near_dst & active[:,0])
    slow=near & ~keep
    free=np.any(active,axis=1) & (~active | ((dist>.12)&(gr>.8))).all(axis=1)
    fast=free & ~keep & ~near
    assert not np.any(slow & fast)
    if mode=='0':
        for lo,hi in [(6,12),(7,10),(7,12),(7,15),(8,12)]:
            close=(np.any(active&(gr>.5)&(dist<=lo/100),axis=1) |
                   (open_drawer & (norm(obj[:,:2]-drawer[:,:2])<lo/100) & active[:,0]))
            s=int(np.sum(close & ~keep))
            f=int(np.sum(np.any(active,axis=1) & (~active | ((dist>hi/100)&(gr>.8))).all(axis=1) & ~keep & ~close))
            if (lo,hi)==(7,12):assert f==fast.sum() and s==slow.sum()
            trials[f'{lo}/{hi}'].append([.25*s-.2*f,min(s//4,f//5)])
    tcp=np.c_[left,right]
    length=float(norm(np.diff(tcp,axis=0)).sum())
    turn=float(norm(np.diff(tcp,axis=0,n=2)).sum())/max(length,1e-8)
    cmd=q[:,[0,1,2,3,4,5,7,8,9,10,11,12]]
    rough=norm(np.diff(cmd,axis=0,n=2)).sum()/max(norm(np.diff(cmd,axis=0)).sum(),1e-8)
    projected=n+slow.sum()*(1/.8-1)+fast.sum()*(1/1.25-1)
    return dict(n=n,slow=int(slow.sum()),fast=int(fast.sum()),keep=int(keep.sum()),
                length=round(length,6),turn=round(turn,6),rough=round(float(rough),6),projected=round(float(projected),3))
def quant(z):
    return [round(float(x),4)for x in np.percentile(z,[10,50,90])] if z else []
rows=defaultdict(dict)
for entry in read(S/'candidates-all.json'):
    if entry['step']!=48000:continue
    d=S/'rollouts'/entry['label']/'formal/A'
    mode=entry['mode'].replace('guided-k','')
    for case in d.glob('seed-*'):
        seed=int(case.name[5:])
        if not read(case/'result.json')['native_success']:continue
        with np.load(case/'executed142.npz',allow_pickle=False) as data:
            rows[seed][mode]=calc(data)
    print('read',mode,flush=True)
assert sum(map(len,rows.values()))==184+179+175+179+182+186
auto=[r['0']for r in rows.values()if '0'in r]
assert len(auto)==184
hist={k:quant([e[k]for e in auto]) for k in ['n','slow','fast','keep','projected']}
diff=[e['projected']-e['n']for e in auto]
spread=[];comparable=[];same=[];illustrations=[]
for seed,r in sorted(rows.items()):
    if len(r)<2:continue
    spread.append(max(e['n']for e in r.values())-min(e['n']for e in r.values()))
    pairs=[]
    for (a,x),(b,y) in itertools.combinations(r.items(),2):
        if abs(x['n']-y['n'])>2 or abs(x['length']-y['length'])>.05*min(x['length'],y['length']):continue
        pairs.append((max(x['turn'],y['turn'])/min(x['turn'],y['turn'])-1,a,b))
    if not pairs:continue
    d,a,b=max(pairs)
    comparable.append(d)
    if d>=.1:
        same.append(seed)
        illustrations.append(dict(seed=seed,modes=[a,b],first=r[a],second=r[b]))
report=dict(successes=sum(map(len,rows.values())),multi_seed=len(spread),spread=quant(spread),
    spread10=sum(k>=10 for k in spread),comparable=len(comparable),variation=quant(comparable),
    smooth10=len(same),example=illustrations[:3],autonomous=len(auto),auto_quantiles=hist,
    projected_delta=quant(diff),shorter=sum(k<0 for k in diff),
    longer=sum(k>0 for k in diff),total={k:round(float(sum(x[k]for x in auto)),3)for k in hist})
print({k:v for k,v in report.items()if k!='example'})
report['margins_cm']={k:dict(delta=quant([x[0] for x in z]),transfer_steps=quant([x[1] for x in z]),
                             available=sum(x[1]>0 for x in z))for k,z in trials.items()}
report['example65']=rows[65]['0']
print(report['margins_cm'],report['example65'])
(H/'style150.json').write_text(json.dumps(report,indent=1)+'\n')
