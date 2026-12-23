"""Analyze complete GAR rollouts. Precontact intervals use a 10 cm TCP radius."""
from pathlib import Path
import sys,json,os,time,collections
H=Path(__file__).resolve().parent
S=H.parent/'style-selection152'
sys.path[:0]=[str(H.parent/'eval152'),str(H)]
from read153 import load,save,lines,one
import numpy as np
def more(path):
    m=one(path)
    with np.load(path/'executed142.npz')as z:
        j,o,l,h,r,d=[np.asarray(z[k],float)for k in ('issued14','object_xyz','left_tcp_xyz','handle_xyz','right_tcp_xyz','drawer_xyz')]
    left=j[:,6];ts=np.arange(len(o));xy=np.linalg.norm(o[:,:2]-d[:,:2],axis=1)*1000
    t0=np.flatnonzero(left<.5)
    t=int(t0[0])if len(t0)else len(j)-1
    prev=(np.flatnonzero((ts>t+10)&(left>.05)&(np.r_[0,np.diff(left)]>.01)))
    i=int(prev[0])if len(prev)else None
    ne=np.linalg.norm(l-o,axis=1)*1000
    dv=np.linalg.norm(np.diff(l[:t+1],axis=0),axis=1)*1000
    dz=(o[:,2]-o[0,2])*1000
    def at(k):return [int(k)+1,*np.round([left[k],ne[k],dz[k],xy[k],(o[k,2]-d[k,2])*1000,np.linalg.norm(d[k]-d[0])*1000],2).tolist()]
    def peak(v):return round(float(max(v)),2)if v.size else None
    jend=min(len(o)-1,t+25)
    m.update(close=at(t),held=at(jend),release=at(i)if i!=None else None,
        end=at(-1),carry=at(int(np.argmax(dz))),peak_speed=peak(dv),near_speed=peak(dv[ne[1:t+1]<100]),
        approach_drift=round(float(np.max(np.linalg.norm(o[:t+1,:2]-o[0,:2],axis=1))*1000),1),
        minxy=round(float(xy.min()),1),far=int((ne[:t]>100).sum()),near=int((ne[:t]<=100).sum()))
    m['end'][0]=len(j)
    k=load(path/'group141.json')
    m['timing']=[k['build'],k['run'],k['lane']]
    return m
def go(step):
    root=S/f'runtime-global_step_{step}'
    if not (root/'styles.json').exists():return
    spec=load(root/'styles.json')
    tmp=H/f'case154-{step}.json'
    rows=load(tmp)['rows']if tmp.exists()else {k:{}for k in spec}
    batches=[]
    for k,s in spec.items():
        base=S/'rollouts'/s['label']/'formal/A'
        for f in sorted(base.glob('seed-*/group141.json')):
            seed=f.parent.name[5:]
            if seed not in rows[k]:rows[k][seed]=more(f.parent)
        for f in base.glob('batches-g*.jsonl'):
            for v in lines(f):
                if not v['requests']:continue
                a=v['requests'][0]['gar_audit']
                batches.append([len(v['requests']),a['network_rows'],int(a.get('shadow4',False)),int(a.get('width_match') is False),round(v['seconds']*1000,2)])
        print(k,len(rows[k]),sum(r['ok'] for r in rows[k].values()))
    save(tmp,dict(step=step,rows=rows,batches=batches,time=time.time()))
if __name__=='__main__':
    for step in [44000,50000,45000]:go(step)
