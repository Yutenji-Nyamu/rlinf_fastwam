"""Measure the grip in the executed plan. Object coordinates are read only after an episode."""
import json
import numpy as np
import trial192 as tr
from pack187 import pose
def close(q,k):
    slots=np.flatnonzero((q[:-1,7*k+6]>.45)&(q[1:,7*k+6]<=.45))+1
    if not len(slots):return
    j=int(slots[0])
    return j+1,np.asarray(pose(k,q[j,k*7:k*7+7])[0])
def mm(d):
    return round(float(d)*1000,2)
def info(p):
    result=tr.a.w.read(p/'result.json')
    with np.load(p/'executed.npz')as z:
        w=z['world'][:,0,:]
        q=z['commands']
    k=int(w[0,0]>0)
    draft=close(np.load(p/'frame-000.npy'),k)
    real=close(q,k)
    assert len(w)==len(q)+1
    def error(c):
        return None if c is None else [c[0],mm(np.linalg.norm(c[1][:2]-w[0,:2]))]
    r=dict(success=int(result['success']),first=result['history'][0]['asked']['decision'],
           draft=error(draft),command=error(real))
    if real:
        j,a=real
        r.update(shift=mm(np.linalg.norm(w[j,:2]-w[0,:2])),lift40=mm(w[j:j+41,2].max()-w[0,2]),
                 at_close=mm(np.linalg.norm(a[:2]-w[j,:2])))
    return r
def main():
    data=[]
    for k in tr.a.manifest():
        if not k.startswith('2-'):continue
        item=dict(seed=int(k.split('-')[1]))
        for tag in ['original','brief','refine','anchor','repeat']:
            p=(tr.D if tag=='original' else tr.folder(tag))/k
            if (p/'result.json').exists():item[tag]=info(p)
        data.append(item)
    assert len(data)==48
    tr.a.w.save(tr.V/'grips.json',data)
    print('basket',[(tag,sum(tag in r for r in data))for tag in data[0] if tag!='seed'])
if __name__=='__main__':main()
