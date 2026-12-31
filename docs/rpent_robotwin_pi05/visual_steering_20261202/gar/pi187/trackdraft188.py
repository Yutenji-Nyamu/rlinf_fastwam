"""Last effective edit, against first and last draft. Revalidate the physical tape."""
from pathlib import Path
import json,sys,statistics as st
import numpy as np
W=Path(__file__).resolve().parent
H=W.parents[1]/'handoff182'
M=H/'pi187/mid50'
sys.path.insert(0,str(H/'astra187'))
from pack187 import pose
V=H/'astra187/v2/serial187'
def inspect(d):
    hist=json.loads((d/'result.json').read_bytes())['history']
    with np.load(d/'executed.npz')as z:
        u=z['commands'];stt=z['states']
    edits=[];seen={}
    for j,h in enumerate(hist):
        off=h['start'];j0=seen.setdefault(off,j)
        if j+1<len(hist) and off==hist[j+1]['start']:continue
        first=np.load(d/f'frame-{j0:03d}.npy')
        plan=np.load(d/f'applied-{j:03d}.npy')
        length=min(160,len(u)-off)
        assert np.allclose(u[off:off+length],plan[:length],atol=1e-5)
        if h['answer'].get('original'):
            assert np.array_equal(first,plan)
            continue
        i=j if h['answer']['decision']=='edit' else j-1
        if i<j0:continue
        g=hist[i]
        draft=np.load(d/f'frame-{i:03d}.npy')
        goals=g['commit']['goals']
        mask={(v['slot'],v['offset']):v['values']for v in goals}
        for v in g['answer']['edits']:
            hand=int(v['arm']=='right');k=v['slot']
            if v['target']!='xyz' or k>length or (k,hand*7)not in mask:continue
            xyz=lambda x:pose(hand,x.reshape(2,7)[hand])[0]
            x=stt[off+k]
            measured=xyz(np.r_[x[14:20],x[6],x[20:26],x[13]])
            req=np.array(v['values'])
            at=lambda y:xyz(y[k-1])
            mm=lambda x,y:round(float(np.linalg.norm(x-y)*1000),3)
            edits.append([off,k,hand,len(goals),mm(req,at(first)),mm(req,at(draft)),mm(req,at(plan)),mm(at(plan),measured)])
    return edits
if __name__=='__main__':
    old=V/'ten-mid-gar187-five-50000'
    root=V/('contact188-6-18' if len(sys.argv)>1 else old.name)
    out={}
    for t,s,p,f,a,*rest in json.loads((M/'paired-report.json').read_bytes())['rows']:
        key=f'{t}-{s}-pi';d=root/key
        if root!=old and not (d/'result.json').exists():continue
        out[key]=inspect(d)
    (W/(root.name+'.compare.json')).write_text(json.dumps(out))
    print(len(out),sum(len(z)for z in out.values()))
