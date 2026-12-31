"""For each executed last edit, split the requested-to-planned and planned-to-measured error."""
from pathlib import Path
import json,sys
import numpy as np
R=Path(__file__).resolve().parent
H=R.parents[1]/'handoff182'
M=H/'pi187/mid50'
O=H/'astra187/v2/serial187/ten-mid-gar187-five-50000'
sys.path.insert(0,str(H/'astra187'))
from pack187 import pose

def mm(a,b):
    return round(float(1000*np.linalg.norm(a-b)),3)

def test(r):
    t,s,p,f,a,n,_=r
    root=O/f'{t}-{s}-pi'
    hist=json.loads((root/'result.json').read_bytes())['history']
    with np.load(root/'executed.npz')as z:
        st=z['states']
        u=z['commands']
    assert len(hist)==n and st.shape==(len(u)+1,40)
    out=[]
    for i,h in enumerate(hist):
        # Only the final drawing for this segment can be compared with the tape.
        if h['answer']['decision']!='edit':continue
        if i+1<len(hist) and hist[i+1]['start']==h['start'] and hist[i+1]['answer']['decision']=='edit':continue
        off=h['start']
        draft=np.load(root/f'frame-{i:03d}.npy')
        plan=np.load(root/f'applied-{i:03d}.npy')
        length=min(len(u)-off,160)
        assert np.allclose(u[off:off+length],plan[:length],atol=1e-5)
        mask={(v['slot'],v['offset']):v['values'] for v in h['commit']['goals']}
        for v in h['answer']['edits']:
            hand=int(v['arm']=='right')
            k=v['slot']
            if v['target']!='xyz' or k>length or (k,hand*7)not in mask:continue
            def xyz(x):return pose(hand,x.reshape(2,7)[hand])[0]
            req=np.array(v['values'])
            ik=pose(hand,np.r_[mask[k,hand*7],1.0])[0]
            before=xyz(draft[k-1])
            after=xyz(plan[k-1])
            x=st[off+k]
            target=xyz(x[:14])
            actual=xyz(np.r_[x[14:20],x[6],x[20:26],x[13]])
            out.append([i+1,off+k,hand,mm(req,before),mm(req,after),mm(req,actual),mm(after,target),mm(target,actual),mm(after,actual),mm(req,ik),mm(ik,after)])
    return dict(t=t,s=s,a=a,points=out)

rows=[test(r)for r in json.loads((M/'paired-report.json').read_bytes())['rows']]
(R/'tracking188.json').write_text(json.dumps(rows))
print('scenes',len(rows),'executed xyz',sum(len(r['points'])for r in rows))
