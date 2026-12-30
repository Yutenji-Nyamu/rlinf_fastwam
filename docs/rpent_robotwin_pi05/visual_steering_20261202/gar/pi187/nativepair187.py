"""Match independent native episodes by the actual executed EE prefix, not just by seed."""
from pathlib import Path
import numpy as np,json
M=Path(__file__).resolve().parent.parent
H=M.parent/'handoff182'
V=H/'astra187/v2'
F=H/'poolplus186/full/x186/eval/step-050000/scores'
def first(a,t):
    idx=np.flatnonzero(a>t)
    return int(idx[0]) if len(idx)else None
def pair(f):
    task,seed,_=f.parent.name.split('-')
    d=F/'autonomous'/task/'5'/seed
    with np.load(d/'tape.npz')as a,np.load(f)as b:
        n=min(len(a['commands']),len(b['commands']))
        n=next((i for i in range(n)if not np.array_equal(a['commands'][i],b['commands'][i])),n)
        if not n:return
        q=abs(a['states'][:n+1,14:26]-b['states'][:n+1,14:26]).max(axis=-1)
        dw=np.linalg.norm(a['world'][:n+1]-b['world'][:n+1],axis=-1)*1000
        err=dw.max(axis=-1)
        assert err[0]<.1
        result=dict(task=int(task),seed=int(seed),same_commands=n,first_joint_1e5=first(q,1e-5),world1mm=first(err,1),world10mm=first(err,10),
                    peak_mm=round(float(err.max()),4))
        if task=='4' and seed=='393':
            result['points']=[[i,round(float(q[i]),6),[round(float(x),3)for x in dw[i]]]for i in [0,1,10,20,30,37,38,39,40,56,57,58,80,160]if i<=n]
            start=np.flatnonzero(np.any(np.diff(a['commands'][:n,[7,15]],axis=0)!=0,axis=1))+2
            result['jaws']=start.tolist()
            with np.load(f.parent/'plans.npz')as z:
                result['lengths']=[[t,*[len(z[s+str(t)+'_position'])for s in ['l','r']]]for t in (1,38,39,40,57,58)]
        return result
if __name__=='__main__':
    rows=[]
    for kind in ('live','matched187','ahead187'):
        for res in (V/kind).glob('*-x/result.json'):
            if json.loads(res.read_bytes()).get('protocol')!='onepass187':continue
            r=pair(res.with_name('executed.npz'))
            if r:rows.append(r)
    print('native pair',len(rows),sum(t['same_commands']>=160 for t in rows),sum(t['world10mm']!=None for t in rows))
    print([r for r in rows if r['task']==4 and r['seed']==393])
    (Path(__file__).parent/'native-pair.json').write_text(json.dumps(rows,indent=1))
