"""Build a separate next-iteration episode manifest. No changes to the 174 reader or its active cache."""
from pathlib import Path
import numpy as np,hashlib,json,zipfile
M=Path(__file__).resolve().parent
R=M/'round173'
D=M/'dense158'
O=M/'round175'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    O.mkdir(exist_ok=True)
    root=R/'newpool173'
    parent=D/'manifest159.json'
    base=read(parent)
    assert len(base)==390 and sum(len(t['starts']) for t in base)==116079-20080
    rows=read(root/'candidates.json')
    assert len(rows)==9 and not {r['key']for r in base}&{r['key']for r in rows}
    report=[];extra=[]
    pkg=R/'gar170-recovery9.zip'
    with zipfile.ZipFile(pkg)as z:
        for r in rows:
            key=r['key'];p=root/key
            n=r['stop'];t=r['cut']
            assert r['ok'] and r['hold'] and r['q_error']==0
            assert t+n==r['n'] and list(range(n))==r['starts']
            rgb=np.load(p/'rgb.npy',mmap_mode='r')
            q=np.load(p/'q.npy')
            assert rgb.shape==(n,3,240,320,3) and rgb.dtype==np.uint8
            assert q.shape==(n+1,14) and np.isfinite(q).all()
            with np.load(p/'execution.npz')as tr:
                assert tr['prefix'].shape[0]==t and tr['commands'].shape==(n,14)
                assert np.array_equal(q,tr['full_q'][t:].astype('f'))
                assert all(np.isfinite(tr[k]).all()for k in tr.files)
                assert tr['full_state'].shape[0]==t+n+1
                diff=abs(q[1:]-tr['commands'])
                delta=float(diff.max())
                ix=np.argwhere(diff>1e-5).tolist()
                assert ix==([[n-1,6]] if r['seed'] in (563,924) else [])
                diff_rows=[dict(step=i+1,channel=c,command=round(float(tr['commands'][i,c]),5),recorded=round(float(q[i+1,c]),5)) for i,c in ix]
            digests={}
            for file in ['pass.json','q.npy','rgb.npy','execution.npz']:
                digest=sha(p/file)
                with z.open(key+'/'+file)as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest
                digests[file]=digest
            report.append(dict(id=key,scene=r['seed'],prefix=t,steps=n,frames=n*3,route=r['route'],sha256=digests,command_delta=delta,exceptions=diff_rows))
            assert r['stages_rebased'][0][0]==0 and all(0<=x[0]<n for x in r['stages_rebased'])
            stage={label:step for step,label in r['stages_rebased']}
            targets=[]
            if 'retry' in stage:
                assert (stage['retry'],stage['lift'],stage['pull'])==(24,72,92)
                targets.extend([[12,6],[24,0],[40,0],[56,0],[72,6],[92,0]])
            targets.extend([[stage['lower'],0],[n-1,0],[n,6]])
            assert len(set(map(tuple,targets)))==len(targets) and all(0<i<=n for i,_ in targets)
            extra.append(dict(key=key,episode=-1,n=n,targets=targets,style='recovery',tag=r['route'],source='gar170-recovery9.zip',source_cut=t,
                        cut=0,stop=n,starts=r['starts'],text=r['text'],seed=r['seed'],stages=r['stages_rebased'],source_ckpt=r['step']))
    plus=sum(r['steps'] for r in report)
    assert plus==1349
    pack=dict(parent='166',parent_manifest_sha=sha(parent),added_archive_sha=sha(pkg),active_run_unchanged=True,
              counts=dict(normal=50,recovery=78+9,fast=34,careful=34,lift_high=34,follow=268),
              episodes=507,starts=116079+plus,added_steps=plus,observations=3*plus,rows=report)
    (O/'recover175.json').write_text(json.dumps(pack))
    (O/'pool-next175.json').write_text(json.dumps(dict(summary=pack,additions=extra)))
    print(len(report),plus,pack['episodes'],pack['starts'],max(a['command_delta']for a in report))
if __name__=='__main__':run()
