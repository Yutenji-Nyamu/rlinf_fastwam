"""Recompute matched success and action diagnostics from formal GAR rollouts."""
from pathlib import Path
import numpy as np,json,sys
def collect(base):
    out={};cases=[]
    for r in json.loads((base/'matrix175.json').read_bytes())['records']:
        if int(r['label'].split('-')[4])!=90000:continue
        step=90000; c=int(r['label'].split('-')[0][5:]);root=base/'rollouts'/r['label']/'formal/A'
        seeds={}
        for f in root.glob('seed-*/result.json'):
            y=json.loads(f.read_bytes());s=int(y['seed']);ok=bool(y['native_success'])
            seeds[s]=(ok,int(y['steps']))
            if ok:continue
            log=[json.loads(l)for l in f.with_name('reaction.jsonl').read_bytes().splitlines()]
            rows=[(v['start'],v['decision'].get('cut'),v['decision']['route'],v['decision']['reason'],v['outcome']) for v in log if v['decision']['route']!='continue']
            with np.load(f.with_name('executed142.npz')) as z:
                o=z['object_xyz'];d=z['drawer_xyz'];gr=z['issued14'][:,6];t=z['left_tcp_xyz']
                close=np.nonzero(gr<.5)[0]
                k=int(close[0]) if len(close) else -1
                release=np.nonzero((gr>.5)&(np.arange(len(gr))>k)&(np.arange(len(gr))>150))[0]
                j=int(release[0])if len(release)else -1
                rises=np.convolve(((o[:,2]-o[0,2]>.045)&(np.linalg.norm(t-o,axis=1)<.105)).astype(int),np.ones(10),'valid')
                row=dict(step=step,ch=c,seed=s,steps=int(y['steps']),stable_lift=bool(rises.max()==10),
                   shift50=round(1000*float(np.linalg.norm(o[:50,:2]-o[0,:2],axis=1).max()),1),close=k+1,
                   separation_mm=round(1000*float(np.linalg.norm(t[k]-o[k])),1)if k>=0 else None,
                   open=j+1,offset_mm=round(1000*float(np.linalg.norm(o[j,:2]-d[j,:2])),1)if j>=0 else None,
                   dz_mm=round(1000*float(o[j,2]-d[j,2]),1)if j>=0 else None,
                   first=rows[:3],rejected=sum(q[4]=='rejected' for q in rows))
                cases.append(row)
        assert len(seeds)==192 and sum(y[0] for y in seeds.values())==r['success']
        out[(step,c)]=seeds
    report=[]
    for (step,c),test in sorted(out.items()):
        ref=out[step,5]
        gain=sorted(s for s in test if test[s][0] and not ref[s][0])
        loss=sorted(s for s in test if ref[s][0] and not test[s][0])
        paired=[y[1]-ref[s][1] for s,y in test.items() if y[0] and ref[s][0]]
        report.append(dict(step=step,ch=c,success=sum(y[0]for y in test.values()),
           median=float(np.median([y[1]for y in test.values()if y[0]])),pair=len(paired),gain=gain,lost=loss,
           faster=sum(i<0 for i in paired),delta=float(np.median(paired))))
    return dict(results=report,failed=cases)
if __name__=='__main__':
    Z=Path(__file__).resolve().parent
    report=collect(Z.parents[1]/'handoff174/style-selection159')
    assert len(report['failed'])==19
    (Z/'fail.json').write_text(json.dumps(report))
    for row in report['failed']:print(row['ch'],row['seed'],int(row['stable_lift']),row['close'],row['open'],row['offset_mm'],row['first'][:1])
