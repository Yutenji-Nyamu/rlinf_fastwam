"""Shadow measurements from direct GAR rollouts. No candidate is issued by this script."""
from pathlib import Path
import os,sys,json,csv,collections,statistics
import numpy as np
A=Path(__file__).resolve().parent
M=A.parent
V=M/'round181visual'
sys.path[:0]=[str(V),str(M)]
from vision181 import inputs,rootof,key,read,rail,ARM,fk,decide
from wrist177 import finger_edge,patch_score
from wrists178 import area
from collect178 import calibrate
def measure(head,wrist,state,plan,cam,anchor,xy):
    # Inputs are the two current images, q, planned actions, camera model and reset calibration.
    x=np.vstack((state,plan))
    left=fk(ARM,x[:,:6])
    closed=x[:,6]<.20
    edge=int(finger_edge(wrist))
    closing=np.flatnonzero((x[:-1,6]>=.80)&(x[1:,6]<.80))+1
    low=left[:,2]<.78
    row=dict(closed=bool(closed[0]),narrow=bool(edge>=180),edge=edge,occupancy=float(area(wrist)),
             shift_mm=round(float(np.linalg.norm(left[-1,:2]-left[0,:2])*1000),2),
             zmin_mm=round(float(left[:,2].min()*1000),2),contact_speed=0.,distance=None,
             misaligned=False,close_at=None,down=False)
    if len(closing):
        k=int(closing[0])
        row['close_at']=k
        if np.isfinite(xy).all():
            dist=np.linalg.norm(left[k,:2]-xy)
            row['distance']=round(float(dist)*1000,2)
            row['misaligned']=bool(dist>.020)
        near=low[1:]&(np.arange(1,len(x))<=k)
        speed=np.linalg.norm(np.diff(left,axis=0),axis=1)
        row['contact_speed']=round(float(np.max(speed[near],initial=0))*1000,2)
        row['down']=bool(np.min(left[:min(len(x),k+12),2])<.750)
    release=decide(anchor,cam,head,wrist,state,plan)
    row['release']=bool(release and release['trigger'])
    row['holding']=bool(closed[0] and np.max(x[:,6])<.2)
    return row
def extract():
    finder=calibrate()
    out={}
    for d in read(V/'scan.json'):
        root=rootof(d);cam=read(root/'initial.json')['camera'];seq=[]
        for line in (root/'chunks.jsonl').read_text().splitlines():
            item=json.loads(line)
            t=item['start'];assert not item['gar']['goals']
            head,wrists,state,plan=inputs(root,t)
            if not t:
                anchor=rail(head,cam)
                try:xy=finder.locate(head,cam)
                except ValueError:xy=np.full(2,np.nan)
            obs=measure(head,wrists[0],state,plan,cam,anchor,xy)
            seq.append(dict(at=t,**obs))
            if t>=200:break
        out[key(d)]=seq
        if len(out)%100==0:print('extracted',len(out),flush=True)
    assert len(out)==768
    (A/'direct_obs182.json').write_text(json.dumps(out,allow_nan=False))
    return out

def rules(seq):
    a=seq[0]
    shallow=a['down'] and a['misaligned']
    grip=[r for r in seq[1:] if r['closed']]
    empty=bool(grip and grip[0]['at']==100 and grip[0]['narrow'])
    weak=bool(grip and grip[0]['at']==100 and grip[0]['edge']>=180 and grip[0]['occupancy']<.60)
    slip=any(y['narrow']and not x['narrow']and x['holding'] for x,y in zip(grip,grip[1:]))
    return dict(low=a['down'],offset=a['misaligned'],low_and_offset=shallow,empty=empty,weak=weak,slip=slip,
                inspect=shallow or weak or slip,release=any(x['release']for x in seq))
def audit(out):
    with (V/'vision181_cases.csv').open() as f:
        cases=list(csv.DictReader(f))
    assert len(cases)==len(out)==768
    summary=collections.defaultdict(collections.Counter)
    evidence=[]
    for c in cases:
        seq=out[c['style']+'-'+c['seed']]
        flags=rules(seq)
        win=int(c['direct'])
        recover=int(c['official']) and not win
        left=bool(recover and not int(c['direct_open']or 0))
        if left:evidence.append(dict(seed=c['seed'],style=c['style'],reason=c['first_reason'],when=c['first_change'],
                 trace=[[r['at'],r['edge'],round(r['occupancy'],2),r['closed']]for r in seq],
                 close=[seq[0]['distance'],seq[0]['zmin_mm']],active=[k for k,v in flags.items()if v]))
        for k,v in dict(total=True,**flags).items():
            if v:summary[k].update(dict(cases=1,already_won=win,prior_rescue=int(recover),unresolved=int(left)))
    assert summary['total']['prior_rescue']==24
    (A/'vision182.json').write_text(json.dumps(dict(probes=summary,remaining=evidence),indent=1))
    print(summary,flush=True)
if __name__=='__main__':
    os.nice(8)
    audit(read(A/'direct_obs182.json')if (A/'direct_obs182.json').exists()else extract())
