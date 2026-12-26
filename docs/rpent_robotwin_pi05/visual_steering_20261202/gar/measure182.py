"""Observable gripper encoders as a shadow diagnostic on the 768 direct action tapes."""
import csv,json,collections
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent
V=A.parent/'round181visual'
def alert(issued,width,threshold,window=3):
    # A first close is followed only until the next deliberate release.
    close=issued<.20
    n=np.flatnonzero(close)
    if not len(n):return None
    start=n[0]
    last=np.flatnonzero(~close[start:])
    end=start+last[0] if len(last)else len(width)
    if end-start<window:return None
    test=np.convolve((width[start:end]<threshold).astype(int),np.ones(window,int),mode='valid')
    ix=np.flatnonzero(test==window)
    if not len(ix):return None
    t=int(start+ix[0]+window)
    return t
def score():
    rows=[]
    head=json.loads((A/'direct_obs182.json').read_text())
    with (V/'vision181_cases.csv').open() as f:cases=list(csv.DictReader(f))
    error=0.
    for c in cases:
        tag=c['style']+'-'+c['seed']
        with np.load(A/'encoders'/(tag+'.npz'))as d:
            u=d['controls'][:,6];w=d['fingers'][1:].sum(1)*1000
            error=max(error,float(d['error']))
        assert len(u)==len(w)
        win=bool(int(c['direct']))
        rescued=bool(int(c['official'])and not win)
        pending=bool(rescued and not int(c['direct_open']or 0))
        obs=head[tag]
        d=dict(tag=tag,prior=c['first_reason'],win=win,rescue=rescued,remaining=pending)
        for threshold in [3,6,10,12,14,16,18]:
            d[str(threshold)]=alert(u,w,threshold)
        d['camera100']=len(obs)>1 and obs[1]['narrow']and obs[1]['closed']
        d['encoder100']=bool(len(w)>=100 and w[99]<12 and u[99]<.2)
        d['encoder200']=bool(len(w)>=200 and w[199]<12 and u[199]<.2)
        d['narrow_by100']=bool(d['12']and d['12']<=100)
        x=d['12']
        if x:
            d['onset_width']=np.round(w[max(0,x-10):x],2).tolist()
        rows.append(d)
    assert len(rows)==768 and sum(r['win']for r in rows)==725 and error<1e-5
    table={}
    for k in ('camera100','encoder100','encoder200','narrow_by100','3','6','10','12','14','16','18'):
        sel=[r for r in rows if r[k]]
        table[k]=dict(flagged=len(sel),on_success=sum(r['win']for r in sel),
             prior_rescued=sum(r['rescue']for r in sel),remaining=sum(r['remaining']for r in sel))
    assert sum(r['remaining']for r in rows)==14
    print(table,flush=True)
    (A/'measure182.json').write_text(json.dumps(dict(cases=len(rows),max_error=error,table=table,
        remaining=[dict(tag=r['tag'],prior=r['prior'],first_check=r['12'])for r in rows if r['remaining']]),indent=1))
    (A/'measure182_detail.json').write_text(json.dumps(rows))
if __name__=='__main__':score()
