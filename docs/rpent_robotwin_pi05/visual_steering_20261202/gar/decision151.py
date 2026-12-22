"""Audit changed decisions and threshold sweeps from the two 48k release zip files."""
from pathlib import Path
import json,io,sys,zipfile
import numpy as np

def load(z,k,name):
    buf=z.read(f'formal/A/seed-{k}/'+name)
    if name.endswith('jsonl'):return list(map(json.loads,buf.splitlines()))
    if name.endswith('json'):return json.loads(buf)
    return np.load(io.BytesIO(buf),allow_pickle=False)

def relax(events):
    # Vary just the two tests in verify148.verdict, preserving the safety rejection.
    result={}
    for minimum in (0.8,0.7,0.5,0.05,0.):
        for rise in (30,10):
            changed=[]
            for e in events:
                for i,a in enumerate(e['attempts'][1:]):
                    v=a['metrics']
                    if v['frames']>=24 and not v['crashed'] and v['open12']>=minimum and v['retreat_mm']>=rise:
                        changed.append([e['seed'],e['start'],i]);break
            result[str(minimum)+'/'+str(rise)]=changed
    return result

def same_prefix(a,b,t,q):
    assert np.array_equal(a['issued14'][:t],b['issued14'][:t])
    assert np.array_equal(a['object_xyz'][:t],b['object_xyz'][:t])
    assert np.array_equal(q,a['issued14'][t:t+50])
    def describe(z):
        u=z['issued14'][:,6]
        hits=np.flatnonzero(u[t:]>=.8)
        return dict(first_open=int(t+hits[0]+1)if len(hits)else None,
                    n=len(u),jaw12=round(float(u[t+11]),6))
    return dict(v1=describe(a),v2=describe(b))
def compare(old,new):
    paths=sorted(int(n.split('/')[-2][5:])for n in new.namelist()if n.endswith('/reaction.jsonl'))
    assert len(set(paths))==len(paths)==192
    ev=[]; ab={};turns={'gain':[],'loss':[],'both_failed':[]}
    for k in paths:
        a,b=[load(z,k,'result.json')['native_success']for z in (old,new)]
        if not(a and b):turns['gain' if b else 'loss' if a else 'both_failed'].append(k)
        for event in load(new,k,'reaction.jsonl'):
            if event['outcome']!='rejected' or event['decision']['route']!='regrasp':continue
            ev.append(event)
            if k in (1490,1895,1681)and k not in ab:
                t=event['start'];oldlogs=load(old,k,'reaction.jsonl')
                peer=next(e for e in oldlogs if e['start']==t)
                assert event['noise']==peer['noise'] and event['decision']['goals']==peer['decision']['goals']
                q=load(new,k,f'candidate-{t:04d}-0.npy')
                with load(old,k,'executed142.npz')as a1,load(new,k,'executed142.npz')as a2:
                    ab[k]=dict(start=t,**same_prefix(a1,a2,t,q))
    return dict(n=len(paths),outcome=turns,paired=ab,rejected_retry=len(ev),thresholds=relax(ev))
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1])as z1,zipfile.ZipFile(sys.argv[2])as z2:
        print(json.dumps(compare(z1,z2),indent=1))
