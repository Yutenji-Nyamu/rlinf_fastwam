"""Same-seed native-RGB prefix reuse. Never reuse post-divergence frames."""
from pathlib import Path
from collections import Counter
import hashlib, time, json
import numpy as np
from plan158 import D,M,G,read,write

def eligible(row,rows,complete=None):
    return [r for r in rows if r['key']!=row['key'] and r['seed']==row['seed']
            and ((D/r['key']/'pass.json').is_file() if complete is None else r['key'] in complete)]

def find(row,cmds,refs):
    limit,source=0,None
    for r in refs:
        root=D/r['key']
        checked=read(root/'pass.json')
        if not (checked['success'] and checked['settled'] and checked['seed']==row['seed']
                and checked['control']==r['control']):continue
        with np.load(root/'execution.npz') as data:
            prev=data['commands']
        if hashlib.sha256(prev.tobytes()).hexdigest()!=r['control']:continue
        if prev.dtype!=cmds.dtype:continue
        # Frame i is the pre-action observation. A match requires commands 0..i-1.
        n=min(len(cmds),len(prev))
        different=(cmds[:n].view('u1').reshape(n,-1)!=prev[:n].view('u1').reshape(n,-1)).any(1)
        where=np.flatnonzero(different)
        length=min(n,int(where[0])+1) if len(where) else n
        if length>limit:limit,source=length,r
    return limit,source

def audit():
    from plan158 import commands
    from recovery159 import commands as recover
    rows=read(D/'manifest159.json')
    complete={r['key'] for r in rows if (D/r['key']/'pass.json').is_file()}
    records=[]; totals=Counter()
    for r in rows:
        refs=eligible(r,rows,complete)
        if not refs:continue
        tape=(recover if r['style']=='recovery' else commands)(r)
        n,b=find(r,tape,refs)
        if n<10:continue
        done=r['key'] in complete
        item=dict(target=r['key'],source=b['key'],n=n,complete=done)
        if done:
            l=D/r['key'];h=D/b['key']
            x,y=(np.load(p/'rgb.npy',mmap_mode='r') for p in [l,h])
            item['rgb']=all(np.array_equal(x[i:min(n,i+20)],y[i:min(n,i+20)])for i in range(0,n,20))
            item['state']=np.array_equal(np.load(l/'q.npy')[:n],np.load(h/'q.npy')[:n])
            with np.load(l/'execution.npz') as a,np.load(h/'execution.npz') as d:
                item['physics']=np.array_equal(a['physical'][:n-1],d['physical'][:n-1])
            totals['checked']+=1;totals['matching_ticks']+=n
            totals['bad']+=int(not all(item[k]for k in ('rgb','state','physics')))
        else:
            totals['pending']+=1;totals['potential_ticks']+=n
        records.append(item)
    out=dict(complete=len(complete),stats=totals,records=records)
    write(M/'prefix_audit164.json',out)
    print('shared prefixes',len(complete),totals,flush=True)
if __name__=='__main__':audit()
