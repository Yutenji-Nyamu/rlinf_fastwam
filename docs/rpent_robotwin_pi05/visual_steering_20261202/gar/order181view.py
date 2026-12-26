"""Produce a separate order candidate manifest. Keep pool526 intact."""
from order181replay import D,read,save,cases
from order181select import C,check
from collections import defaultdict
import numpy as np
import time,os,sys,json,hashlib
O=D/'frames'
def proposed():
    plan=[]
    for i,(s,*_)in enumerate(cases()):
        base=np.load(C/f'{s}-GOLP.npz')['q']
        for j,order in enumerate(('OGLP','GLOP','TOGETHER')if i<10 else ('OGLP','GLOP')):
            k=f'{s}-{order}'
            assert check(C/(k+'.json'))
            with np.load(C/(k+'.npz'))as z:
                a=z['q'];e=json.loads(str(z['events']));n=len(a)-1
            name,col=('front',7)if j==0 else ('lift',0)
            when=e[name][1]
            other=np.load(C/f'{s}-GLOP.npz')['q']if j==2 else base
            nn=min(len(a),len(other))
            common=int(np.flatnonzero(np.any(a[:nn]!=other[:nn],axis=-1))[0]-1)
            assert 0<=common<when<=n and when-common<=100
            plan.append(dict(key=k,seed=s,stage='order',group=f'{s}-order',branch=j,
                common=common,anchor=common,focus=[max(0,when-100),common],goals=[when],
                target_event=name,col=col,n=n,events=e,style='follow'))
    stats={str(h):sum(max(0,r['common']-max(0,r['goals'][0]-h)+1)for r in plan)for h in (100,160,200)}
    assert len(plan)==78 and sum(r['n']for r in plan)==20323
    save(D/'plan181.json',dict(order=plan,reachable=stats))
    print('arms',len(plan),'focus',stats,flush=True)
    return plan
def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def finish(plan):
    heads=defaultdict(list);rows=[];miss=[]
    for r in plan:
        k=r['key'];folder=O/k;n=r['n'];ok=folder/'pass.json'
        if not ok.exists():miss.append(k);continue
        receipt=read(ok)
        assert all(r[x]==receipt[x]for x in ('events','n','seed','key'))
        assert receipt['stable'] and receipt['success'] and receipt['world_error']<1e-5
        obs=np.load(folder/'rgb.npy',mmap_mode='r')
        assert obs.shape==(n,3,240,320,3) and obs.dtype==np.uint8
        heads[r['seed']].append(hashlib.sha256(obs[0]).hexdigest())
        with np.load(C/(k+'.npz'))as a,np.load(folder/'execution.npz')as f:
            assert np.array_equal(a['commands'],f['commands']) and np.array_equal(a['q'],np.load(folder/'q.npy'))
            assert f['full_state'].shape[0]==n+1
        row=dict(receipt,**r,guide=[0]*n)
        row['sha256']=hash_file(folder/'rgb.npy')
        rows.append(row)
    stats=dict(episodes=len(rows),starts=sum(r['n']for r in rows),missing=miss,
            same_first_image=sum(len(set(v))==1 for v in heads.values()if len(v)>=2),
            compared=sum(len(v)>=2 for v in heads.values()),valid=not miss)
    save(O/'order181_audit.json',stats)
    if not miss:save(O/'manifest181.json',rows)
    print(stats,flush=True)
if __name__=='__main__':
    os.nice(10)
    plan=proposed()
    if '--wait' in sys.argv:
        while not(D/'capture6_done.json').exists():time.sleep(30)
        finish(plan)
    elif '--finish' in sys.argv:finish(plan)
