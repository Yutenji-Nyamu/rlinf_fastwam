from pathlib import Path
import sys,json,numpy as np
def audit(root,env):
    sys.path.insert(0,str(env))
    from route141_all_push import strong_push
    root=Path(root)
    records=[]
    plans=[k for k in json.loads((root/'selected152.json').read_bytes()) if k['cfg']==1]
    for r in plans:
        path=root/'rollouts'/r['label']/'formal/A'
        for b in sorted(path.glob('seed-*')):
            seed=int(b.name[5:])
            start=np.asarray(json.loads((b/'initial.json').read_bytes())['xyz'])[0]
            with np.load(b/'executed142.npz')as v:
                p=v['object_xyz'][:100]
                jaw=v['grip'][:100,0];gap=np.linalg.norm(p[-1]-v['left_tcp_xyz'][len(p)-1])
                moved=v['drawer_xyz'][0,1]-v['drawer_xyz'][:100,1]
            a=strong_push(start,p)
            if a:
                i=a['cut']+4
                magnitude=np.linalg.norm(np.diff(p[:i+2,:2],axis=0),axis=1).max()*1000
                records.append(dict(step=int(r['step']),ch=r['channel'],seed=seed,failed=seed in r['failed'],cut=a['cut'],jump_mm=round(float(magnitude),3),
                  empty=bool(gap>.05 and np.max(jaw[-4:])<.2 and np.max(moved)<.125)))
    return dict(episodes=sum(r['n'] for r in plans),strong=len(records),strong_success=sum(not r['failed']for r in records),empty=[r for r in records if r['empty']])
if __name__=='__main__':
    print(json.dumps(audit(*sys.argv[1:])))
