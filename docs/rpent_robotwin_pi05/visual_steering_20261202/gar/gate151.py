"""Audit every rejected first retry on the new 48k run. No case identifiers in the selector."""
from pathlib import Path
import numpy as np
import contextlib,gc,io,json,sys,os
H=Path(__file__).resolve().parent
def variant(q):
    # Diagnostic jaw-only change. Never alter the right arm or left-arm targets.
    q=q.copy()
    q[:12,6]=np.maximum(q[:12,6],np.linspace(max(q[0,6],0.),1.,12))
    q[12:40,6]=1.
    return q
def replay(sim,seed,prefix,actions):
    ep=sim['restore'](seed);task=ep.task
    for a in prefix:task.take_action(a.copy(),action_type='qpos')
    touch=sim['touched'](task,[task.object,task.cabinet])
    def take():
        r=ep.env._robot_state(ep.sub)
        return np.r_[sim['points'](task).ravel()[:3],r['left_tcp_pose'][:3],r['left_gripper'],touch()[0,0]]
    rows=[take()]
    for a in actions:
        task.take_action(a.copy(),action_type='qpos');rows.append(take())
        if task.eval_success:break
    v=np.array(rows);d=np.linalg.norm(v[:,0:3]-v[:,3:6],axis=1)
    return v,dict(open_command=round(float(actions[11,6]),4),open_measured=round(float(v[12,6]),4),
        up_mm=round(1000*(v[24,5]-v[0,5]),2),end_gap_mm=round(1000*d[-1],2),
        push_mm=round(1000*np.linalg.norm(v[:,:2]-v[0,:2],axis=1).max(),2),
        drop_mm=round(1000*(v[0,2]-v[:,2].min()),2),end_contact=int(v[-1,7]))
if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api()
    root,=list((H.parent/'one-selection149front').glob('rollouts/*/formal/A'))
    result=[]
    for f in sorted(root.glob('seed-*/reaction.jsonl'))[int(sys.argv[2])::int(sys.argv[3])]:
        for row in map(json.loads,f.read_text().splitlines()):
            if row['outcome']!='rejected' or row['decision']['route']!='regrasp':continue
            t=row['start'];seed=row['seed']
            with np.load(f.parent/'executed142.npz')as z:
                prefix=z['issued14'][:t];states=z['object_xyz'][t:t+50]
            base=np.load(f.parent/f'proposal-{t:04d}.npy')
            cand=np.load(f.parent/f'candidate-{t:04d}-0.npy')
            resultrow=dict(seed=seed,t=t,reason=row['decision']['reason'])
            for name,q in [('base',base),('first',cand),('jaw',variant(cand))]:
                with contextlib.redirect_stdout(io.StringIO()):v,summary=replay(sim,seed,prefix,q)
                resultrow[name]=summary
                if name=='base':
                    n=min(len(v)-1,len(states))
                    resultrow['err_mm']=float(np.max(abs(v[1:1+n,:3]-states[:n]))*1000)
                gc.collect()
            result.append(resultrow)
            print(resultrow,flush=True)
            (H/f'gate151-{sys.argv[2]}.json').write_text(json.dumps(result))
            break
    print('DONE',len(result),flush=True)
    os._exit(0)
