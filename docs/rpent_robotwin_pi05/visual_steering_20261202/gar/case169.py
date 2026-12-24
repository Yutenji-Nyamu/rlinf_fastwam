"""Offline replay of the shared demonstration prefix, the original guided actions and the new continuation."""
from pathlib import Path
import numpy as np
import os,json,sys,gc,subprocess,hashlib
M=Path(__file__).resolve().parent
G=M.parent
O=G/'carry169'
def roll(seed,j):
    from cabinet_preview75 import api
    from planner119 import Arm
    sim=api()
    from response159 import D,read
    cfg=next(r for r in read(D/'manifest159.json')if r.get('group')==f'{seed}-carry' and r['branch']==0)
    ep=sim['restore'](seed)
    task=ep.task;env=ep.env;sub=ep.sub
    with np.load(G/'carry168'/f'{seed}-{j}.npz')as a:
        prefix=a['prefix'];pred=a['commands'];goal=a['target'];ref=a['q'];tcp=a['tcp'];W=a['world'];anchor=a['rgb'][0]
    at=len(prefix);turn=at+50
    assert cfg['anchor']==at
    with np.load(O/f'{seed}-{j}-tail.npz') as a:
        post=a['commands']
        assert np.array_equal(a['state'],ref[-1].astype(np.float32))
    arms=[Arm(task.robot,i) for i in ['left','right']]
    def sample():
        st=env._robot_state(sub)
        return np.stack([st[x+'_tcp_pose']for x in ['left','right']]),st['qpos_target14'].copy(),sim['points'](task).copy(),np.array([st[x+'_gripper']for x in ['left','right']])
    full=np.concatenate([prefix,pred,post])
    measurements=[sample()]
    for a in full:
        task.take_action(a.copy(),action_type='qpos')
        measurements.append(sample())
        if task.eval_success:break
    n=task.take_action_cnt
    assert n==len(measurements)-1 and turn<n
    poses,q,world,grip=map(np.stack,zip(*measurements))
    assert np.array_equal(q[at:turn+1],ref)
    assert np.allclose(poses[at:turn+1],tcp,atol=1.e-7)
    assert np.array_equal(W,world[at:turn+1])
    held=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    settled=bool(task.check_success())
    fk=np.stack([[arm.fk(u[7*i:7*i+6])[:3]for i,arm in enumerate(arms)] for u in full])
    fk=np.concatenate([poses[:1,:,:3],fk])
    if j==0:
        path=D/cfg['key']
        rgb=np.load(path/'rgb.npy',mmap_mode='r')
        assert np.array_equal(q[:at+1].astype('f'),np.load(path/'q.npy')[:at+1].astype('f'))
        diff=np.abs(rgb[at].astype(int)-anchor.astype(int))
        print('prefix anchor',seed,diff.max(),diff.mean())
        if diff.max()==0:
            tmp=O/f'{seed}-prefix.tmp'
            with tmp.open('wb')as f:np.savez_compressed(f,rgb=rgb[:at],events=json.dumps(cfg['events']))
            tmp.replace(tmp.with_suffix('.npz'))
    meta=dict(seed=seed,route=j,at=at,goal=cfg['goals'][0],turn=turn,steps=n,success=held,settled=settled,
        end_gap=round(float(np.linalg.norm(world[-1,0,:2]-world[-1,1,:2])),4),events=cfg['events'])
    dest=O/f'{seed}-{j}-motion.npz'
    with dest.with_suffix('.tmp').open('wb')as f:
        np.savez_compressed(f,tcp=poses,q=q,world=world,grip=grip,planned_xyz=fk,actions=full[:n],all_plan=full,
                         goal=goal,meta=json.dumps(meta))
    dest.with_suffix('.tmp').replace(dest)
    print('FINISH',json.dumps(meta),flush=True)
    os._exit(0)
def launch():
    import runmaterial147 as host
    from concurrent.futures import ThreadPoolExecutor
    def one(c):
        s,j=c
        log=O/f'{s}-{j}-motion.log'
        with log.open('ab')as h:
            rc=subprocess.run([host.AP,'-Bu',__file__,'cpu',str(s),str(j)],env=host.env,cwd=host.B/'rpent',stdout=h,stderr=subprocess.STDOUT).returncode
        print(c,rc,log.read_text(errors='replace')[-482:],flush=True)
        return rc
    with ThreadPoolExecutor(3)as pool:rc=list(pool.map(one,[(s,j)for s in (340,201,144) for j in (0,1,2)if not (O/f'{s}-{j}-motion.npz').exists() and (O/f'{s}-{j}-tail.npz').exists()]))
    assert not any(rc)
if __name__=='__main__':
    if sys.argv[1]=='cpu':roll(int(sys.argv[2]),int(sys.argv[3]))
    else:launch()
