"""Build genuine missed-grasp examples on disjoint seeds from the older guided rollout bank."""
from pathlib import Path
from recovery148 import read,m,holdout
import numpy as np,json,contextlib,io,os,sys,gc
def cases(sel):
    root=sel.parent/'guided-selection'
    scene={}
    for r in read(root/'candidates.json'):
        folder=root/'rollouts'/r['label']/'formal/A'
        for f in folder.glob('seed-*/result.json'):
            seed=int(f.parent.name[5:])
            if seed in holdout or read(f)['native_success']:continue
            with np.load(f.parent/'scorer.npz') as z:gt=z['step_xyz_tcp_grip_qpos'][:,1:]
            mm=float(np.linalg.norm(gt[99,:2]-gt[99,6:8])*1000)
            if not (25<=mm<=340 and .7<gt[99,2]<.86):continue
            if seed not in scene or mm>scene[seed][0]:
                scene[seed]=(mm,f.parent,f"prev_{r['step']}_{r['budget']}_{seed}")
    return sorted(scene.values(),reverse=True)
def play(sim,mm,folder,key):
    from route141_replay import recover
    from planner119 import Arm
    seed=int(key.split('_')[-1])
    cal=read(m.parent/'eval143/calibration119.json')
    with np.load(folder/'scorer.npz')as z:gt=z['step_xyz_tcp_grip_qpos'][:100,1:]
    def chunk(t):
        with np.load(folder/f'input-{t:04d}.npz')as f:return f['actions'][:50].astype(float)
    prefix=np.vstack((chunk(0),chunk(50)))
    proposal=chunk(100)
    for axis,tilt in [('x',False),('y',False),('x',True),('y',True)]:
        ep=sim['restore'](seed);task=ep.task
        arm=Arm(task.robot,'left')
        touch=sim['touched'](task,[task.object,task.cabinet])
        origin=sim['points'](task).copy()
        def state():
            r=ep.env._robot_state(ep.sub)
            return np.r_[sim['points'](task).ravel(),r['left_tcp_pose'][:3],r['right_tcp_pose'][:3],r['left_gripper'],r['right_gripper'],r['qpos_target14']]
        obs=[state()];actions=[];old=task.take_action
        def capture(q,*a,**kw):
            actions.append(q.copy())
            old(q,*a,**kw)
            obs.append(state())
        for q in prefix:capture(q.copy(),action_type='qpos')
        assert np.max(abs(np.array(obs[1:])-gt))<1e-5
        bits=int(touch()[0,0])
        if bits==3:break
        job=dict(reason='missed_grip',route='regrasp',first=100,cut=100,axis=axis,tilt=tilt,keep=True)
        task.take_action=capture
        try:o=recover(ep,sim,arm,origin,job,cal,proposal,axis,tilt)
        except ValueError:continue
        finally:task.take_action=old
        if not o.get('success')or o.get('bits')!=3 or o.get('rise_mm',0)<80:continue
        assert np.isclose(actions[111][6],1.)
        job.update(end=len(actions))
        row=dict(trace=key,seed=seed,mm=round(mm,2),bits=bits,job=job,rise=o['rise_mm'])
        np.savez(m/'tapes'/(key+'.npz'),commands=actions,sensors=obs,meta=json.dumps(row))
        return row
    return dict(failed=True,seed=seed,mm=mm)
if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api()
    for s in cases(Path(sys.argv[1]))[int(sys.argv[2])::int(sys.argv[3])]:
        with contextlib.redirect_stdout(io.StringIO()):result=play(sim,*s)
        print('OLD148 '+json.dumps(result),flush=True);gc.collect()
    os._exit(0)
