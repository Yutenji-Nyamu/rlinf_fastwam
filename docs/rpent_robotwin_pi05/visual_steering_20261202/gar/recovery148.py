"""Record new teacher demonstrations from archived mistakes. Keep the ten focus scenes out."""
from pathlib import Path
import numpy as np
import sys,json,os,io,gc,contextlib
m=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
holdout={572,1323,1490,1895,1681,1692,871,1242,1519,1891}
def scenes(sel):
    seen=set(holdout)
    specs=sorted(read(sel/'candidates-all.json'),key=lambda row:row['mode']!='guided-k0')
    for spec in specs:
        if spec['step']==48000 or not spec['mode'].startswith('guided-'):continue
        base=sel/'rollouts'/spec['label']/'formal/A'
        for f in sorted(base.glob('seed-*/result.json')):
            seed=int(f.parent.name[5:])
            if seed in seen or read(f)['native_success']:continue
            with np.load(f.parent/'executed142.npz')as z:
                p=z['object_xyz']
                tcp=z['left_tcp_xyz']
                if p[99,2]<.7 or abs(p[99,2]-p[0,2])>.025 or z['grip'][99,0]>.22:continue
                off=np.linalg.norm(p[99,:2]-tcp[99,:2])
                if off<.008 or off>.38:continue
            seen.add(seed)
            yield f.parent,seed,spec['step'],spec['mode'],round(float(off)*1000,2)
def make(sim,path,seed,weight,mode,mm):
    from planner119 import Arm
    from route141_replay import recover
    key=f'{weight}_{mode[-1]}_{seed}'
    cal=read(m.parent/'eval143/calibration119.json')
    with np.load(path/'executed142.npz') as z:
        prefix=z['issued14'][:100].copy()
        preview=z['issued14'][100:150].copy()
    with np.load(path/'scorer.npz')as z:ref=z['step_xyz_tcp_grip_qpos'][:100,1:]
    for axis,tilt in [('x',False),('y',False),('y',True)]:
        ep=sim['restore'](seed)
        task=ep.task
        arm=Arm(task.robot,'left')
        origin=sim['points'](task).copy()
        def state():
            r=ep.env._robot_state(ep.sub)
            return np.r_[sim['points'](task).ravel(),r['left_tcp_pose'][:3],r['right_tcp_pose'][:3],r['left_gripper'],r['right_gripper'],r['qpos_target14']]
        obs=[state()]
        actions=[]
        old=task.take_action
        def capture(q,*args,**kwargs):
            actions.append(q.copy())
            old(q,*args,**kwargs)
            obs.append(state())
        for q in prefix:capture(q.copy(),action_type='qpos')
        assert np.max(abs(np.array(obs[1:])-ref))<1e-5
        job=dict(reason='missed_grip',route='regrasp',first=100,cut=100,axis=axis,tilt=tilt,keep=True)
        task.take_action=capture
        try:o=recover(ep,sim,arm,origin,job,cal,preview,axis,tilt)
        except ValueError:continue
        finally:task.take_action=old
        if not o.get('success') or o.get('bits')!=3 or o.get('rise_mm',0)<80:continue
        assert np.isclose(actions[111][6],1.)
        job.update(end=len(actions))
        receipt=dict(trace=key,seed=seed,source=mode,weight=weight,mm=mm,job=job,rise=o['rise_mm'])
        path=m/'tapes'/(key+'.npz')
        np.savez(path,commands=np.array(actions),sensors=np.array(obs),meta=json.dumps(receipt))
        return receipt
    return dict(seed=seed,mm=mm,failed=True)
if __name__=='__main__':
    from cabinet_preview75 import api
    sim=api()
    for scene in list(scenes(Path(sys.argv[1])))[int(sys.argv[2])::int(sys.argv[3])]:
        with contextlib.redirect_stdout(io.StringIO()):
            row=make(sim,*scene)
        print('ROW148 '+json.dumps(row),flush=True)
        gc.collect()
    os._exit(0)
