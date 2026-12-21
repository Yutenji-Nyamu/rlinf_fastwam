"""One-block replay of the unified candidate on a native CPU physics copy."""
import numpy as np
from route141_all_policy import route
from route141_replay import trial
from cabinet_slots import handle_position


def run(sim,d,seed,cal):
    ep=sim['restore'](seed)
    task=ep.task
    probe=sim['touched'](task,[task.object,task.cabinet])
    folder=d/('seed-'+str(seed))
    def sample():
        st=ep.env._robot_state(ep.sub)
        pair=probe()
        return np.r_[sim['points'](task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],
                     st['left_gripper'],st['right_gripper'],handle_position(task),pair[0,0],pair[1,1]]
    trace=[sample()]
    holds=[]
    probes=[]
    def preview(q):
        i=len(trace)
        for cmd in q:
            task.take_action(cmd.copy(),action_type='qpos')
            trace.append(sample())
            if task.eval_success:break
        def settle():
            for _ in range(200):
                task.robot.set_gripper(1.,'left')
                task.scene.step()
            x,y=sim['points'](task)
            drift=round(1000*float(abs(x[:2]-y[:2]).max()),3)
            holds.append(drift)
            return drift
        return np.asarray(trace[i:]),settle
    def simulate(ticket,axis,tilt):
        # The trial adapter replays the archived prefix and current proposal only.
        result=trial(sim,d,seed,ticket,cal,axis,tilt)
        probes.append(result)
        return {k:result[k] for k in ['stop','opened','jam','contact','distance'] if k in result}
    for t in range(0,300,50):
        with np.load(folder/f'input-{t:04}.npz',allow_pickle=False) as f:
            proposal=f['actions'][:50].astype(float)
        action=route(np.asarray(trace),proposal,preview,simulate)
        if action['route']!='continue' or task.eval_success:break
        if t==200 and holds:
            # The settling copy was consumed. Restore only the executed prefix.
            ep=sim['restore'](seed)
            task=ep.task
            probe=sim['touched'](task,[task.object,task.cabinet])
            for start in range(0,len(trace)-1,50):
                with np.load(folder/f'input-{start:04}.npz',allow_pickle=False) as f:
                    for cmd in f['actions'][:50]:
                        task.take_action(cmd.astype(float),action_type='qpos')
            assert np.allclose(sample(),trace[-1],rtol=0,atol=1e-5)
    with np.load(folder/'scorer.npz',allow_pickle=False) as f:
        ref=f['step_xyz_tcp_grip_qpos'][:len(trace)-1,1:15]
    err=float(np.max(abs(np.asarray(trace[1:])[:,:14]-ref)))
    assert err<1e-5
    return dict(action=action,holds=holds,probes=probes,error=err)

if __name__=='__main__':
    import contextlib,gc,io,json,os,sys,traceback
    from pathlib import Path
    from cabinet_preview75 import api
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    root=Path(sys.argv[1])/'guided-selection'
    d={(str(r['step']),str(r['budget'])):root/'rollouts'/r['label']/'formal/A'
       for r in json.loads((root/'candidates.json').read_bytes())}
    keys=json.loads(sys.argv[4])
    cal=json.loads(sys.argv[5])
    sim=api()
    for i,key in enumerate(keys[int(sys.argv[2])::int(sys.argv[3])]):
        step,budget,seed=key.split('_')
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                row=run(sim,d[step,budget],int(seed),cal)
        except Exception:
            row=dict(failed=traceback.format_exc()[-300:])
        print('C141 '+json.dumps([key,row],default=lambda x:x.item()),flush=True)
        if i%3==2:gc.collect()
    os._exit(0)
