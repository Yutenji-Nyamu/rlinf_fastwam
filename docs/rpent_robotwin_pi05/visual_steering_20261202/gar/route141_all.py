"""Replay archived commands in a CPU scene, then branch on the first screen() alert."""
import numpy as np
from route141 import screen,ROUTE,choose
from route141_replay import trial
from cabinet_slots import handle_position


def detect(sim,folder,seed):
    ep=sim['restore'](seed)
    task=ep.task
    probe=sim['touched'](task,[task.object,task.cabinet])
    with np.load(folder/'scorer.npz',allow_pickle=False) as f:
        check=f['step_xyz_tcp_grip_qpos'][:300,1:15]
    def sample():
        st=ep.env._robot_state(ep.sub)
        pair=probe()
        return np.r_[sim['points'](task).ravel(),st['left_tcp_pose'][:3],st['right_tcp_pose'][:3],
                     st['left_gripper'],st['right_gripper'],handle_position(task),pair[0,0],pair[1,1]]
    trace=[sample()]
    alert=None
    for t in range(0,300,50):
        with np.load(folder/f'input-{t:04}.npz',allow_pickle=False) as f:
            proposal=f['actions'][:50].astype(float)
        for cmd in proposal:
            task.take_action(cmd.copy(),action_type='qpos')
            trace.append(sample())
            if task.eval_success:break
        n=len(trace)-1-t
        alert=screen(np.asarray(trace[:t+1]),np.asarray(trace[t+1:]),proposal[:n])
        if alert or task.eval_success:break
    err=float(np.max(abs(np.asarray(trace[1:])[:,:14]-check[:len(trace)-1])))
    assert err<1e-5
    if alert:alert['route']=ROUTE[alert['reason']]
    return alert,err,len(trace)-1


def run(sim,d,seed,cal):
    hit,err,n=detect(sim,d/('seed-'+str(seed)),seed)
    row=dict(alarm=hit,error=err,steps=n)
    if hit:
        row.update(probe_ticket(sim,d,seed,cal,hit))
    return row

def probe_ticket(sim,d,seed,cal,ticket):
    probes=[]
    def preview(notification,axis,tilt):
        p=trial(sim,d,seed,notification,cal,axis,tilt)
        probes.append(p)
        return {k:p[k] for k in ('jam','opened','contact','stop') if k in p}
    return dict(action=choose(ticket,preview),probes=probes)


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
    for i,key in enumerate(list(keys)[int(sys.argv[2])::int(sys.argv[3])]):
        step,budget,seed=key.split('_')
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                if isinstance(keys,dict):
                    row=probe_ticket(sim,d[step,budget],int(seed),cal,keys[key])
                else:
                    row=run(sim,d[step,budget],int(seed),cal)
        except Exception:
            row=dict(failed=traceback.format_exc()[-300:])
        print('C141 '+json.dumps([key,row],default=lambda x:x.item()),flush=True)
        if i%3==2:gc.collect()
    os._exit(0)
