"""Replay the first observed Astra move in the CPU controller. Not a full trial."""
from pathlib import Path
import json,sys,os,contextlib
import numpy as np
here=Path(__file__).resolve().parent
m=here.parent
home=m.parent/'handoff182'
sys.path[:0]=[str(m/'recovery185'),str(m/'five182'),str(m/'baseline183')]
from direct import parse,interpolate
from sim_cpu79 import prepare_physics
import rebuild as sim
import arm183

def run():
    os.environ['SIM_TWIN_TASK']=sim.tasks[0]
    prepare_physics()
    sim.init()
    arms=arm183.load(home/'x185/kinematics.npz')
    row=sim.bank(0)['by_seed']['0']
    code="move(45, 'right', xyz=[0.085,-0.135,0.91], wxyz=[0.5,0.5,0.5,0.5], opening=1)"
    with np.load(home/'native186/scores/0/5/0/tape.npz') as z:
        obs=z['inputs16'][0].reshape(2,8)
        joints=z['states'][0,:14]
    ref=arm183.poses(arms,joints,pad=0.)
    ep=sim.make(0,0,row['episode_info'])
    q,w=sim.measure(ep)
    sim.close(ep)
    target=interpolate(obs,parse(code,160)).reshape(-1,2,8)
    cmd,err=arm183.project(arms,q,target,pad=0.)
    result,data,_=sim.replay(0,0,row,cmd,0,np.array([w]))
    measured=data['w']
    points=measured[-1]
    delta=lambda x:np.round(x*1000,2).tolist()
    return dict(seed=0,code=code,source='three cameras, state, calibration, instruction',steps=result['n'],
       reset_max_mm=delta(np.max(np.abs(ref[:,:3]-obs[:,:3]))),
       ik_last_mm=delta(err[-1,1,0]),ik_last_rad=float(err[-1,1,1]),ik_peak_mm=delta(err[:,1,0].max()),
       object_drift_mm=delta(np.linalg.norm(measured[:,0]-w[0],axis=1).max()),
       right_tcp_mm=delta(points[-1]),initial_right_tcp_mm=delta(w[-1]),complete=result['ok'])
if __name__=='__main__':
    with open(os.devnull,'w') as out,contextlib.redirect_stdout(out):
        r=run()
    print(json.dumps(r),flush=True)
    os._exit(0)
