from pathlib import Path
import sys,os,numpy as np,json,time
import cabinet_route75 as router
from cabinet_regrasp_slots import RecoveryRoute
from cabinet_preview75 import api,predict

def run(sim,seed,p):
    data=np.load(p/'scorer.npz')['step_xyz_tcp_grip_qpos']
    bits=sim['read'](p/'slot-events.json')['contacts']
    # Recover missing contacts by replaying the executed controls from the same run.
    if len(bits)<len(data):
        from cabinet_release75 import action_plan
        t=sim['restore'](seed).task
        contacts=sim['touched'](t,[t.object,t.cabinet])
        for j,cmd in enumerate(action_plan(p)):
            t.take_action(cmd.astype(np.float64),action_type='qpos')
            assert abs(sim['points'](t).ravel()-data[j,1:7]).max()<1e-5
            pair=contacts()
            if j>=len(bits):bits.append([int(pair[0,0]),int(pair[1,1])])
    initial=sim['read'](p/'initial.json')['xyz']
    agent=router.Drawer75.__new__(router.Drawer75)
    RecoveryRoute.__init__(agent,*initial)
    agent.seed=seed;agent.mode='placement';agent.initial=initial
    agent.prevent=agent.center=False
    agent.contacts=[];agent.tape=[];agent.alarm=None;agent.checks=[]
    errors=[]
    def preview(mode,seed,tape,xyz):
        pred=predict(sim,seed,tape,mode)
        errors.append(float(abs(xyz-np.asarray(pred['entry'])).max()))
        return pred['alert']
    router.preview=preview
    def state(t):return dict(left_tcp_pose=data[t,7:10],left_gripper=data[t,13])
    for chunk in map(json.loads,(p/'chunks.jsonl').read_bytes().splitlines()):
        a=chunk['start']
        with np.load(p/f'input-{a:04}.npz')as f:actions=f['actions']
        assert chunk['route']==agent.keys()
        if agent.plan(a,data[a-1,1:7].reshape(2,3),state(a-1),actions):break
        for t in range(a,chunk['end']):
            agent.read_contacts=lambda:np.diag(bits[t])
            changed=agent.after(t+1,data[t,1:7].reshape(2,3),state(t),actions[t-a],actions[t-a+1:])
            if changed:
                assert agent.center or t+1==chunk['end']
                break
        if agent.center:break
    return dict(seed=seed,switched=agent.center,events=agent.events,checks=agent.checks,
                prefix=max(errors,default=0.),original=sim['read'](p/'result.json')['native_success'])

if __name__=='__main__':
    sim=api()
    h=Path(sys.argv[1])/(sys.argv[4] if len(sys.argv)>4 else 'gate75')
    ref=sim['EVALUATION']/'cabinet-fixed73-regrasp-46500-cabinet-train-origin192-v1/formal/A'
    seeds=sim['read'](sim['B']/'public/cabinet-train-origin192-v1.json')['seeds']
    for seed in seeds[int(sys.argv[2])::int(sys.argv[3])]:
        f=h/f'{seed}.json'
        if not f.exists():
            f.write_text(json.dumps(run(sim,seed,ref/f'seed-{seed}')))
    os._exit(0)
