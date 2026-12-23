"""Matched prefix interventions. Uses simulator teacher for diagnosis, never enters evaluation."""
import sys,os,json,gc,io,contextlib
from pathlib import Path
H=Path(__file__).resolve().parent
if sys.argv[1]=='check':
    import runmaterial147 as host
    from concurrent.futures import ThreadPoolExecutor
    host.env['PYTHONPATH']=str(H.parent/'eval152')+':'+host.env['PYTHONPATH']
    with ThreadPoolExecutor(4)as pool:assert list(pool.map(lambda i:host.call('rescue154.py',str(i)),range(4)))==[0]*4
    sys.exit()
import numpy as np
from cabinet_preview75 import api
from planner119 import Arm
from route141_replay import recover
read=lambda f:json.loads(f.read_bytes())
S=H.parent/'style-selection152'
data=read(H/'case154-44000.json')['rows']
spec=read(S/'runtime-global_step_44000/styles.json')
sim=api()
cal=read(H.parent/'eval143/calibration119.json')
D=H/'rescues154'
D.mkdir(exist_ok=True)
def tasklist():
    for k in [7,8,15,14,6]:
        for s,r in data[str(k)].items():
            if r['ok']or not data['5'].get(s,{}).get('ok'):continue
            if r['sustained_mm']<45 and k in (7,14):yield k,int(s),'regrasp',min(150,r['close'][0]+10)
            elif r['release']and r['release'][3]>65 and r['release'][2]<65:yield k,int(s),'place',r['release'][0]-1
    for s,r in data['13'].items():
        if r['ok']or r['move50_mm']<=60 or not data['6'].get(s,{}).get('ok'):continue
        yield 6,int(s),'air',0
def run(k,s,route,cut):
    p=S/'rollouts'/spec[str(k)]['label']/'formal/A'/f'seed-{s}'
    with np.load(p/'executed142.npz')as z:
        tape=z['issued14'].astype(float)
        o=z['object_xyz'];l=z['left_tcp_xyz'];d=z['drawer_xyz']
    def play(a,teacher=False,axis='x'):
        ep=sim['restore'](s)
        task=ep.task
        origin=sim['points'](task).copy()
        err=0
        for i,cmd in enumerate(a):
            task.take_action(cmd.copy(),action_type='qpos')
            if i<cut:err=max(err,float(abs(sim['points'](task)[0]-o[i]).max()))
            if task.eval_success:break
        assert err<1e-5,err
        stop=None
        if teacher:
            t=dict(cut=cut,route=route,reason='empty_grip'if route=='regrasp'else 'wide')
            try:
                r=recover(ep,sim,Arm(task.robot,'left'),origin,t,cal,tape[cut:],axis)
                stop=r.get('stop')
            except ValueError as e:stop=str(e)[:32]
        win=bool(task.eval_success)
        for _ in range(200):task.scene.step()
        return dict(ok=win,stable=bool(task.check_success()),err=err,n=int(task.take_action_cnt),stop=stop)
    result={}
    if route=='air':
        # Remove time only in the original fast prefix, then play every contact command unchanged.
        near=np.flatnonzero(np.linalg.norm(l-o,axis=-1)<.10)
        if not near.size:return dict(skip='no approach')
        end=int(near[0])-4
        if end<10:return dict(skip='no air interval')
        result['base']=play(tape)
        for ratio in [.75,.60]:
            ticks=max(4,round(end*ratio))
            grid=np.linspace(0,end-1,ticks)
            a=np.stack([np.interp(grid,np.arange(end),v)for v in tape[:end].T],1)
            result[str(ratio)]=play(np.concatenate([a,tape[end:]]))
        result['air_steps']=end
    else:
        if route=='place':
            a=tape.copy();a[cut,6]=1.
            result['jaw']=play(a[:min(700,cut+65)])
        result['teacher']=play(tape[:cut],True)
        if route=='regrasp'and not result['teacher']['stable']:result['alt']=play(tape[:cut],True,'y')
    return result
for k,s,route,cut in list(tasklist())[int(sys.argv[2])::4]:
    f=D/f'{k}-{s}.json'
    if f.exists():continue
    with contextlib.redirect_stdout(io.StringIO()):r=run(k,s,route,cut)
    out=dict(k=k,seed=s,route=route,cut=cut,results=r)
    f.write_text(json.dumps(out));print(k,s,route,flush=True);gc.collect()
os._exit(0)
