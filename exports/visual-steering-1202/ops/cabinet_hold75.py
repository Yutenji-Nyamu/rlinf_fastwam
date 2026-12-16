from cabinet_preview75 import api
from cabinet_judge75 import placement
from cabinet_release75 import change,action_plan
import sys,os,json,numpy as np
from pathlib import Path

def detect(p):
    initial=json.loads((p/'initial.json').read_bytes())['xyz']
    with np.load(p/'scorer.npz')as f:data=f['step_xyz_tcp_grip_qpos']
    bits=json.loads((p/'slot-events.json').read_bytes())['contacts']
    for c in map(json.loads,(p/'chunks.jsonl').read_bytes().splitlines()):
        if c['route']!=['task']:continue
        a=c['start']
        with np.load(p/f'input-{a:04d}.npz')as f:actions=f['actions']
        for i in range(a+1,min(c['end']+1,a+50)):
            row=data[i-1]
            kind=placement(row[1:4],row[4:7],row[7:10],initial,row[13],bits[i-1][0]==3,actions[i-a:],limit=.05)
            if kind:return kind,i
    return None,None

def release(sim,p,seed,cut):
    ep=sim['restore'](seed)
    task=ep.task
    with np.load(p/'scorer.npz')as f:ref=f['step_xyz_tcp_grip_qpos']
    cmds=action_plan(p)
    # Keep right arm and jaw on the most recently issued chunk. No next model call.
    last=next(c for c in map(json.loads,(p/'chunks.jsonl').read_bytes().splitlines())if c['start']<cut<=c['end'])
    pos=last['start']
    with np.load(p/f'input-{pos:04d}.npz')as f:
        cmds=np.vstack([cmds[:pos],f['actions']])
    cmds=np.vstack([cmds,np.repeat(cmds[-1:],30,axis=0)])
    cmds=change(cmds,cut,('release',.06,0))
    err=0
    for t,cmd in enumerate(cmds[:cut+25],1):
        task.take_action(cmd.astype(np.float64),action_type='qpos')
        if t<=cut:err=max(err,float(abs(sim['points'](task).ravel()-ref[t-1,1:7]).max()))
        if task.eval_success:break
    return dict(success=bool(task.eval_success),at=t,error=err)

if __name__=='__main__':
    sim=api();h=Path(sys.argv[1])/'hold75'
    for seed in sim['read'](sim['B']/'public/cabinet-train-origin192-v1.json')['seeds'][int(sys.argv[2])::int(sys.argv[3])]:
        dst=h/f'{seed}.json'
        if dst.exists():continue
        p=sim['EVALUATION']/f'cabinet-fixed73-recenter-44500-cabinet-train-origin192-v1/formal/A/seed-{seed}'
        kind,cut=detect(p)
        result=release(sim,p,seed,cut)if kind=='release'else {}
        dst.write_text(json.dumps(dict(seed=seed,kind=kind,cut=cut,before=sim['read'](p/'result.json')['native_success'],**result)))
    os._exit(0)
