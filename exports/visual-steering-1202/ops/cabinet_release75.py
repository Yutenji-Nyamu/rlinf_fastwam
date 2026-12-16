"""Follow real controls with a short change in release or carry timing; no contact edits."""
from cabinet_preview75 import api
import numpy as np,sys,os,json
from pathlib import Path

def action_plan(src):
    cs=list(map(json.loads,(src/'chunks.jsonl').read_text().splitlines()))
    rows=[]
    for c in cs:
        with np.load(src/f"input-{c['start']:04}.npz")as f:
            rows.extend(f['actions'][:c['end']-c['start']])
    return np.stack(rows)

def change(cmds,cut,kind,offset=0):
    mode,scale,hold=kind
    a=cmds.copy()
    if mode=='release':
        a[cut:,:6]=a[cut-1,:6]
        a[cut:,6]=np.minimum(1.,a[cut-1,6]+np.maximum(np.arange(1,len(a)-cut+1)-hold,0)*scale)
    if mode=='carry':
        t=np.arange(cut,len(a))
        for j in range(7):
            a[cut:,j]=np.interp(t-hold,np.arange(len(a)),cmds[:,j])
        a[cut:cut+hold,:7]=cmds[cut-1,:7]
        if scale!=1.:
            for j in range(7):
                a[cut:,j]=np.interp(cut-1+(t+1-cut)*scale,np.arange(len(a)),cmds[:,j])
    return a

def check(sim,root,src,seed,cut,options,label='release75'):
    tape=action_plan(src)
    expected=np.load(src/'scorer.npz')['step_xyz_tcp_grip_qpos']
    results=[]
    for kind in options:
        ep=sim['restore'](seed)
        task=ep.task
        cmds=change(tape,cut,kind)
        err=0
        stats=[]
        for i,a in enumerate(cmds[:cut+145],1):
            task.take_action(a.astype(np.float64),action_type='qpos')
            xyz=sim['points'](task)
            if i<=cut:
                err=max(err,float(abs(expected[i-1,1:7]-xyz.ravel()).max()))
            else:
                stats.append((xyz[0]-xyz[1]).tolist())
            if task.eval_success:break
        assert err<1.e-5
        results.append(dict(kind=kind,seed=seed,cut=cut,stop=i,err=err,success=bool(task.eval_success),final=stats[-1]))
        (root/f'{label}-{seed}.json').write_text(json.dumps(results))
        print(results[-1],flush=True)

if __name__=='__main__':
    sim=api();seed=int(sys.argv[2]);root=Path(sys.argv[1])
    src=sim['EVALUATION']/f'cabinet-fixed73-recenter-44500-cabinet-train-origin192-v1/formal/A/seed-{seed}'
    cut={223:244,1097:249,1954:240,1842:202}[seed]
    opts=([('carry',1.,i)for i in (2,5,9)]+[('carry',f,0)for f in (.7,.8,.9,1.1)]) if seed==1842 else [('release',f,h)for h in (0,4)for f in (.03,.06,.1,.2,1.)]
    check(sim,root,src,seed,cut,opts)
    os._exit(0)
