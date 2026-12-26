"""Compare the same seeds under the originally issued official and autonomous controls.
Start from the captured reset, check every object and TCP pose, then wait 200 substeps.
"""
from vision181 import H,read,key,HERE,rootof
from pathlib import Path
import os,json,sys,time,gc
import numpy as np
def replay(sim,root,seed):
    ep=sim['restore'](seed)
    task=ep.task
    with np.load(root/'executed142.npz')as a:
        q=a['issued14'].astype(float)
        xyz=a['object_xyz'];tcp=a['left_tcp_xyz']
    result=read(root/'result.json')
    assert len(q)==result['steps']
    err=0.
    for i,x in enumerate(q):
        task.take_action(x.copy(),action_type='qpos')
        err=max(err,float(np.max(abs(sim['points'](task)[0]-xyz[i]))),
                float(np.max(abs(np.asarray(task.robot.get_left_tcp_pose())[:3]-tcp[i]))))
        if task.eval_success:break
    ok=bool(task.eval_success)
    assert i+1==len(q) and err<1e-5 and ok==bool(result['native_success']),(seed,i+1,len(q),err,ok)
    for _ in range(200):task.scene.step()
    return dict(steps=len(q),success=ok,stable=bool(task.check_success()),max_error=err)
def run():
    os.nice(14)
    from cabinet_preview75 import api
    sim=api()
    rows=[]
    for r in read(HERE/'scan.json'):
        f=HERE/'trials'/(key(r)+'-direct_open.json')
        if not f.exists():continue
        d=read(f)
        if not d['success']or d['stable']:continue
        official=H/'rollouts'/r['label']/'formal/A'/('seed-'+str(r['seed']))
        prior=replay(sim,official,r['seed']);gc.collect()
        plain=prior if official==rootof(r)else replay(sim,rootof(r),r['seed'])
        row=dict(style=r['style'],seed=r['seed'],official=prior,direct=plain,
                 direct_open=d,guided=read(HERE/'trials'/(key(r)+'-guided.json')))
        print('CHECK',json.dumps(row),flush=True)
        rows.append(row)
    assert len(rows)==3
    (HERE/'vision181_verify.json').write_text(json.dumps(rows,indent=1)+'\n')
if __name__=='__main__':run()
