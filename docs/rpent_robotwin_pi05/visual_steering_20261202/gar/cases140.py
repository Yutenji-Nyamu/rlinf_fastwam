"""Measure actual object, hand and drawer states on discordant N10/N1 trajectories."""
from pathlib import Path
import json
import sys
import numpy as np


def run(folder):
    spec=json.loads((folder/'candidates.json').read_bytes())
    label,=[r['label'] for r in spec if r['step']==50000 and r['mode']=='ae']
    return folder/'rollouts'/label/'formal/A'


def read(case):
    result=json.loads((case/'result.json').read_bytes())
    with np.load(case/'scorer.npz') as f:
        a=f['step_xyz_tcp_grip_qpos']
    init=json.loads((case/'initial.json').read_bytes())
    origin=np.asarray(init['xyz'])
    assert len(a)==result['steps'] and len(a)>=200
    off=a[:,1:4]-a[:,4:7]
    distance=np.linalg.norm(a[:,1:3]-a[:,7:9],axis=1)
    drawer=origin[1,1]-a[:,5]
    lift=a[:,3]-origin[0,2]
    jaw=[]
    for t in range(200,min(350,len(a)),50):
        with np.load(case/f'input-{t:04}.npz') as data:
            jaw.extend(data['actions'][:min(50,len(a)-t),6])
    opens=np.flatnonzero(np.asarray(jaw)>.05)
    prev=199+int(opens[0]) if len(opens) else None
    mm=lambda v:np.round(v*1000.,1).tolist()
    return [len(a) if result['native_success'] else 0,mm(distance[99]),mm(drawer[199]),
            mm(lift[:300].max()),prev+2 if prev is not None else None,
            mm(off[prev]) if prev is not None else None,mm(off[-1]),mm(drawer[-1])]


def paired(teacher,baseline):
    old,new=map(run,(teacher,baseline))
    rows={}
    for fp in sorted(new.glob('seed-*/result.json')):
        a,b=old/fp.parent.name,fp.parent
        if not all(json.loads((p/'result.json').read_bytes())['native_success'] for p in [a,b]):
            rows[int(b.name[5:])]=[read(a),read(b)]
    return dict(cols=['win_step_or_zero','hand_xy100_mm','drawer200_mm','lift_max300_mm',
                      'first_open_after200','prior_offset_mm','final_offset_mm','drawer_end_mm'],
                order=['N10','N1'],cases=rows)


def replay(teacher,baseline):
    from cabinet_preview75 import api
    from open139 import one
    import contextlib,io,os,gc
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sim=api()
    rows={}
    for name,folder in [('N10',run(teacher)),('N1',run(baseline))]:
        for path in sorted(folder.glob('seed-*/result.json')):
            r=json.loads(path.read_bytes())
            if r['native_success']:continue
            with np.load(path.parent/'scorer.npz') as f:
                a=f['step_xyz_tcp_grip_qpos']
            with np.load(path.with_name('input-0200.npz')) as f:
                ix=np.flatnonzero(f['actions'][:50,6]>.05)
            if not len(ix):continue
            t=199+int(ix[0])
            d=a[t,1:4]-a[t,4:7]
            if abs(d[:2]).max()>.025 or not .007<d[2]<.12:continue
            with contextlib.redirect_stdout(io.StringIO()):
                rec=one(sim,folder,r['seed'])
            rows[name+'_'+str(r['seed'])]=rec
            gc.collect()
    return rows


def placement_check(folder):
    """Compare the same placement logic on every failed trial where a grasp was close at t100."""
    import os,contextlib,gc,io
    from cabinet_preview75 import api
    from ready139 import one,Carry
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    sim=api()
    result={}
    for file in sorted(folder.glob('seed-*/result.json')):
        row=json.loads(file.read_bytes())
        if row['native_success'] or read(file.parent)[1]>50:continue
        seed=row['seed']
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rec=one(sim,folder,seed,Carry)
            result[seed]=dict(prefix=rec['prefix'],error=rec['max_error'],success=rec['success_at'],
                              xy_mm=rec['start']['error_xy_mm'],contact=rec['start']['left_contact'],
                              added=rec['added'],revision=rec.get('revision'))
        except ValueError as err:
            result[seed]=dict(reason=str(err))
        gc.collect()
    return result


if __name__=='__main__':
    print(json.dumps(paired(*map(Path,sys.argv[1:]))))
