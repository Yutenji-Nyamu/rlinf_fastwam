"""CPU replay only. Hold, replay an issued suffix, or change left-arm timing while retaining the right arm."""
import json, sys, os
from pathlib import Path
import numpy as np
from cabinet_preview75 import api
from cabinet_release75 import action_plan, change


def branch(sim, p, seed, cut, mode, value, length):
    ep = sim['restore'](seed)
    task = ep.task
    touch = sim['touched'](task, [task.object, task.cabinet])
    with np.load(p/'scorer.npz') as f:
        truth = f['step_xyz_tcp_grip_qpos']
    cmds = action_plan(p)
    if mode == 'hold':
        cmds[cut:, :7] = cmds[cut-1, :7]
    if mode == 'slow':
        cmds = change(cmds, cut, ('carry', value, 0))
    if mode == 'previous':
        with np.load(p/f'input-{value:04}.npz') as f:
            remain = f['actions'][cut-value:]
        cmds[cut:cut+len(remain)] = remain
        length = len(remain)
    if mode == 'reverse':
        # Follow the recent approach backwards. Hold the object-side fingers.
        cmds[cut:cut+value, :6] = cmds[cut-value-1:cut-1,:6][::-1].copy()
        cmds[cut+value:, :6] = cmds[cut+value-1, :6]
        cmds[cut:, 6] = cmds[cut-1,6]
    if mode == 'lift':
        q=cmds[cut-1,:7]
        cmds[cut:, :7]=q
        cmds[cut:, 6]=np.maximum(0.,q[6]-np.arange(1,len(cmds)-cut+1)*.06)
        cmds[cut+12:cut+12+value,:6] = cmds[cut-value-1:cut-1,:6][::-1].copy()
        cmds[cut+12+value:, :6]=cmds[cut+11+value,:6]
    if mode == 'retreat':
        cmds[cut:cut+value, :7] = cmds[cut-value-1:cut-1,:7][::-1].copy()
        cmds[cut+value:, :7] = cmds[cut+value-1, :7]
    err = 0.
    xyz0 = sim['points'](task)[0].copy()
    check = cut + length if mode == 'baseline' else cut
    lost = None
    first_drop = None
    max_move = 0.
    for i, cmd in enumerate(cmds[:cut + length], 1):
        task.take_action(cmd.astype(np.float64), action_type='qpos')
        xyz = sim['points'](task)
        if i <= check:
            err = max(err, float(abs(xyz.ravel()-truth[i-1, 1:7]).max()))
        if i <= cut:
            continue
        if lost is None and touch()[0, 0] != 3:
            lost = i
        if first_drop is None and xyz[0, 2] < xyz0[2]-.10:
            first_drop = i
        max_move = max(max_move, float(np.linalg.norm(xyz[0,:2]-xyz0[:2])))
        if task.eval_success:
            break
    assert err < 1e-5
    return dict(seed=seed, cut=cut, mode=mode, value=value, checked=check, error=err, stop=i,
                won=bool(task.eval_success), lost=lost, first_drop=first_drop,
                end_rise_mm=round(float(1000*(xyz[0,2]-xyz0[2])),1), max_move_mm=round(max_move*1000,1),
                final_xy_mm=(1000*(xyz[0,:2]-xyz[1,:2])).round(1).tolist())



def experiments():
    for seed, cut in [(70, 283), (877, 236)]:
        yield (seed, cut, 'baseline', 0, 100)
        yield (seed, cut, 'hold', 0, 15)
        for scale in (.5,.75,.9):
            yield (seed, cut, 'slow', scale, 130)
    yield (70, 283, 'previous', 250, 17)
    for seed, cut in [(70,37), (964,37), (819,51)]:
        yield (seed, cut, 'baseline', 0, 14)
        yield (seed, cut, 'hold', 0, 14)
        yield (seed, cut-1, 'hold', 0, 14)


if __name__=='__main__':
    sim=api()

    jobs=[]
    for tag,cut in [('early-36000-36000-36000',236),('final-40000-40000-40000',287)]:
        for v in (1., .95, .9, .85, .8, .75, .65, .5):
            jobs.append((tag,cut,v))
    out=[]
    for tag,cut,v in jobs[int(sys.argv[1])::int(sys.argv[2])]:
        p=sim['EVALUATION']/f'cabinet-joint93-{tag}-cabinet-train-origin192-v1/formal/A/seed-877'
        with np.load(p/f'input-{cut:04}.npz') as f:
            assert np.array_equal(action_plan(p)[cut:cut+50],f['actions'])
        stat=branch(sim,p,877,cut,'baseline' if v==1. else 'slow',v,50)
        stat.update(tag=tag)
        out.append(stat)

    root=sim['EVALUATION']/'cabinet-joint93-early-36000-36000-36000-cabinet-train-origin192-v1/formal/A'
    args=list(experiments())[int(sys.argv[1])::int(sys.argv[2])]
    out+=[branch(sim, root/f'seed-{row[0]}', *row) for row in args]

    root=sim['EVALUATION']/'cabinet-joint93-early-36000-36000-36000-cabinet-train-origin192-v1/formal/A'
    p=root/'seed-819'
    jobs=[(cut,mode,n) for cut in (50,51) for mode in ('reverse','lift','retreat') for n in (8,16,24)]
    out+=[branch(sim,p,819,cut,m,n,40) for cut,m,n in jobs[int(sys.argv[1])::int(sys.argv[2])]]
    print('RESULT109='+json.dumps(out),flush=True)
    os._exit(0)
