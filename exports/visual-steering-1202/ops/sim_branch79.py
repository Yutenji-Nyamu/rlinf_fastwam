"""Leave-one-control-out branching experiment on completed 192-seed drawer sweeps.

No score is written to the production queue. Use a single reference to select
reachable cases, replay them through physics and the real router, then open the
held-out score and compare all 192 decisions. The alternative suffix is an
archived action tape in this CPU experiment, not a policy inference.
"""
from pathlib import Path
import json,sys,time,multiprocessing,os
import numpy as np
from sim_cpu79 import save,attach,prepare_physics
from sim_reuse79 import SEEDS,BANK
from size_runtime import EVALUATION


def folder(route,step):
    return EVALUATION/f'cabinet-fixed73-{route}-{step}-{BANK}/formal/A'


def chunks(d):
    return list(map(json.loads,(d/'chunks.jsonl').read_bytes().splitlines()))


def select(reference,route):
    chosen={}
    original={}
    for seed in SEEDS:
        d=reference/f'seed-{seed}'
        original[seed]=json.loads((d/'result.json').read_bytes())['native_success']
        for c in chunks(d):
            if route in c['route']:
                chosen[seed]=c['start']
                break
    return chosen,original


def branch(sim,route,base,step,seed,cut):
    from cabinet_recenter_slots import RecenterSlots
    from cabinet_regrasp_slots import RegraspSlots
    start=time.monotonic()
    root=folder(route,step)/f'seed-{seed}'
    parent=folder(route,base)/f'seed-{seed}'
    plans=[(parent,c) for c in chunks(parent) if c['start']<cut]
    plans.extend((root,c)for c in chunks(root) if c['start']>=cut)
    ep=sim['restore'](seed)
    task=ep.task
    router=(RecenterSlots if route=='recenter' else RegraspSlots)(task)
    count,_,_,_=attach(task,'both',False)
    previous=ep.env._robot_state(ep.sub)
    j,geometry=0,[]
    first=None
    for d,c in plans:
        active=list(router.keys())
        assert active==c['route'] and j==c['start'],(j,c['start'],active,c['route'])
        if first is None and route in active:first=j
        with np.load(d/f'input-{j:04d}.npz')as batch:
            a=batch['actions']
            assert np.array_equal(batch['state'],np.asarray(previous['qpos_target14'],np.float32))
        for i,action in enumerate(a):
            task.take_action(action.astype(np.float64),action_type='qpos')
            j+=1
            state=ep.env._robot_state(ep.sub)
            pt=sim['points'](task)
            if route=='recenter':
                changed=router.update_with_plan(j,pt,previous,state,a[i+1:])
            else:
                changed=router.update(j,pt,previous,state)
            previous=state
            geometry.append([j,*pt.ravel(),*state['left_tcp_pose'][:3],*state['right_tcp_pose'][:3],
                state['left_gripper'],state['right_gripper'],*state['qpos_target14']])
            if changed or task.eval_success or j>=700:break
        assert j==c['end'],(seed,j,c['end'])
    assert first==cut and (task.eval_success or j==700)
    result=dict(route=route,base=base,step=step,seed=seed,cut=cut,n=j,ticks=count['ticks'],
                won=bool(task.eval_success),seconds=time.monotonic()-start)
    with np.load(root/'scorer.npz')as f:
        assert np.array_equal(geometry,f['step_xyz_tcp_grip_qpos']),(route,step,seed,j)
    ep.env.offload(clear_cache=True)
    return result


def work(k,d,tasks,sim):
    with (d/f'worker-{k}.log').open('wb')as out:
        os.dup2(out.fileno(),1)
        os.dup2(out.fileno(),2)
        for args in tasks:
            row=branch(sim,*args)
            save(d/('-'.join(map(str,args[:4]))+'.json'),row)


def run(d,lanes):
    d.mkdir()
    start=time.monotonic()
    compare={'recenter':(44500,[30000,35500,39000,45000,50000]),
             'regrasp':(46500,[27000,31000,35000,39000,45000,50000])}
    plans={}
    tasks=[]
    for route,(base,weights) in compare.items():
        chosen,ref=select(folder(route,base),route)
        plans[route]=(chosen,ref)
        for w in weights:
            tasks.extend((route,base,w,seed,cut)for seed,cut in chosen.items())
    save(d/'selection.json',{k:x[0]for k,x in plans.items()})
    print(len(tasks),'selected by control only')
    prepare_physics()
    from cabinet_release75 import api
    sim=api()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert len(list(Path('/proc/self/task').iterdir()))==1
    ctx=multiprocessing.get_context('fork')
    begin=time.monotonic()
    children=[ctx.Process(target=work,args=(k,d,tasks[k::lanes],sim)) for k in range(lanes)]
    for p in children:p.start()
    for p in children:p.join()
    assert all(p.exitcode==0 for p in children),[i for i,p in enumerate(children)if p.exitcode!=0]
    end=time.monotonic()
    results=[]
    for route,(base,weights) in compare.items():
        chosen,ref=plans[route]
        for step in weights:
            wins=ref.copy()
            actions=ticks=0
            for seed in chosen:
                row=json.loads((d/f'{route}-{base}-{step}-{seed}.json').read_bytes())
                wins[seed]=row['won']
                actions+=row['n']
                ticks+=row['ticks']
            reference={seed:json.loads((folder(route,step)/f'seed-{seed}/result.json').read_bytes())['native_success']for seed in SEEDS}
            results.append(dict(route=route,step=step,wins=sum(wins.values()),replayed=len(chosen),actions=actions,
                                ticks=ticks,mismatch=[k for k in wins if wins[k]!=reference[k]]))
    summary=dict(workers=lanes,startup=begin-start,wall=end-begin,verification=time.monotonic()-end,results=results)
    save(d/'summary.json',summary)
    print(len(results),sum(len(r['mismatch'])for r in results),'errors',end-begin)


if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
