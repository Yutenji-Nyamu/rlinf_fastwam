"""Verify six completed fixed-B16 drawer sweeps on CPU. No live policy or queue writes."""
import json,multiprocessing,os,sys,time
from pathlib import Path
import numpy as np
from sim_cpu79 import attach,prepare_physics,save
from sim_branch79 import chunks
from sim_screen81 import plan,audit,batch_members,location,SEEDS

CASES={'recenter':('cabinet-placement75-route-only-44500',
         ['cabinet-placement75-'+n for n in ('early-22500','best-24000','final-25000')]),
       'regrasp':('fixed73-regrasp-46500',
         ['cabinet-retry75-'+n for n in ('early-22500','best-23500','final-25000')])}


def verify(p):
    left,right=map(location,(p['base'],p['target']))
    for path in (left,right):
        widths={r['numerical_width'] for f in path.glob('batches-g*.jsonl')
                for l in f.read_bytes().splitlines() for r in json.loads(l)['requests']}
        assert widths=={16},widths
    report=audit(p,right,batch_members(right.glob('batches-g*.jsonl')),right)
    def veto(folder,seed,cut):
        return {f.name:f.read_bytes() for f in (folder/f'seed-{seed}').glob('veto-*.npy')
                if int(f.stem[5:])<=cut}
    extra=0
    changed=[]
    for seed in SEEDS:
        cut=p['active'].get(seed,700)
        saved=veto(left,seed,cut)
        if saved!=veto(right,seed,cut):changed.append(seed)
        extra+=len(saved)
    winners={s for s in SEEDS if json.loads((right/f'seed-{s}/result.json').read_bytes())['native_success']}
    ref=set(p['win_ref'])
    report.update(gains=sorted(winners-ref),losses=sorted(ref-winners),failed=sorted(set(SEEDS)-winners),
                  veto_count=extra,veto_diff=changed)
    report['accepted'] &= not changed
    return report


def branch(sim,route,base,step,seed,cut):
    from cabinet_route75 import Drawer75
    from cabinet_regrasp_slots import RegraspSlots
    start=time.monotonic()
    root=location(step)/f'seed-{seed}'
    parent=location(base)/f'seed-{seed}'
    plans=[(parent,c) for c in chunks(parent) if c['start']<cut]
    plans.extend((root,c)for c in chunks(root) if c['start']>=cut)
    ep=sim['restore'](seed)
    task=ep.task
    router=Drawer75(task,seed,'placement') if route=='recenter' else RegraspSlots(task)
    count,_,_,_=attach(task,'both',False)
    previous=ep.env._robot_state(ep.sub)
    j,geometry=0,[]
    first=None
    for d,c in plans:
        with np.load(d/f'input-{j:04d}.npz')as batch:
            a=batch['actions']
            assert np.array_equal(batch['state'],np.asarray(previous['qpos_target14'],np.float32))
        if route=='recenter':
            veto=d/f'veto-{j:04d}.npy'
            proposed=np.load(veto) if veto.is_file() else a
            assert router.plan(j,sim['points'](task),previous,proposed)==veto.is_file()
        active=list(router.keys())
        assert active==c['route'] and j==c['start'],(j,c['start'],active,c['route'])
        if first is None and route in active:first=j
        for i,action in enumerate(a):
            task.take_action(action.astype(np.float64),action_type='qpos')
            j+=1
            state=ep.env._robot_state(ep.sub)
            pt=sim['points'](task)
            if route=='recenter':
                changed=router.after(j,pt,state,action,a[i+1:])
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
            save(d/f"{row['step']}-{row['seed']}.json",row)


def run(d,lanes):
    d.mkdir()
    start=time.monotonic()
    jobs=[]
    trials=[]
    for route,(control,targets) in CASES.items():
        for target in targets:
            p=plan(control,target,route)
            jobs.extend((route,control,target,seed,cut)for seed,cut in p['active'].items())
            trials.append(p)
    print(len(jobs),'selected by reference only')
    prepare_physics()
    from cabinet_release75 import api
    sim=api()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    assert len(list(Path('/proc/self/task').iterdir()))==1
    ctx=multiprocessing.get_context('fork')
    begin=time.monotonic()
    children=[ctx.Process(target=work,args=(k,d,jobs[k::lanes],sim))for k in range(lanes)]
    for p in children:p.start()
    reports=[]
    for trial in trials:
        report=verify(trial)
        reports.append(report)
        save(d/'archives.json',reports)
        print(report['target'],report['accepted'],report['wins'])
    for p in children:p.join()
    assert all(p.exitcode==0 for p in children),[i for i,p in enumerate(children)if p.exitcode!=0]
    for row,p in zip(reports,trials):
        logs=[json.loads((d/f"{p['target']}-{s}.json").read_bytes())for s in p['active']]
        wins={s for s,w in p['carry'].items() if w}|{r['seed'] for r in logs if r['won']}
        diff=sorted((set(SEEDS)-wins)^set(row['failed']))
        row.update(actions=sum(r['n']for r in logs),ticks=sum(r['ticks']for r in logs),physics_diff=diff)
        row['accepted'] &= not diff
    save(d/'summary.json',dict(reports=reports,workers=lanes,elapsed_s=time.monotonic()-start))
    print('equivalent',all(r['accepted']for r in reports))

if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]))
