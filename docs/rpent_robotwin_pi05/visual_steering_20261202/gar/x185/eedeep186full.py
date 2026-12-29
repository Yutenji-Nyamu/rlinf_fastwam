"""Independent physical resets and fixed external EE commands. Pair every solve
from the original state. If the second world diverges, re-solve from its own
actual joints for physics. Never reuse a request with a different start.
Pass the six eeprobe arguments and set PYTHONPATH to the archived evaluator.
"""
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import inspect,json,os,sys,time,hashlib
import numpy as np
from eedeep186 import reset_factory


def runpair(ep, peer, trace, tape, ref, world, n, root, label):
    import torch
    from curobo.opt.particle.parallel_mppi import ParallelMPPI as MP
    assert len(tape)>=n+3
    assert not ep.task.robot.communication_flag
    owner=ep.task.robot
    ids={}
    for side in ('left','right'):
        mg=getattr(owner,side+'_planner').motion_gen
        for name in ('trajopt_solver','js_trajopt_solver'):
            for o in getattr(mg,name).solver.optimizers:
                if isinstance(o,MP):ids[id(o)]=(side,name,o)
    assert len(ids)==4
    stats=Counter()
    normal,opt=reset_factory(MP,ids,stats)
    counts=Counter()
    opt_lib={}
    def cached(o):
        if id(o) not in ids:return MP_DEFAULT(o)
        if id(o) not in opt_lib:
            normal(o)
            opt_lib[id(o)]=(o.sample_lib,o.mean_lib)
            counts['boot']+=1
        else:
            o.sample_lib,o.mean_lib=opt_lib[id(o)]
            opt(o)
    MP_DEFAULT=MP.reset_seed
    def q(robot,side):return np.array(getattr(robot,side+'_entity').get_qpos(),copy=True)
    def equal(a,b):
        return a.keys()==b.keys() and all(np.array_equal(a[k],b[k]) for k in a)
    def clone(y):
        return {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in y.items()}
    def snapshot(side):
        result={}
        for s,name,o in ids.values():
            if s!=side:continue
            for k,t in [('mean',o.mean_lib.samples),('table',o._sample_set),('rng',o.mean_lib.halton_generator._int_gen.get_state()),('index',o.mean_lib.halton_generator._index_buffer)]:
                if t is not None:result[name+k]=t.detach().cpu().numpy().copy()
        return result
    rows=[];plans={};ordinal=0;cur=-1
    def bind(side):
        fn=getattr(owner,side+'_plan_path')
        def paired(goal):
            nonlocal ordinal
            start=q(owner,side)
            if cur<3:
                out=fn(goal)
                plans[side]=(start,goal.copy(),clone(out))
                return out
            verify=(ordinal<8 or cur%10==0 or cur>=n-1)
            def one(reset):
                with patch.object(MP,'reset_seed',reset):
                    torch.cuda.synchronize()
                    tic=time.perf_counter()
                    out=fn(goal.copy())
                    torch.cuda.synchronize()
                    sec=time.perf_counter()-tic
                return clone(out),sec,snapshot(side) if verify else {}
            reverse=(cur%2==0 and cur>3)
            if reverse:
                y,tb,y_state=one(cached)
                x,ta,x_state=one(normal)
            else:
                x,ta,x_state=one(normal)
                y,tb,y_state=one(cached)
            row=dict(step=cur+1,side=side,reverse=reverse,base=ta,fast=tb,same=equal(x,y))
            if verify:row['state_equal']=equal(x_state,y_state)
            if not row['same'] or cur%19==0:
                z,_,_=one(normal)
                row.update(repeat=equal(x,z),candidate_repeat=equal(y,z))
            if not row['same']:
                row['diff']={k:(float(np.max(np.abs(x[k]-y[k]))) if isinstance(x[k],np.ndarray) and x[k].shape==np.shape(y[k]) and x[k].dtype.kind=='f' else [np.shape(x[k]),np.shape(y[k])]) for k in x if not np.array_equal(x[k],y[k])}
            ordinal+=1
            rows.append(row)
            with (root/(label+'.jsonl')).open('a')as fp:print(json.dumps(row),file=fp)
            plans[side]=(start,goal.copy(),y)
            return x
        def independent(goal):
            here=q(peer.task.robot,side)
            hit=plans.get(side)
            if hit is not None and np.array_equal(here,hit[0]) and np.array_equal(goal,hit[1]):
                counts['same_start']+=1
                return clone(hit[2])
            counts['own_start']+=1
            with patch.object(MP,'reset_seed',normal if cur<3 else cached):
                return fn(goal.copy(),last_qpos=here)
        setattr(owner,side+'_plan_path',paired)
        setattr(peer.task.robot,side+'_plan_path',independent)
    bind('left');bind('right')
    agents=[ep,peer]
    trace_rows=[[trace(v)]for v in agents]
    start=time.perf_counter()
    for cur in range(n+3):
        if (root/'stop').exists()or torch.cuda.mem_get_info()[0]<7168*2**20:break
        plans.clear()
        for j,v in enumerate(agents):
            if v.task.eval_success:continue
            v.task.take_action(tape[cur].copy(),action_type='ee')
            trace_rows[j].append(trace(v))
        if cur==2:(root/(label+'.warm')).touch()
        if cur%8==3:print(cur+1,len(rows),sum(r['same'] for r in rows),dict(stats),dict(counts),flush=True)
        if all(v.task.eval_success for v in agents):break
    records=[];tracks=[]
    for j,v in enumerate(agents):
        ok=bool(v.task.eval_success)
        for _ in range(200):v.task.scene.step()
        stable=bool(v.task.check_success())
        q0,w0=map(np.array,zip(*trace_rows[j]))
        tracks.append((q0,w0,*trace(v)))
        records.append(dict(steps=len(q0)-1,official=ok,settled=stable,hash=hashlib.sha256(q0.tobytes()+w0.tobytes()).hexdigest(),
            ref_max_state=float(abs(q0-ref[:len(q0)]).max()),ref_max_world_mm=float(1000*abs(w0-world[:len(w0)]).max())))
    def fork(a,b):
        ix=next((i for i,(x,y) in enumerate(zip(a,b))if not np.array_equal(x,y)),None)
        return ix if ix is not None or len(a)==len(b) else min(len(a),len(b))
    r=dict(n=len(rows),same=sum(a['same'] for a in rows),base=sum(a['base']for a in rows),fast=sum(a['fast']for a in rows),
           state_equal=sum(a.get('state_equal',False)for a in rows),state_n=sum('state_equal'in a for a in rows),
           repeats=sum(a.get('repeat',False)for a in rows),repeats_n=sum('repeat'in a for a in rows),
           stats=dict(stats),counter=dict(counts),agents=records,
           equal=[np.array_equal(a,b) for a,b in zip(*tracks)],
           fork=[fork(a,b)for a,b in list(zip(*tracks))[:2]],
           peak_mib=torch.cuda.max_memory_reserved()/2**20,elapsed=time.perf_counter()-start)
    (root/(label+'.json')).write_text(json.dumps(r))
    print(json.dumps(r),flush=True)

if __name__=='__main__':
    assert sys.argv[4]==os.environ['CUDA_VISIBLE_DEVICES']=='5'
    import eeprobe186 as ee,torch
    torch.cuda.set_per_process_memory_fraction(2048*2**20/torch.cuda.get_device_properties(0).total_memory,0)
    source=inspect.getsource(ee.run).split('    vals=[trace(ep)]')[0]
    source+="""
    with patch.object(ctx['robot'],'CuroboPlanner',ctx['Empty']):
        peer=make(t,seed,row['episode_info'])
    peer.task.actor_pose=True
    peer.task._update_render=lambda:None
    runpair(ep,peer,trace,commands,ref,world,n,root,label)
"""
    scope=dict(vars(ee),runpair=runpair,patch=patch)
    exec(compile(source,'<paired-physics>','exec'),scope)
    scope['run']()
    os._exit(0)
