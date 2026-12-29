"""One isolated physics replay of an X tape. Interleave A/B single-arm calls;
advance with original A only. No renderer or policy. Does not patch installed files.
Use the same scope, environment and arguments as eeprobe186 and pass an empty output directory with a go file.
"""
import functools, inspect, json, os, sys, time
from collections import Counter
from unittest.mock import patch

def reset_factory(MP, allowed, count):
    original=MP.reset_seed
    signatures={}
    def signature(o):
        return (o.n_problems,o.action_horizon,o.d_action,o.seed,o.n_iters,
                o.sampled_particles_per_problem,o.sample_per_problem,
                o.sample_params.seed,tuple(o.sample_params.sample_ratio.items()),
                o.sample_params.fixed_samples,str(o.tensor_args))
    def base(o):
        original(o)
        if id(o) in allowed:
            signatures[id(o)]=signature(o)
    def opt(o):
        if id(o) not in allowed or signatures.get(id(o))!=signature(o):
            count['fallback']+=1
            return base(o)
        p=o.sample_params
        g=o.mean_lib.halton_generator
        if (not p.fixed_samples or p.sample_ratio.get('stomp')!=1 or
            o.sample_lib.samples is None or not o.sample_lib.fixed_samples or
            g._seed!=2567 or g._store_buffer!=2000 or o.mean_lib.fixed_samples):
            count['fallback']+=1
            return base(o)
        # Restore the second stream as a newly constructed Halton sampler would.
        # Its 2000 cached points are immutable under buffered draws.
        g._int_gen.manual_seed(g._seed)
        g._index_buffer=None
        o.mean_lib.seed=g._seed
        o.mean_lib.samples=None
        o.mean_lib.sample_shape=0
        o.update_samples()
        super(MP,o).reset_seed()
        count['reuse']+=1
    return base,opt

def test(task, step, vals, ref, world, n, root, label):
    import numpy as np
    import torch
    from curobo.opt.particle.parallel_mppi import ParallelMPPI as MP
    assert not task.robot.communication_flag
    ids={}
    for side in ['left','right']:
        mg=getattr(task.robot,side+'_planner').motion_gen
        for name in ('trajopt_solver','js_trajopt_solver'):
            for o in getattr(mg,name).solver.optimizers:
                if isinstance(o,MP):ids[id(o)]=(side,name,o)
    assert len(ids)==4
    stats=Counter()
    base,fast=reset_factory(MP,ids,stats)
    rows=[]
    def same(a,b):
        return a.keys()==b.keys() and all(np.array_equal(a[k],b[k]) for k in a)
    def wrap(fn,side):
        @functools.wraps(fn)
        def paired(*a,**kw):
            def run(f):
                with patch.object(MP,'reset_seed',f):
                    torch.cuda.synchronize()
                    begin=time.perf_counter()
                    out=fn(*a,**kw)
                    torch.cuda.synchronize()
                    sec=time.perf_counter()-begin
                    state={}
                    if len(rows)<16 or len(rows)%32==0:
                        for s,name,o in ids.values():
                            if s!=side:continue
                            for k,t in [('mean',o.mean_lib.samples),('table',o._sample_set),
                                        ('index',o.mean_lib.halton_generator._index_buffer),
                                        ('rng',o.mean_lib.halton_generator._int_gen.get_state())]:
                                if t is not None:state[name+k]=t.detach().cpu().numpy().copy()
                    return {k:np.asarray(v).copy() for k,v in out.items()},sec,state
            reverse=(len(rows)//2)%2==1
            if reverse:
                y,tb,ys=run(fast)
                x,ta,xs=run(base)
            else:
                x,ta,xs=run(base)
                y,tb,ys=run(fast)
            row=dict(side=side,step=len(rows)//2+4,reverse=reverse,same=same(x,y),base=ta,fast=tb)
            if xs: row.update(state_equal=same(xs,ys),state_diff=[k for k in xs if k not in ys or not np.array_equal(xs[k],ys[k])])
            if not row['same'] or len(rows)%8==0:
                z,_,_=run(base)
                row.update(repeat=same(x,z),candidate_repeat=same(y,z))
            if not row['same']:
                row['diff']={k:(float(np.max(np.abs(x[k]-y[k]))) if x[k].shape==y[k].shape and x[k].dtype.kind=='f' else [x[k].shape,y[k].shape]) for k in x if not np.array_equal(x[k],y[k])}
            rows.append(row)
            with (root/(label+'.jsonl')).open('a') as f:print(json.dumps(row),file=f)
            return {k:v.item() if v.ndim==0 else v for k,v in x.items()}
        return paired
    for side in ['left','right']:
        name=side+'_plan_path'
        setattr(task.robot,name,wrap(getattr(task.robot,name),side))
    for i in range(3,n+3):
        step(i)
        if task.eval_success:break
        if i%8==3:
            print(i+1,dict(stats),len(rows),sum(r['same'] for r in rows),flush=True)
            if (root/'stop').exists() or torch.cuda.mem_get_info()[0]<7680*2**20:break
    ok=bool(task.eval_success)
    for _ in range(200):task.scene.step()
    q,w=map(np.array,zip(*vals))
    r=dict(arms=len(rows),matches=sum(a['same'] for a in rows),base=sum(a['base'] for a in rows),
           fast=sum(a['fast'] for a in rows),stats=dict(stats),miss=[a for a in rows if not a['same']],
           state_match=[sum(a.get('state_equal',False) for a in rows),sum('state_equal' in a for a in rows)],
           original_success=ok,original_settled=bool(task.check_success()),
           ref_equal=bool(np.array_equal(q,ref[:len(q)]) and np.array_equal(w,world[:len(w)])),
           peak_mib=torch.cuda.max_memory_reserved()/2**20)
    (root/(label+'.json')).write_text(json.dumps(r))
    print(r,flush=True)

if __name__=='__main__':
    assert sys.argv[4]==os.environ['CUDA_VISIBLE_DEVICES']=='5'
    import eeprobe186 as ee
    import torch
    torch.cuda.set_per_process_memory_fraction(2048*2**20/torch.cuda.get_device_properties(0).total_memory,0)
    block=inspect.getsource(ee.run).split('    cp=cProfile.Profile()')[0]
    ctx=dict(vars(ee),test=test)
    exec(compile(block+'    test(task,step,vals,ref,world,n,root,label)\n','<ee-ab>','exec'),ctx)
    ctx['run']()
    os._exit(0)
