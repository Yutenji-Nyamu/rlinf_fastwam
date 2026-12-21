"""Same-seed grouped GAR evaluator. Original physics per budget, shared display, model and exact-hit cache."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import inspect,json,os,subprocess,sys,time

HERE=Path(__file__).resolve().parent

def load(p):
    return json.loads(p.read_bytes())

def save(p,r):
    tmp=p.with_suffix(".pending")
    tmp.write_text(json.dumps(r,sort_keys=True,allow_nan=False))
    tmp.replace(p)

def renderer():
    import start139
    from display141 import paint
    # The original task remains the only physical state. No inverse or forward kinematics
    # is needed to update the display. Copy the actual graphics nodes after render update.
    s=inspect.getsource(start139.wrap_task)
    src='target._update_render))'
    assert s.count(src)==1
    s=s.replace(src,'(target._update_render if display is None else lambda:paint(task,display,times))))')
    scope=dict(vars(start139),paint=paint,borrow=lambda t,d:None)
    exec(compile(s,'display_binding','exec'),scope)
    return scope['wrap_task']

def compare(case, reference):
    import numpy as np
    a=load(case/'result.json')
    b=load(reference/'result.json')
    out=dict(seed=a['seed'],success=a['native_success'],steps=a['steps'],calls=a['calls'])
    out['result']=all(a[x]==b[x] for x in ('seed','native_success','steps','calls','goal'))
    def eq(left,right,k):
        return left[k].dtype==right[k].dtype and np.array_equal(left[k],right[k])
    with np.load(case/'scorer.npz') as x,np.load(reference/'scorer.npz') as y:
        out['physics']=eq(x,y,'step_xyz_tcp_grip_qpos')
    counts=dict.fromkeys(['model_head','wrists','state','actions'],0)
    for f in sorted(case.glob('input-*.npz')):
        other=reference/f.name
        if not other.exists():continue
        with np.load(f) as l,np.load(other) as r:
            for k in counts:counts[k]+=int(eq(l,r,k))
    out['matched']=counts
    out['exact']=out['result'] and out['physics'] and all(c==a['calls'] for c in counts.values())
    return out

def worker(root,card,lane,manifest):
    import resource
    import start139
    from size_runtime import B
    from size_solver_cache import enable_if_verified
    from size_cpu_planner import attach
    from gar_memory135 import live
    from robotwin.envs import vector_env
    scope=load(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert str(card)==os.environ['CUDA_VISIBLE_DEVICES']==str(scope['physical_gpu'])
    assert os.environ['LD_PRELOAD']==scope['marker_path']
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft!=resource.RLIM_INFINITY and soft<8192:
        resource.setrlimit(resource.RLIMIT_NOFILE,(8192 if hard<0 else min(hard,8192),hard))
    state=B/'size-ranking-1207'
    enable_if_verified(state/'solver-cache-verified.json')
    wrap=renderer()
    episodes={}
    for item in manifest['entries']:
        k=item['budget']
        spec=spec_from_file_location('ep141_'+str(k),root/f'k{k}/episode119.py')
        mod=module_from_spec(spec)
        spec.loader.exec_module(mod)
        episodes[k]=mod.Episode
    for index,seeds in enumerate(manifest['lanes'][lane]):
        held={}
        for item in manifest['entries']:
            k=item['budget']
            args=SimpleNamespace(condition='A',checkpoint=manifest['model'],policy_endpoint='http://localhost:'+str(manifest['port']+card),
                 instruction_manifest=B/'public/cabinet-train-origin192-v1.json',
                 screened_reset=(state/'cabinet-screened-reset-verified.json').is_file(),collect_action_images=False,
                 seeds=seeds,output=Path(item['out']))
            active=[]
            begin=time.monotonic()
            for seed in seeds:
                if live(card,'free',8000)<8000:raise RuntimeError('insufficient remaining VRAM')
                record=dict(construction={},observations=[])
                display=held.get(seed)
                with patch.object(vector_env,'class_decorator',wrap(vector_env.class_decorator,record,
                                                            display.task if display else None)):
                    ep=episodes[k](args,seed)
                active.append(ep)
                if not display:held[seed]=ep
            built=time.monotonic()
            with attach(active,min(3,len(active))) as pool,ThreadPoolExecutor(max_workers=len(active)) as threads:
                futures=[threads.submit(ep.run) for ep in active]
                for fut in futures:fut.result()
            finished=time.monotonic()
            for ep in active:
                case=ep.out
                audit=compare(case,Path(item['ref'])/case.name) if item.get('ref') else {}
                save(case/'group141.json',dict(**audit,budget=k,lane=lane,wave=index,
                     build=round(built-begin,4),run=round(finished-built,4),reuse=held[ep.seed] is not ep))
                if held[ep.seed] is not ep:ep.env.offload(clear_cache=False)
            print('group done',index,k,seeds,round(finished-begin,2),flush=True)
        for i,ep in enumerate(held.values()):ep.env.offload(clear_cache=i==len(held)-1)

def plan(root, model, selected, budgets, width, ref, specs=None):
    import gar_matrix119 as a
    q=a.q
    root.mkdir(exist_ok=True,parents=True)
    entries=[]
    for k in budgets:
        spec=a.candidate(model,root,f'group141-k{k}') if specs is None else specs[k]
        dest=root if specs is None else root.parent
        out=dest/'rollouts'/spec['label']/'formal/A'
        out.mkdir(parents=True,exist_ok=False)
        d=root/f'k{k}'
        d.mkdir()
        a.stage(d,k)
        entries.append(dict(budget=k,out=str(out),ref=str(ref[k]) if ref else None))
    # Lane i owns the same seed through all budgets. Cap the number of held displays.
    lanes=[selected[i::8] for i in range(min(len(selected),8))]
    lanes=[[l[j:j+width] for j in range(0,len(l),width)] for l in lanes]
    assert sorted(seed for lane in lanes for wave in lane for seed in wave)==sorted(set(selected))
    assert q.CARDS==(5,6)
    cfg=dict(lanes=lanes,entries=entries,model=str(model),port=63580)
    save(root/'plan.json',cfg)
    return cfg

def execute(root, cfg, ops):
    import gar_matrix119 as a
    import resident141
    from size_runtime import B, AP, environment, setting
    q=a.q
    begin=time.monotonic()
    with ExitStack() as stack:
        servers=[]
        for card in q.CARDS:
            port=cfg['port']+card
            control=root/f'route-{port}.json'
            paths={str(e['budget']):str(Path(e['out'])/f'batches-g{card}.jsonl') for e in cfg['entries']}
            save(control,dict(routes=paths))
            cmd=[sys.executable,str(HERE/'resident141.py'),'runtime',str(ops),str(control),str(card),'policy',
                 '--model-path',cfg['model'],'--rlinf-repo',setting('--pi05-rlinf-repo'),'--port',str(port),
                 '--max-batch','16','--metrics',next(iter(paths.values()))]
            with patch.dict(os.environ,CABINET_BATCH_MODE='fixed16',GAR_BUDGET=str(cfg['entries'][0]['budget'])):
                servers.append(q.start_service(stack,cmd,port,root/f'server-{card}.log'))
        q.wait_services(servers)
        ready=time.monotonic()
        jobs=[]
        for lane in range(len(cfg['lanes'])):
            card=5+lane%2
            env=environment(card)
            env['PYTHONPATH']=str(ops)+':'+env['PYTHONPATH']
            assert int(load(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu'])==card
            log=stack.enter_context((root/f'lane-{lane}.log').open('wb'))
            child=subprocess.Popen([AP,'-Bu',str(HERE/'group141.py'),'worker',str(ops),str(root),str(card),str(lane)],
                                   cwd=B/'rpent',env=env,stdout=log,stderr=log)
            stack.callback(q.stop_process,child)
            jobs.append(child)
        while any(j.poll() is None for j in jobs):
            if any(j.poll() not in (None,0) for j in jobs) or any(p.poll() is not None for _,p,_ in servers):
                raise RuntimeError('See group worker or service logs')
            time.sleep(.25)
        assert all(j.returncode==0 for j in jobs)
        done=time.monotonic()
    reports=[]
    for item in cfg['entries']:
        out=Path(item['out'])
        audits=[load(f) for f in out.glob('seed-*/group141.json')]
        assert len(audits)==sum(len(s) for l in cfg['lanes'] for s in l)
        rows=[json.loads(r) for f in out.glob('batches-g*.jsonl') for r in f.read_bytes().splitlines()]
        if len(audits)==192:
            _,bank=q.cohort('formal',out.parents[1].name)
            totals=[load(f)for f in out.glob('seed-*/result.json')]
            metrics=dict(checkpoint=cfg['model'],n=192,language_protocol=bank['sha256'],
                         success=sum(t['native_success'] for t in totals),callbacks=sum(t['callbacks'] for t in totals),
                         interventions=sum(t['interventions'] for t in totals),agent_errors=sum(t['agent_unavailable'] for t in totals))
            checks=a.audit(out,bank,metrics)
            info=a.audit_guidance(out,bank,item['budget'],checks['calls'])
            metrics.update(info,unassisted_success=metrics['success'])
            save(out/'verified.json',dict(**metrics,**checks))
        reports.append(dict(budget=item['budget'],cases=audits,requests=sum(len(r['requests']) for r in rows),
                     hits=sum(len(r['requests']) for r in rows if r.get('source')=='exact-K3')))
    save(root/'verified.json',dict(load_s=round(ready-begin,2),rollout_s=round(done-ready,2),
                                   total_s=round(time.monotonic()-begin,2),reports=reports))
    if any(not x.get('exact',True) for r in reports for x in r['cases']):raise ValueError('Paired outputs differ')

if __name__=='__main__':
    mode,ops,out,*options=sys.argv[1:]
    sys.path.insert(0,ops)
    root=Path(out)
    if mode=='worker':worker(root,*map(int,options),load(root/'plan.json'))
    else:
        import gar_matrix119 as a
        sel=a.q.B/'size-ranking-1207/cabinet-priority/gar117/guided-selection'
        refs={r['budget']:r for r in load(sel/'candidates.json') if r['step']==44000}
        bank=load(a.q.B/'public/cabinet-train-origin192-v1.json')
        if mode in ('test','check'):
            paths={k:sel/'rollouts'/r['label']/'formal/A' for k,r in refs.items()}
            cfg=plan(root,Path(refs[3]['checkpoint']),[553,61,1258,1176,1008,563,1873,1519],[3,4],1,paths)
            if mode=='test':execute(root,cfg,ops)
            else:print('OK',len(cfg['lanes']),len(cfg['entries']))
        elif mode=='full':
            cfg=plan(root,Path(options[0]).resolve(strict=True),bank['seeds'],range(5),int(options[1]),None)
            execute(root,cfg,ops)
        else:raise ValueError(mode)
