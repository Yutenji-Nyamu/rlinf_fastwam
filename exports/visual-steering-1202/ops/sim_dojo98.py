"""Paired CPU test of installed RoboDojo motor + score paths. No graphics.
Commands are recordings. Joint readback is interpolated as in sim_motor88.
Object poses at both ends of an action chunk are recorded; replay both halves
against these two snapshots to measure the CPU path, never to infer success.
"""
import hashlib, inspect, json, multiprocessing as mp, os, statistics, sys, time
from pathlib import Path

MODES=('reference','motor','jaws','shape-motor','motor_static','motor_jaws')


def prepare(route,k):
    import torch, numpy as np
    import sim_dojo95 as score
    import sim_motor88 as motor
    from sim_template80 import bind, score_settings
    torch.set_num_threads(1)
    s=score.s
    pools=s.runtime(Path.home()/'deployment-20261204/bottle-terminal-fp32-56',score.DR)
    score.setup()
    from bottle_geometry import static_box_reader
    runtime=motor.implementation(route=='DG')
    regular=motor.observations(route,k,False)
    stress=motor.observations(route,k,True)
    root=motor.S/'accel67'/route/str(k)/'case/worker'
    meta=s.read(root/'reset-audit.json')
    ids=meta['layout_ids']
    with np.load(root/'observations.npz') as data:
        ends=[data[f'{t}_poses'] for t in (0,50)]
    for a in s.samples(motor.S,pools,score.DR):
        if (a['route']==route and a['ids']==ids and a['t']==0
            and np.array_equal(ends[0],a['x'])):
            lm=score.load_layout(a,pools)
            break
    else:raise ValueError('missing input snapshots')
    assert meta['mode']==('train' if route=='DG' else 'eval')
    assert np.all(np.isfinite(ends))
    install_state={}
    def install(env,robot,sig,check):
        mode=install_state['mode']
        mgr=s.Manager(len(ids))
        parser=mgr.func_parser
        env.reward_manager=mgr
        env.success=[True]*len(ids)
        parser.env=env
        parser.layout_manager=lm
        parser.robot_manager=robot
        def missing(q):
            raise AssertionError('Home pose unavailable for short tape')
        parser.all_robot_back_to_origin=missing
        task=object.__new__(s.Task)
        task.reward_manager=mgr
        task.run_reward()
        task.get_score()
        variant,static=score_settings('jaws' if mode=='motor_jaws' else mode,route=='DG')
        box=static_box_reader(lm) if static else lm.get_instance_bbox_vertices
        parser.is_A_on_B_bottom=lambda q:s.baseline(parser,q,s.project,box)
        rows=[]
        bind(mgr,variant,box,s.project,rows)
        initial=mgr.step
        def step(*args,**kwargs):
            lm.x=ends[int(len(rows)>=25)]
            return initial(*args,**kwargs)
        mgr.step=step
        def finish():
            status=score.Eval.is_episode_end(env)
            if check:
                record=[rows[-1][1:],mgr.get_score(),env.end_flag,env.success,status]
                sig.update(repr(record).encode())
            return status
        env.is_episode_end=finish
        install_state['rows']=rows

    # Install the same reward dispatch in the existing recorded control harness.
    src=inspect.getsource(motor.rollout)
    stub='env.reward_manager=NS(step=lambda **kw:None)\n    env.is_episode_end=lambda:None'
    assert src.count(stub)==1
    scope=dict(vars(motor),install=install)
    exec(compile(src.replace(stub,'install(env,m,sig,check)'),'<combined_cpu>','exec'),scope)
    def run(mode,check=False,sparse=False):
        install_state['mode']=mode
        state='motor' if mode in ('motor','shape-motor','motor_static','motor_jaws') else 'reference'
        r=scope['rollout'](runtime,stress if sparse else regular,state,check=check,stress=sparse)
        rows=install_state['rows']
        assert len(rows)==50
        r['reward_step_s']=sum(x[0]for x in rows)
        return r
    return run


def worker(pipe,rank):
    os.sched_setaffinity(0,{40+rank})
    assert os.nice(0)==19 and not os.environ['CUDA_VISIBLE_DEVICES']
    try:
        while True:
            cmd=pipe.recv()
            if cmd=='stop':return
            if cmd in ('DG','DE'):
                run=prepare(cmd,rank)
                evidence=[run(m,True) for m in MODES]
                assert all(z['digest']==evidence[0]['digest']for z in evidence)
                edge=[run(m,True,True) for m in ('reference','shape-motor','motor_static','motor_jaws')]
                assert all(z['digest']==edge[0]['digest']for z in edge)
                pipe.send(dict(digest=evidence[0]['digest'],stress_digest=edge[0]['digest'],stress_values=edge[0]['values'],setters=evidence[0]['setters'],
                               values=evidence[0]['values']))
            else:
                r=run(cmd)
                pipe.send([r['seconds'],r['reward_step_s']])
    finally:
        pipe.close()


def main(out):
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.nice(0)==19
    assert os.sched_getaffinity(0)==set(range(40,44))
    out.mkdir()
    result={}
    ctx=mp.get_context('spawn')
    pipes=[]
    jobs=[]
    try:
        for k in range(4):
            a,b=ctx.Pipe()
            p=ctx.Process(target=worker,args=(b,k))
            p.start()
            b.close()
            jobs.append(p)
            pipes.append(a)
        for route,n in (('DG',4),('DE',2)):
            def collect(mode):
                for p in pipes[:n]:p.send(mode)
                return [p.recv()for p in pipes[:n]]
            evidence=collect(route)
            print(route,'readiness',evidence[0])
            trials=[]
            candidates=('shape-motor','motor_static','motor_jaws') if len(sys.argv)>2 else MODES
            for mode in (candidates+candidates[::-1])*(4 if len(sys.argv)>2 else 2):
                t=time.perf_counter()
                samples=collect(mode)
                wall=time.perf_counter()-t
                trials.append(dict(mode=mode,wall=wall,workers=samples))
            medians={m:statistics.median(t['wall']for t in trials if t['mode']==m) for m in candidates}
            result[route]=dict(workers=n,lanes=n*(8 if route=='DE' else 16),audit=evidence,
                       per_chunk_seconds=medians,trials=trials)
            print(route,medians)
            (out/'results.json').write_text(json.dumps(result,indent=2))
    finally:
        for p in pipes:
            try:p.send('stop')
            except OSError:pass
        for p in jobs:p.join(30)
        assert all(p.exitcode==0 for p in jobs)


if __name__=='__main__':
    main(Path(sys.argv[1]))
