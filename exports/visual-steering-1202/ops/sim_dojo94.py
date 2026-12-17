"""CPU-only shadow of bottle-template RewardManager on archived frame sequences.

Neither Kit nor the training loop is imported. Compare manager state across
consecutive saved snapshots. Each rollout keeps its own stage history.
"""
import hashlib, json, os, sys, time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import sim_score80 as s
from sim_template80 import bind


def sample_batches(root, pools, repo):
    items=iter(s.samples(root,pools,repo))
    for f in sorted(root.glob('accel6*/*/*/case/worker/observations.npz')):
        worker=f.parent
        if not (worker/'measurement.json').exists():continue
        rec=s.read(worker/'measurement.json')
        if rec['route'] not in ('DE','DG'):continue
        with np.load(f) as obs:
            if not {'0_poses','50_poses'} <= set(obs.files):continue
            a,b=next(items),next(items)
            seq=[]
            for t,d in [(0,a),(50,b)]:
                assert np.array_equal(d['x'],obs[f'{t}_poses'])
                assert d['ids']==a['ids'] and d['route']==rec['route']
                states=obs[f'{t}_states']
                assert states.shape==(len(d['ids']),14)
                seq.append((d['x'],states,list(range(len(d['ids'])))))
            yield a,seq
    assert next(items,None) is None


def timelines(root,pools,repo):
    items=iter(s.moving(root,pools,repo))
    for f in sorted(root.glob('accel6*/*/*/case/worker/input600.npz')):
        worker=f.parent
        counts=s.read(worker/'progress.json')['counts']
        first=None
        seq=[]
        for t in range(0,700,50):
            path=worker/f'input{t}.npz'
            if not path.is_file():continue
            active=[k for k in range(4) if t<int(counts[k+4])]
            if not active:continue
            data=next(items)
            assert data['t']==t
            if first is None:
                assert active==list(range(4))
                first=data
            assert data['ids']==[first['ids'][i] for i in active]
            x=first['x'].copy()
            x[active]=data['x']
            with np.load(path) as obs:
                states=obs['state'][4:8]
                assert states.shape==(4,14)
            seq.append((x,states,active))
        if seq:yield first,seq
    assert next(items,None) is None


def cached_polygon():
    # byte-identical pose and oriented bounds only. Discarded with the manager.
    @lru_cache(128)
    def project(p,b):
        return s.project(origin_pose=np.frombuffer(p,dtype=float),
                         origin_bbox_points=np.frombuffer(b,dtype=float).reshape(-1,3))
    def get(origin_pose,origin_bbox_points):
        return project(origin_pose.tobytes(),origin_bbox_points.tobytes())
    get.cache_info=project.cache_info
    return get


def replay(initial,seq,variant,home,trace):
    layout=s.Layout(initial)
    n=len(initial['ids'])
    mgr=s.Manager(n)
    parser=mgr.func_parser
    parser.layout_manager=layout
    parser._check_env_success=lambda j:True
    parser.all_robot_back_to_origin=lambda q:float(home)
    parser.robot_manager=SimpleNamespace(
        robot_list=[SimpleNamespace(type='target',gripper_scale=(0.,1.),index=i) for i in (6,13)],
        get_end_effector_real_val=lambda robot,env_idx_list:{i:states[i,robot.index] for i in env_idx_list})
    task=object.__new__(s.Task)
    task.reward_manager=mgr
    task.run_reward()
    task.get_score()
    assert len(mgr.score_list[0])==4
    box=layout.get_instance_bbox_vertices
    if variant!='native':
        parser.is_A_on_B_bottom=lambda q:s.baseline(parser,q,s.project,box)
    if variant=="cached":mgr.step=s.prior(mgr)
    rows=[]
    if variant=="group":mgr.step=s.short_step(mgr,s.project,box,True,False)
    project=cached_polygon() if variant=="memo" else s.project
    bind(mgr,"shape" if variant=="memo" else variant,box,project,rows)
    full=0.
    steps=0
    for x,states,active in seq:
        layout.x=x
        tic=time.perf_counter()
        mgr.step(env_idx_list=active)
        rewards=mgr.get_reward(final_check=False)
        score=mgr.get_score(rewards)
        full+=time.perf_counter()-tic
        steps+=len(active)
        if trace is not None:
            trace.append([active,list(rows[-1][1]),list(rows[-1][2]),list(rewards),list(score)])
    info=project.cache_info() if variant=='memo' else None
    return len(rows),steps,layout.calls,sum(v[0] for v in rows),full,(info.hits, info.misses) if info else (0,0)


def bench(out):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    formal=Path.home()/'deployment-20261204/bottle-terminal-fp32-56'
    native=Path(s.read(formal/'plan.json')['native_repo'])
    pools=s.runtime(formal,native)
    root=out.parents[1]
    groups={k:[] for k in ['DG','DE','rollout']}
    for a,seq in sample_batches(root,pools,native):
        groups[a['route']].append((a,seq))
    groups['rollout']=list(timelines(root,pools,native))
    result={}
    for k,batches in groups.items():
        assert batches
        print(k,len(batches))
        row=dict(workers=len(batches),lanes=sum(len(a['ids'])for a,_ in batches),
                 trajectory_lengths=sorted({len(b)for a,b in batches}),seconds={},reads={},with_reward_and_score={})
        result[k]=row
        ref=None
        for v in ('native','reference','cached','group','shape','memo'):
            trace=[]
            rows=[replay(a,b,v,h,trace) for h in (True,False) for a,b in batches]
            row['reads'][v]=sum(x[2] for x in rows)
            if v=="memo":row.update(memo_hits=sum(x[5][0]for x in rows),memo_misses=sum(x[5][1]for x in rows))
            assert ref is None or ref==trace,v
            if ref is None:
                ref=trace
                row.update(hash=hashlib.sha256(repr(trace).encode()).hexdigest(),
                           calls=len(trace),lane_checks=sum(x[1]for x in rows),
                           positive_stage_snapshots=sum(z[2][j]>0 for z in trace for j in z[0]),
                           positive_reward_snapshots=sum(z[3][j]>0 for z in trace for j in z[0]),
                           max_stage=max(max(z[2]) for z in trace))
        variants=['reference','cached','group','shape','memo']
        # Alternate the order within each batch to limit drift from host load.
        for turn in range(6):
            measurements={v:[] for v in variants}
            for i,(a,b) in enumerate(batches):
                for h in (True,False):
                    order=variants if (i+turn+int(h))%2==0 else variants[::-1]
                    for v in order:measurements[v].append(replay(a,b,v,h,None))
            for v,rows in measurements.items():
                row['seconds'].setdefault(v,[]).append(sum(x[3]for x in rows))
                row['with_reward_and_score'].setdefault(v,[]).append(sum(x[4]for x in rows))
        print(row)
    (out/'results.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    d=Path(sys.argv[1])
    d.mkdir()
    bench(d)
