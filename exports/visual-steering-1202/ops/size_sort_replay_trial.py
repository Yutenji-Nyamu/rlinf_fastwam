"""Paired full-episode sorting replay with true cameras, real actions and all physics ticks."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

from size_runtime import AP,B,EVALUATION,OUT,environment
from size_official_cohort import read,save
from size_training_cohort192 import BANK

ROOT=OUT/'checks/sorting-simulator-layout-v1'
SRC=EVALUATION/'base-train-origin192-v1/formal/A'
CASES=[(4,False),(6,False),(4,True),(6,True)]

def replay(episode):
    import numpy as np
    from size_eval_episode import points
    src=SRC/f'seed-{episode.seed}'
    state=hashlib.sha256();rgb=hashlib.sha256();act=hashlib.sha256()
    start=time.monotonic();steps=0
    def observation():
        obs,_=episode.observe()
        for key in ('head','left_wrist','right_wrist'):
            rgb.update(obs['views'][key]['rgb'].tobytes())
    for f in sorted(src.glob('input-*.npz')):
        observation()
        with np.load(f,allow_pickle=False) as raw:actions=raw['actions']
        for a in actions:
            episode.task.take_action(a.astype(np.float64),action_type='qpos')
            steps+=1;act.update(a.tobytes())
            robot=episode.env._robot_state(episode.sub)
            for v in (robot['qpos_target14'],robot['left_tcp_pose'],robot['right_tcp_pose'],points(episode.task)):
                state.update(np.asarray(v).tobytes())
            state.update(bytes([bool(episode.task.eval_success)]))
            if episode.task.eval_success or steps>=episode.limit:break
        if episode.task.eval_success or steps>=episode.limit:break
    observation()
    return dict(seed=episode.seed,steps=steps,success=bool(episode.task.eval_success),state=state.hexdigest(),
                actions=act.hexdigest(),rgb=rgb.hexdigest(),seconds=time.monotonic()-start)

def worker(folder,idx,scalar,seeds,cpu_workers=0):
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    desired=8192 if hard==resource.RLIM_INFINITY else min(8192,hard)
    if soft<desired:resource.setrlimit(resource.RLIMIT_NOFILE,(desired,hard))
    from size_eval_episode import Episode,Pi05VLAClient
    from size_solver_cache import enable_if_verified
    from size_sorted_score import enable,signature
    enable_if_verified(B/'size-ranking-1207/solver-cache-verified.json')
    Pi05VLAClient.validate_contract=lambda self:None
    args=SimpleNamespace(output=folder,condition='A',instruction_manifest=BANK,policy_endpoint='http://127.0.0.1:1',
                         screened_reset=True,checkpoint=read(SRC/f'seed-{seeds[0]}/initial.json')['checkpoint'])
    eps=[];start=time.monotonic()
    for seed in seeds:
        ep=Episode(args,seed);eps.append(ep)
        if scalar:enable(ep.task)
    pool_cpu=None
    if cpu_workers:
        from size_cpu_planner import attach
        pool_cpu=attach(eps,cpu_workers)
    built=time.monotonic()
    with ThreadPoolExecutor(len(eps)) as pool:rows=list(pool.map(replay,eps))
    elapsed=time.monotonic()-start
    planner_stats={}
    if pool_cpu is not None:
        pool_cpu.shutdown()
        from size_cpu_planner import STATS,WORKERS
        planner_stats={**STATS,"cpu_workers":len(WORKERS)}
        if STATS["calls"]==0 or STATS["fallbacks"]:raise RuntimeError(planner_stats)
    for ep in eps:ep.env.offload(clear_cache=True)
    save(folder/f'lane-{idx}.json',dict(episodes=rows,planner_stats=planner_stats,setup_seconds=built-start,seconds=elapsed,
         rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,signature=signature(eps[0].task)))
    os._exit(0)

def wave(card,lanes,scalar,seeds,label,cpu_workers=0):
    folder=ROOT/label;folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();processes=[];peak=0
    try:
        for i in range(lanes):
            cmd=[AP,'-Bu',__file__,'worker',str(folder),str(i),str(int(scalar)),*map(str,seeds[i::lanes])]
            if cpu_workers:cmd.extend(['--cpu-workers',str(cpu_workers)])
            with (folder/f'worker-{i}.log').open('wb') as log:
                processes.append(subprocess.Popen(cmd,cwd=B/'rpent',env=environment(card),stdout=log,stderr=subprocess.STDOUT))
        while any(pr.poll() is None for pr in processes):
            if any(pr.poll() not in (0,None) for pr in processes):raise RuntimeError('replay worker failed '+label)
            peak=max(peak,int(subprocess.check_output(['nvidia-smi','-i',str(card),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)))
            if time.monotonic()-start>1500:raise TimeoutError(label)
            time.sleep(2)
        if any(pr.returncode for pr in processes):raise RuntimeError('replay failed '+label)
    finally:
        for pr in processes:
            if pr.poll() is None:pr.terminate()
        for pr in processes:
            try:pr.wait(15)
            except subprocess.TimeoutExpired:pr.kill();pr.wait()
    workers=[read(folder/f'lane-{i}.json') for i in range(lanes)]
    rows={str(r['seed']):r for w in workers for r in w['episodes']}
    result=dict(card=card,lanes=lanes,scalar=scalar,seconds=time.monotonic()-start,peak_mib=peak,
                rss_sum_mib=sum(w['rss_mib'] for w in workers),episodes=rows,signature=workers[0]['signature'])
    save(folder/'result.json',result)
    return result

def run():
    seeds=read(BANK)['seeds'][:48]
    results=[]
    # Identical seed lists on opposite cards. Swap the process counts on the second pass.
    for group in (((5,4,False),(6,6,False)),((5,6,True),(6,4,True))):
        with ThreadPoolExecutor(2) as pool:
            fs=[pool.submit(wave,card,lanes,score,seeds,f'g{card}-p{lanes}-s{int(score)}') for card,lanes,score in group]
            results.extend(f.result() for f in fs)
    ref=results[0];compact=[];same=True
    for run in results:
        mismatches={}
        for key,baseline in ref['episodes'].items():
            row=run['episodes'][key];old=read(SRC/f'seed-{key}/result.json')
            diff=[n for n in ('steps','success','state','actions','rgb') if row[n]!=baseline[n]]
            if (row['steps'],row['success'])!=(old['steps'],old['native_success']):diff.append('production')
            if diff:mismatches[key]=diff
        same &= not mismatches
        compact.append({**{k:v for k,v in run.items() if k!='episodes'},'mismatches':mismatches,'n':len(seeds)})
    report=dict(cases=compact,exact=same,seeds=seeds,production_policy_resident=False)
    save(B/'public/size-sort-full-replay.json',report)
    return report

if __name__=='__main__':
    if sys.argv[1:2]==['worker']:
        argv=sys.argv[5:];cpu_workers=0
        if '--cpu-workers' in argv:
            cpu_workers=int(argv[-1]);argv=argv[:-2]
        worker(Path(sys.argv[2]),int(sys.argv[3]),bool(int(sys.argv[4])),list(map(int,argv)),cpu_workers)
    else:run()
