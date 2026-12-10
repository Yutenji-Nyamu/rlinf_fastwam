"""Compare the official first hit with action and chunk boundaries on the same stored policy plans."""
import hashlib
import random
import resource
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from size_runtime import B, OUT, AP, EVALUATION, environment
from size_official_cohort import read, save
from size_training_cohort192 import BANK

SOURCE=EVALUATION/'base-train-origin192-v1/formal/A'
ROOT=OUT/'checks/sort-score-frequency-26'
def choose():
    outcomes=sorted((read(p) for p in SOURCE.glob('seed-*/result.json')),key=lambda r:r['seed'])
    hits=[r for r in outcomes if r['native_success']]
    rng=random.Random(261210)
    import numpy as np
    sample=rng.sample(hits,12)
    ordinary=[r['seed'] for r in sample]
    def margin(r):
        with np.load(SOURCE/f"seed-{r['seed']}"/'scorer.npz') as f:
            xy=f['step_xyz_tcp_grip_qpos'][-1,1:10].reshape(3,3)[:,:2]
        dx,dy=np.diff(xy,axis=0).T
        return min(min(dx),min(.13-dx),min(.03-np.abs(dy)))
    edge=sorted((r for r in hits if r['seed'] not in ordinary),key=margin)[:4]
    sample+=edge+rng.sample([r for r in outcomes if not r['native_success']],4)
    return [r['seed'] for r in sample],dict(random_success=ordinary,boundary_success=[r['seed'] for r in edge],n=len(outcomes),hits=len(hits),mid_chunk=sum(r['steps']%50!=0 for r in hits),
                 median_distance_to_next_boundary=statistics.median((-r['steps'])%50 for r in hits))
def record(ep,dense):
    import numpy as np
    from size_sorted_score import scalar_success
    from size_eval_episode import points
    task=ep.task;step=0;ticks=0;time_checked=0;first=None;step_tail=None
    def observe():
        nonlocal ticks,time_checked,first,step_tail
        ticks+=1
        start=time.perf_counter_ns()
        value=scalar_success(task) if dense else False
        time_checked+=time.perf_counter_ns()-start
        if first is None and value:first=[step,ticks]
        step_tail=value
        return False
    task.check_success=observe
    cadence={str(n):None for n in (1,5,10,50)}
    snaps=hashlib.sha256()
    source=SOURCE/f'seed-{ep.seed}'
    for f in sorted(source.glob('input-*.npz')):
        ep.observe()
        with np.load(f) as batch:actions=batch['actions']
        for a in actions:
            step+=1;step_tail=None
            task.take_action(a.astype('float64'),action_type='qpos')
            if dense:
                for n in (1,5,10,50):
                    if step%n==0 and step_tail and cadence[str(n)] is None:cadence[str(n)]=step
            elif step%50==0 and scalar_success(task) and cadence['50'] is None:cadence['50']=step
        st=ep.env._robot_state(ep.sub)
        for x in (st['qpos_target14'],points(task)):snaps.update(np.asarray(x).tobytes())
    r=read(source/'result.json')
    return dict(seed=ep.seed,native_steps=r['steps'],native_success=r['native_success'],steps=step,ticks=ticks,
                predicate_thread_seconds=time_checked/1e9,first=first,endpoint=cadence,states=snaps.hexdigest())
def work(label,seeds):
    from size_eval_episode import Episode,Pi05VLAClient
    from size_solver_cache import enable_if_verified
    from size_cpu_planner import attach
    enable_if_verified(B/'size-ranking-1207/solver-cache-verified.json')
    Pi05VLAClient.validate_contract=lambda self:None
    dest=ROOT/label;dest.mkdir(parents=True,exist_ok=True)
    args=SimpleNamespace(output=dest,condition='A',instruction_manifest=BANK,policy_endpoint='http://127.0.0.1:1',screened_reset=True,
                         checkpoint=read(SOURCE/f'seed-{seeds[0]}/initial.json')['checkpoint'])
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard) if hard>0 else 8192,hard))
    start=time.monotonic()
    episodes=[Episode(args,s) for s in seeds]
    pool=attach(episodes,3)
    with ThreadPoolExecutor(len(seeds)) as ex:
        rows=list(ex.map(lambda ep:record(ep,label.startswith('dense')),episodes))
    pool.shutdown()
    for ep in episodes:ep.env.offload(clear_cache=True)
    save(dest/'rows.json',dict(seconds=time.monotonic()-start,rows=rows))
def wave(subset,label,cards):
    processes=[]
    for dense,card in ((True,cards[0]),(False,cards[1])):
        tag=('dense' if dense else 'chunk')+str(label)
        with (ROOT/(tag+'.log')).open('wb') as log:
            proc=subprocess.Popen([AP,'-Bu',__file__,'worker',tag,*map(str,subset)],cwd=B/'rpent',env=environment(card),stdout=log,stderr=subprocess.STDOUT)
        processes.append((proc,tag))
    for proc,tag in processes:
        if proc.wait()!=0:raise RuntimeError(tag)
    a,b=(read(ROOT/tag/'rows.json') for _,tag in processes)
    for x,y in zip(a['rows'],b['rows'],strict=True):
        assert (x['seed'],x['states'],x['endpoint']['50'])==(y['seed'],y['states'],y['endpoint']['50'])
        assert bool(x['first'])==x['native_success'] and (not x['first'] or x['first'][0]==x['native_steps'])
    return dict(dense_seconds=a['seconds'],sparse_seconds=b['seconds'],rows=a['rows'],
                       timer_overhead_seconds=sum(r['predicate_thread_seconds'] for r in b['rows']))

def run():
    seeds,totals=choose()
    ROOT.mkdir(exist_ok=True,parents=True)
    waves=[wave(subset,i,(5+i,6-i)) for i,subset in enumerate((seeds[::2],seeds[1::2]))]
    save(B/'public/size-sort-score-frequency.json',dict(cohort=totals,waves=waves))

def finish_boundary_sample():
    path=B/'public/size-sort-score-frequency.json'
    result=read(path)
    if 'boundary_success' in result['cohort']:return
    _,totals=choose()
    previous={r['seed'] for w in result['waves'] for r in w['rows']}
    additions=[s for s in totals['boundary_success'] if s not in previous]
    if additions:result['waves'].append(wave(additions,'edge',(5,6)))
    result['cohort']=totals
    save(path,result)
if __name__=='__main__':
    if len(sys.argv)>1:work(sys.argv[2],list(map(int,sys.argv[3:])))
    else:run()
