"""Isolate a necessary condition on native clean scan_object scenes. Only the official expert can admit a seed."""
from world182 import *
import fcntl,contextlib,traceback
from screen181 import choose,snap
from size_official_cohort import digest
BANK=D/'tasks'/tasks[4]
HERE=A/'scan-text-v2'
def objects_only(rows):
    a=[k for k in rows if k[0] in ('024_scanner','112_tea-box')]
    assert len(a)==2
    return a
def collect(n):
    from sim_cpu79 import prepare_physics
    prepare_physics();init()
    from robotwin.envs.utils.create_actor import UnStableError
    tr=read(BANK/'training.json')
    seeds=[r['seed']for r in tr]
    seeds+=list(range(max(seeds)+1,max(seeds)+n-49))
    HERE.mkdir(exist_ok=True)
    for index,seed in enumerate(seeds):
        fn=HERE/f'{seed}.json'
        if fn.exists():continue
        t=time.monotonic()
        with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):
            try:ep=make(4,seed,tr[0]['params'])
            except UnStableError:continue
            try:
                task=ep.task
                info=task.get_info()
                selected=choose(tasks[4],seed,tr,info)
                layout=snap(task)
                row=dict(seed=seed,info=info,objects=objects_only(layout),layout=digest(layout),match=selected is not None,seconds=time.monotonic()-t)
            finally:close(ep)
        write(fn,row)
        if not index%64:print(index,seed,row["match"],round(row['seconds'],4),flush=True)
def compare():
    from collections import Counter
    counts=Counter()
    for f in HERE.glob('*.json'):
        r=read(f);path=BANK/'screen'/f.name
        if not path.is_file():continue
        got=read(path);flag=got['status'];counts[flag]+=1
        if flag=='passed':
            assert got['episode_info']==r['info'] and r['match']
            for x,y in zip(objects_only(got['layout']),r['objects']):
                assert x[0]==y[0]and np.allclose(x[1:],y[1:],atol=.002,rtol=0),(f,x,y)
                if x!=y:counts["object_float_diff"]+=1
            if digest(got['layout'])!=r['layout']:counts["includes_robots_and_cameras_diff"]+=1
        if flag=='no_matching_training_sentence':assert not r['match'],f
        if flag=='expert_failed':assert r['match'],f
    print(dict(counts),flush=True)
    return counts
def apply_wave():
    counts=compare()
    assert counts["passed"]>=40 and counts["no_matching_training_sentence"]>=20
    stage=read(A/'current.json')
    if stage.get("task")!=tasks[4] or "wave" not in stage or (BANK/'bank.json').exists():return
    wave=BANK/stage['wave']
    assert (D/'pause').exists() and read(D/'current.json')['phase']=='paused'
    # Skip only unclaimed items assigned to this pass. The ordered expert bank
    # consumes exactly the same status as the in-lane language test.
    planned=read(wave/'jobs.json')
    tr=read(BANK/'training.json')
    candidates=[]
    for index,seed in enumerate(planned):
        p=HERE/f'{seed}.json'
        if not p.is_file():continue
        proof=read(p)
        if proof["match"]:continue
        assert proof['seed']==seed and choose(tasks[4],seed,tr,proof['info']) is None
        candidates.append((index,proof))
    result=[]
    with (wave/'next').open("r+")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        head=int(f.read())
        if (wave/'stop').exists():return
        for index,r in candidates:
            if index<head:continue
            p=BANK/'screen'/f"{r['seed']}.json"
            if p.exists():continue
            write(p,dict(seed=r['seed'],status="no_matching_training_sentence",seconds=r["seconds"],
                   excluded_before_planning=True,physical_init="cpu",layout_digest=r["layout"]))
            result.append(r['seed'])
    if result:print('excluded',len(result),'seeds',min(result),max(result),flush=True)
if __name__=='__main__':
    try:
        if sys.argv[1]=='collect':collect(int(sys.argv[2]))
        if sys.argv[1]=='wave':apply_wave()
        else:compare()
        os._exit(0)
    except BaseException:traceback.print_exc();os._exit(1)
