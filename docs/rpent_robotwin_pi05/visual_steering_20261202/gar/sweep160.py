"""Keep the native cameras for one seed, release each completed task, start the GPU runtime only once per lane."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,time,json,resource,hashlib,subprocess,collections,traceback
from switch155 import G,M,B,read,write
D=M/'dense158'
H=G/'handoff160'
def compile_scene(file):
    import inspect
    # Reuse the deployment's state, camera and post-settle checks verbatim.
    env=dict(vars(file))
    scene=inspect.getsource(file.scene)
    assert scene.count('held.append(env)')==1
    scene=scene.replace('held.append(env)','first_env=env if task is first else first_env')
    # As in group141, keep only the original display; close every other environment.
    scene+="\n        if task is not first:env.offload(clear_cache=False)\n    if first is not None:first_env.offload(clear_cache=True)\n"
    exec(compile(scene,'native160:'+file.__name__,'exec'),env)
    return env['scene']
def plan(lanes,dry=False):
    rows=read(D/'manifest159.json')
    assert len(rows)==390
    by=collections.defaultdict(list)
    for r in rows:
        if dry or not (D/r['key']/'pass.json').is_file():
            by[(r['seed'],r['style']=='recovery')].append(r)
    workers=[[]for _ in range(lanes)]
    cost=[0]*lanes
    def weight(rs):return sum(r['n']for r in rs)+120
    for group in sorted(by.values(),key=weight,reverse=True):
        i=cost.index(min(cost))
        workers[i].append([r['key']for r in group]);cost[i]+=weight(group)
    ids=[v for batches in workers for batch in batches for v in batch]
    assert len(ids)==len(set(ids))==sum(map(len,by.values()))
    return dict(workers=workers,load=cost,lanes=lanes,groups=len(by),episodes=len(ids),ticks=sum(cost)-120*len(by))
def shoot(i):
    import dense158,capture159,gc
    groups=read(H/'active-shoot.json')['workers'][i]
    card=5+i%2
    assert str(card)==os.environ['CUDA_VISIBLE_DEVICES']
    assert read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
    by={r['key']:r for r in read(D/'manifest159.json')}
    scenes=[compile_scene(dense158),compile_scene(capture159)]
    for ids in groups:
        if (D/'pause').exists():break
        rows=[by[k]for k in ids if not (D/k/'pass.json').exists()]
        if not rows:continue
        assert len({r['seed']for r in rows})==1
        assert len({r['style']=='recovery'for r in rows})==1
        print('warm lane',i,'seed',rows[0]['seed'],'time',time.time(),'n',len(rows),flush=True)
        scenes[int(rows[0]['style']=='recovery')](rows)
        gc.collect()
        print('closed',i,time.time(),flush=True)
def lane(i):
    import capture152 as c
    card=5+i%2
    e=c.environment(card)
    e.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1')
    e['PYTHONPATH']+=':'+str(B/'ops')+':'+str(G/'eval143')
    assert read(Path(e['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
    with (H/('camera-%02d.log'%i)).open('ab')as log:
        return subprocess.run([c.AP,'-Bu',__file__,'shoot',str(i)],cwd=B/'rpent',env=e,stdout=log,stderr=subprocess.STDOUT).returncode
def run():
    import shutil
    from run152 import JOBS
    from handoff158 import idle
    assert read(JOBS/'gar154-one/retention118.json')['latest']==80000
    assert read(G.parents[1]/'queue.json')['stage']=='gar152_eval154'
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard)if hard>0 else 8192,hard))
    start=time.time()
    for lanes in (8,4):
        p=plan(lanes)
        if p['episodes']==0 or (D/'pause').exists():break
        assert shutil.disk_usage(D).free>p['ticks']*691200+28*2**30
        idle()
        write(H/'active-shoot.json',p)
        print('camera plan',lanes,p['episodes'],p['groups'],p['load'],flush=True)
        with ThreadPoolExecutor(lanes)as pool:codes=list(pool.map(lane,[i for i,x in enumerate(p['workers'])if x]))
        end=plan(lanes)
        write(H/f'shoot-{lanes}.json',dict(codes=codes,elapsed=time.time()-start,episodes=p['episodes']-end['episodes'],remain=end['episodes']))
        print('camera progress',lanes,codes,end['episodes'],flush=True)
        if end['episodes']==p['episodes']:break
    idle()
    # The original dense158 and recovery159 rerun anything missing and verify the complete set.
if __name__=='__main__':
    if sys.argv[1]=='shoot':
        try:shoot(int(sys.argv[2]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    elif sys.argv[1]=='run':run()
    elif sys.argv[1]=='check':
        import dense158,capture159
        for f in [dense158,capture159]:compile_scene(f)
        a=plan(8,True)
        assert a['episodes']==390 and a['ticks']==105852
        write(H/'lane-plan.json',a)
        print('native',a['episodes'],a['ticks'],a['groups'],a['load'],flush=True)
