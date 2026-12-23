"""Reuse completed scene slots to prepare the independent camera dataset during the 45k tail."""
from pathlib import Path
import os,sys,subprocess,time,traceback,resource,json,queue,threading
from concurrent.futures import ThreadPoolExecutor
from capture155 import DST,H,items,read
from switch155 import NOW,G,B,W,sample,write

def shoot(rows):
    from group_capture152 import shoot as one
    import numpy as np,group_capture152 as d
    sys.path.insert(0,str(H.parent/'native141'))
    from size_solver_cache import enable
    enable()
    d.OUT=DST
    held=[];reference=None
    for row in rows:
        held.append(one(row,held[0][1] if held else None))
        f=DST/(row['key']+'.npz')
        with np.load(f)as a:
            frame=a['rgb'][0]
        if reference is None:reference=frame
        elif not np.array_equal(reference,frame):
            f.rename(f.with_suffix('.drift'))
            raise ValueError('initial views differ')
    os._exit(0)

def run():
    import group_capture152 as driver
    a,b=resource.getrlimit(resource.RLIMIT_NOFILE)
    if a<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,b),b))
    DST.mkdir(exist_ok=True)
    cfg=read(NOW/'plan.json')
    assert len(cfg['lanes'])==24 and read(W/'choice.json')['width']==24
    data=items()
    pending=queue.Queue()
    for s in sorted({r['seed']for r in data},key=lambda s:(s!=97,s)):
        rows=[r for r in data if r['seed']==s and not (DST/(r['key']+'.npz')).exists()]
        if rows:pending.put(rows)
    lock=threading.Lock()
    def remaining():
        return [sum(not (Path(e['out'])/f'seed-{s}/group141.json').exists()for s, in l for e in cfg['entries'])for l in cfg['lanes']]
    def worker(i):
        card=5+i%2
        env=driver.environment(card)
        env.update(SIM_TWIN_TASK='put_object_cabinet',NUMBA_NUM_THREADS='1',RAYON_NUM_THREADS='1')
        env['PYTHONPATH']+=':'+str(B/'ops')+':'+str(H.parent/'eval143')
        assert read(Path(env['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']==card
        while not pending.empty():
            if (DST/'pause').exists() or (G/'handoff154/started.json').exists() or (NOW/'verified.json').exists():return
            rem=remaining()
            if max(rem)<4:return
            if rem[i%2::2].count(0)<=i//2:
                time.sleep(7);continue
            with lock:
                if pending.empty():return
                if sample()[card-3][0]>64600:
                    rows=None
                else:rows=pending.get_nowait()
            if rows is None:
                time.sleep(7);continue
            t=time.time();key=rows[0]['key']
            log=DST/(key+'.log')
            with log.open('ab')as f:
                r=subprocess.run([driver.AP,'-Bu',__file__,'shoot',json.dumps(rows)],cwd=B/'rpent',env=env,stdout=f,stderr=subprocess.STDOUT)
            print(time.strftime('%T'),i,card,key,r.returncode,round(time.time()-t,2),len(list(DST.glob('*.npz'))),flush=True)
            if r.returncode:
                print(log.read_text()[-750:],flush=True)
                return
    print(time.strftime('%T'),'collect',pending.qsize(),remaining(),flush=True)
    with ThreadPoolExecutor(12)as pool:list(pool.map(worker,range(12)))
    write(DST/'collected.json',dict(time=time.time(),count=len(list(DST.glob('*.npz')))))
if __name__=='__main__':
    if sys.argv[1]=='shoot':
        try:shoot(json.loads(sys.argv[2]))
        except BaseException:traceback.print_exc();os._exit(1)
    if sys.argv[1]=='start':run()
