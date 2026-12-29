"""Opt-in recovery-185 camera replay for the coordinated GPU5+6 handoff only.
Use the exact plan substeps in native branches and the exact saved joints in CPU branches.
"""
from pathlib import Path
import os,sys,fcntl,subprocess,time,traceback,resource,hashlib,contextlib,shutil,json
import xremedy186_pack as pack
from xremedy186_pack import M,G,B,X,read,save
from semantic186 import H,digest
D=H/'recoverwide'
def complete(row):return (D/'frames'/row['key']/'pass.json').is_file()
def record(r):
    import numpy as np
    import xremedy186_pack_render as cap
    from record182 import camera_frame,CAM
    cap.np=np
    class Recorder(cap.Capture):
        def begin(self,task):
            from frames182 import Tape
            from record182 import RENDER
            from robots.robotwin.collection_rendering import configure_collection_cameras
            if not RENDER:RENDER.append(task.renderer)
            cfg=configure_collection_cameras(task.cameras)
            assert cfg['spp']==32 and not task.crazy_random_light
            self.tape=Tape(self.path)
        def take(self,task,i):
            view,image=camera_frame(task,task,True)
            self.tape.take(image)
            if not i:self.intr=np.stack([view[k]['intrinsic_cv'] for k in CAM])
            self.extr.append([view[k]['extrinsic_cv']for k in CAM])
            if i%60==0:print(r['key'],i,r['n'],time.time(),file=sys.__stdout__,flush=True)
    src=D/'candidate'
    k=r['key'];t,s=r['t'],r['seed'];deadline=r['n']
    row=pack.sim.bank(t)['by_seed'][str(s)]
    assert r['params']==row['episode_info']and r['text']==row['text']
    ref=pack.load(src/(k+'.npz'));u=ref['ee'];cmd=ref['act'];a=ref['suffix']
    assert digest(cmd)==r['control'] and digest(cmd[r['cut']:])==r['suffix']
    assert len(cmd)==deadline and len(u)+len(a)==deadline
    plans=src/(k+'-plans.npz')
    p=pack.load(plans)if len(u)else {}
    dest=D/'frames'/k
    recorder=Recorder(dest)
    try:
        actual,status=pack.replay(t,s,row,u,a,p,shoot=recorder,validate=ref)
        assert status['ok']and status['stable']and status['n']==deadline
        receipt=recorder.finish(deadline)
        np.save(dest/'q.npy',actual['q'])
        np.savez_compressed(dest/'execution.npz',**actual,ee=u,act=cmd,suffix=a,
                  intrinsic=recorder.intr,extrinsic=np.stack(recorder.extr))
        if len(u)and not (dest/'plans.npz').exists():os.link(plans,dest/'plans.npz')
        ready=dict(r,**receipt,spp=32,folder=str(dest),drift=status['error'],elapsed_s=round(time.monotonic()-recorder.start,2))
        save(dest/'pass.json',ready)
        print('done',k,r['n'],ready['elapsed_s'],status['error'],file=sys.__stdout__,flush=True)
    finally:
        if recorder.tape:recorder.tape.f.close()
def worker(wave):
    from size_solver_cache import enable
    from vulkan182 import init_sapien
    conf=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert conf['physical_gpu']in (5,6) and int(os.environ['CUDA_VISIBLE_DEVICES'])==conf['physical_gpu']
    assert os.environ['LD_PRELOAD']==conf['marker_path']
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard)if hard>0 else 8192,hard))
    init_sapien(wave);enable();pack.init(render=True)
    while not (D/'hold').exists() and not (wave/'stop').exists():
        r=None;end=False
        with (wave/'claimed').open('a+')as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            f.seek(0);claimed=set(f.read().splitlines())
            data=read(D/'frozen.json')if (D/'frozen.json').exists()else read(D/'qualified.json')
            end=(D/'frozen.json').exists()and data['episodes']==len(data['items'])
            todo=[s for s in data['items']if s['key']not in claimed and not complete(s)]
            if todo:
                r=max(todo,key=lambda z:z['n'])
                print(r['key'],file=f,flush=True)
        if r is None:
            if end:return
            if time.time()-wave.stat().st_ctime>800:return
            time.sleep(2);continue
        try:
            with open(os.devnull,'w')as log,contextlib.redirect_stdout(log):record(r)
        except Exception:
            print('error',r['key'],flush=True);traceback.print_exc()
def usage():
    rs=subprocess.check_output(['nvidia-smi','-i','5,6','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    gpu=[list(map(int,line.split(',')))for line in rs.splitlines()]
    free=float(next(x for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')).split()[1])/2**20
    return dict(gpu=gpu,ram=round(free,2),data=round(shutil.disk_usage(D).free/2**30,2),time=time.time())
def readylist():
    src=D/'frozen.json'
    return read(src if src.exists()else D/'qualified.json')['items']
def check():
    rows=readylist();done=[]
    for row in rows:
        if not complete(row):continue
        rec=read(D/'frames'/row['key']/'pass.json')
        assert rec['control']==row['control']and rec['frames']==rec['n']==row['n']and rec['drift']<1e-5
        done.append(rec)
    ready=bool((D/'frozen.json').exists()and len(rows)==len(done))
    result=dict(episodes=len(done),starts=sum(len(r['starts'])for r in done),frames=sum(r['n']for r in done),complete=ready)
    path=D/('pool.json'if ready else 'partial.json')
    save(path,dict(items=done,independent=True,**result))
    if ready:save(D/'done.json',dict(**result,time=time.time()))
    return result
def run(n):
    from size_runtime import AP,environment
    assert 1<=n<=24
    with (D/'cameras.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=usage();print('begin',start,flush=True)
        assert [g[0]for g in start['gpu']]==[5,6] and max(g[1]for g in start['gpu'])<512
        assert (D/'frozen.json').exists()or(D/'qualified.json').exists()
        for attempt in range(3):
            pending=[r for r in readylist()if not complete(r)]
            if not pending:break
            assert not(D/'hold').exists()
            wave=D/('cameras-'+str(time.time_ns()));wave.mkdir()
            save(D/'wave.json',dict(wave=wave.name,started=time.time()))
            ps=[]
            try:
                for i in range(min(n,len(pending))):
                    card=5+i%2;cfg=environment(card)
                    cfg.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONFAULTHANDLER='1',
                               SOLVER_CACHE_VERIFIED=str(M.parents[2]/'solver-cache-verified.json'))
                    cfg['PYTHONPATH']+=os.pathsep+str(B/'ops')
                    with (wave/f'{i}.log').open('ab')as stream:
                        pr=subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),'worker',str(wave)],env=cfg,cwd=B/'rpent',
                                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream)
                    ps.append(pr);(wave/f'{i}.pid').write_text(str(pr.pid));time.sleep(.65)
                while any(p.poll() is None for p in ps):
                    progress=dict(check(),**usage(),alive=sum(p.poll()is None for p in ps))
                    save(D/'current.json',progress)
                    with (wave/'resources.jsonl').open('a')as log:print(json.dumps(progress),file=log)
                    if progress['ram']<64 or progress['data']<20 or max(g[1]for g in progress['gpu'])>79700:
                        (wave/'stop').touch()
                    for i,p in enumerate(ps):
                        if p.poll()is None and time.time()-(wave/f'{i}.log').stat().st_mtime>900:p.terminate()
                    time.sleep(5)
                print('wave',attempt,[p.returncode for p in ps],check(),flush=True)
                if (wave/'stop').exists()or (D/'hold').exists():break
            finally:
                for p in ps:
                    if p.poll()is None:
                        p.terminate()
                        try:p.wait(10)
                        except subprocess.TimeoutExpired:p.kill();p.wait()
        print('end',usage(),check(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':
        try:worker(Path(sys.argv[2]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    elif sys.argv[1]=='record':run(int(sys.argv[2]))
    elif sys.argv[1]=='check':print(check())
