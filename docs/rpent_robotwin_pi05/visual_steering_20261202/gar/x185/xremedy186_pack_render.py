"""One off-schedule camera worker for the CPU-qualified three-episode sidecar.
No training pool edits. Hardware/lease/timeout checked by the parent before launch.
"""
from pathlib import Path
import os,sys,resource,time,hashlib,traceback,subprocess,json,contextlib,fcntl,statistics
import xremedy186_pack as pack
from xremedy186_pack import X,M,G,B,DEST,read,save
log=DEST/'render.log'
hist=G/'handoff182/x186/run/train.jsonl'
idle=os.environ.get('XPACK_IDLE')=='1'
def sample():
    free,used=map(int,subprocess.check_output(['nvidia-smi','-i','6','--query-gpu=memory.free,memory.used',
                               '--format=csv,noheader,nounits'],text=True,timeout=8).strip().split(','))
    if idle:
        return dict(free_mib=free,used_mib=used,step=0,seconds=0,age=0,time=time.time(),idle=True)
    recent=[json.loads(line)for line in hist.read_text().splitlines()[-3:]]
    dt=statistics.median(r['seconds']for r in recent)
    lag=time.time()-hist.stat().st_mtime
    return dict(free_mib=free,used_mib=used,step=recent[-1]['step'],seconds=dt,age=round(lag,2),time=time.time())
def permitted(frames=0):
    r=sample();life=float(os.environ['XPACK_DEADLINE'])-time.time()
    print('progress',frames,r,'left',int(life),file=sys.__stdout__,flush=True)
    with (DEST/'resources.jsonl').open('a')as f:print(json.dumps(dict(frames=frames,**r)),file=f)
    if life<30 or r['age']>150 or r['free_mib']<6500 or r['seconds']>.50 or (DEST/'pause').exists():
        raise RuntimeError('yielding resources')
    return r
class Capture:
    def __init__(self,path):
        self.path=path
        self.intr=self.tape=None
        self.extr=[]
        self.start=time.monotonic()
    def begin(self,task):
        from frames182 import Tape
        from record182 import RENDER
        from robots.robotwin.collection_rendering import configure_collection_cameras
        if not RENDER:RENDER.append(task.renderer)
        cfg=configure_collection_cameras(task.cameras)
        assert cfg['spp']==32 and not task.crazy_random_light
        self.tape=Tape(self.path)
        self.saved=None
        p=DEST/'partial'/self.path.name
        if (p/'incomplete.json').exists():
            from frames182 import Pixels
            self.saved=Pixels(p)
            self.hashes=np.load(p/'views.npy')
        permitted()
    def take(self,task,i):
        from record182 import CAM,camera_frame
        if i and i%30==0:permitted(i)
        copy=self.saved is not None and 0<i<len(self.saved)-1
        view,image=camera_frame(task,task,not copy)
        if copy:
            self.tape.take(blob=self.saved.record(i),hashcode=self.hashes[i].tobytes())
        else:
            if self.saved and i==0 and not np.array_equal(image,self.saved[i]):
                self.saved.close();self.saved=None
            if self.saved and i==len(self.saved)-1:assert np.array_equal(image,self.saved[i])
            self.tape.take(image)
        if not i:self.intr=np.stack([view[k]['intrinsic_cv'] for k in CAM])
        self.extr.append([view[k]['extrinsic_cv']for k in CAM])
        if not idle:time.sleep(.06)
    def finish(self,n):
        from frames182 import Pixels
        io=self.tape.finish()
        checks=np.load(self.path/'views.npy')
        frames=Pixels(self.path)
        try:
            assert n==len(frames)==len(checks)==io['frames']
            for i in range(n):assert hashlib.blake2b(frames[i],digest_size=16).digest()==checks[i].tobytes()
        finally:frames.close()
        return io
def record(r):
    k=r['key'];t,s=r['t'],r['seed']
    a=DEST/'control'/k;d=DEST/'frames'/k
    import xdata as xd
    assert all(xd.digest(a/name)==h for name,h in r['files'].items())
    row=pack.sim.bank(t)['by_seed'][str(s)]
    assert r['params']==row['episode_info'] and r['text']==row['text']
    paths=pack.load(a/'plans.npz');v=pack.load(a/'execution.npz')
    shoot=Capture(d)
    try:
        data,status=pack.replay(t,s,row,v['ee'],v['act'],paths,shoot=shoot,validate=v)
        assert status['ok'] and status['stable'] and status['n']==r['n']
        receipt=shoot.finish(r['n'])
        np.save(d/'q.npy',data['q'])
        np.savez_compressed(d/'execution.npz',**data,ee=v['ee'],act=v['act'],
                            intrinsic=shoot.intr,extrinsic=np.array(shoot.extr))
        for name in ('plans.npz','xlabels.npz'):
            os.link(a/name,d/name) if not (d/name).exists() else None
            assert xd.digest(d/name)==r['files'][name]
        ready=dict(r,**receipt,spp=32,folder=str(d),render_drift=status['error'],
                   elapsed_s=round(time.monotonic()-shoot.start,2))
        save(d/'pass.json',ready)
        print('done',k,ready['elapsed_s'],ready['render_drift'],file=sys.__stdout__,flush=True)
    finally:
        if shoot.tape:shoot.tape.f.close()
        if getattr(shoot,'saved',None):shoot.saved.close()
def worker():
    global np
    m=read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))
    assert m['physical_gpu']==6 and os.environ['CUDA_VISIBLE_DEVICES']=='6' and os.environ['LD_PRELOAD']==m['marker_path']
    import numpy as np
    from size_solver_cache import enable
    from vulkan182 import init_sapien
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft<8192:resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard)if hard>0 else 8192,hard))
    init_sapien(DEST);enable();pack.init(render=True)
    jobs=read(DEST/'control.json')['items']
    for i,r in enumerate(jobs):
        if (DEST/'frames'/r['key']/'pass.json').exists():continue
        if time.time()>float(os.environ['XPACK_DEADLINE'])-210:break
        permitted()
        print('start',r['key'],file=sys.__stdout__,flush=True)
        with open(os.devnull,'w') as null,contextlib.redirect_stdout(null):record(r)
        done=[read(DEST/'frames'/v['key']/'pass.json')for v in jobs if (DEST/'frames'/v['key']/'pass.json').exists()]
        save(DEST/'observed.json',dict(complete=len(done)==len(jobs),independent=True,admitted=False,items=done,
                    starts=sum(len(v['starts'])for v in done),frames=sum(v['frames']for v in done)))
def launch():
    from size_runtime import AP,environment
    deadline=float(sys.argv[1])
    assert 240<deadline-time.time()<=2700
    with (DEST/'worker.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=sample()
        if idle:assert start['used_mib']<512
        print('before',start,flush=True)
        assert (DEST/'control.json').exists() and start['free_mib']>12000 and start['age']<100 and start['seconds']<.47
        env=environment(6)
        env.update(SOLVER_CACHE_VERIFIED=str(M.parents[2]/'solver-cache-verified.json'),XPACK_DEADLINE=str(deadline),XPACK_IDLE=str(int(idle)),
            OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONFAULTHANDLER='1')
        env['PYTHONPATH']+=os.pathsep+str(B/'ops')
        p=subprocess.Popen([AP,'-Bu',str(Path(__file__).resolve()),'worker'],env=env,cwd=B/'rpent',stdin=subprocess.DEVNULL)
        save(DEST/'worker.json',dict(pid=p.pid,deadline=deadline))
        try:rc=p.wait(timeout=max(1.,deadline-time.time()))
        except subprocess.TimeoutExpired:
            p.terminate()
            try:p.wait(timeout=12)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            raise
        print('exit',rc,sample(),flush=True)
        sys.exit(rc)
if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='worker':
        try:os.nice(15);worker();os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:launch()
