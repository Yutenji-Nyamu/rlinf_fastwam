"""True closed-loop fast-executor screen, separate from the official EE results."""
from pathlib import Path
import sys,os,json,subprocess,time,tempfile,hashlib,inspect,traceback
import signal
signal.signal(signal.SIGTERM,signal.SIG_DFL)
d=Path(__file__).resolve().parent
l=d.parent
m=l.parent
h=m.parent/'handoff182'
dest=d/'live_fast'
source=h/'poolplus186/full/x186'
model=source/'run/step-050000.pt'
read=lambda p:json.loads(p.read_bytes())
rev=read(d/'independent.json')[model.name]['sha256']
def pilot():
    sys.path.insert(0,str(l))
    import eval185 as ev
    w=ev.w
    w.idle()
    dest.mkdir(exist_ok=True)
    with model.open('rb')as fh:assert hashlib.file_digest(fh,'sha256').hexdigest()==rev
    with tempfile.TemporaryDirectory(prefix='fast187-')as sock:
        os.environ['X185_SOCKET']=sock
        procs=[]
        try:
            tic=time.monotonic()
            for c in w.CARDS:
                procs.append(ev.parallel(model,rev,None,c,'infer185.py',dest/f'service{c}.log'))
            while not all((Path(sock)/str(c)).is_socket()for c in w.CARDS):
                if any(p.poll()is not None for p in procs)or time.monotonic()-tic>240:raise RuntimeError('service')
                time.sleep(1)
            work=[]
            for t in range(5):
                c=5+t%2
                cfg=w.environment(c)
                cfg.update(SIM_TWIN_TASK=w.TASKS[t],X185_SOCKET=sock,
                           SOLVER_CACHE_VERIFIED=str(m.parents[2]/'solver-cache-verified.json'))
                cfg['PYTHONPATH']+=os.pathsep+str(m/'multi181')
                work.append(w.launch(True,[w.AP,'-Bu',Path(__file__).resolve(),str(t)],cfg,dest/f'worker{t}.log'))
                procs.append(work[-1])
            rc=[p.wait(timeout=400)for p in work]
            print('fast closed loop',rc,time.monotonic()-tic,flush=True)
            assert rc==[0]*5
        finally:
            for p in reversed(procs):w.end(p)
def worker(t,index=0,extra=False):
    sys.path[:0]=[str(l/'evalext'),str(m/'five182')]
    import evalworker as rt
    from memo186 import ScenePlans
    from size_solver_cache import enable
    enable()
    sys.path[:0]=[str(m/'x186'),str(m/'baseline183'),str(h/'x186/eesmooth186')]
    import eesmooth186 as ee
    import numpy as np
    arms=ee.arm183.load(h/'x185/kinematics.npz')
    card=int(os.environ['CUDA_VISIBLE_DEVICES'])
    assert card==(5 if extra else 5+t%2)==read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']
    seed=read(source/f'eval/step-050000/scores/core-{t}.json')['rows'][index]['seed']
    name=rt.tasks[t]
    bank=read(rt.D/'tasks'/name/'bank.json')
    row=bank['by_seed'][str(seed)]
    out=(d/'fast_panel'if extra else dest)/str(t)/str(seed)
    rt._plans=ScenePlans(t,seed)
    client=rt.Tracer(rt.Client(card,rev))
    chunks=[]
    def convert(init,act):
        q=ee.convert(arms,init,act.reshape(-1,2,8),True)
        q[:,[6,13]]=act[:,[7,15]]
        assert np.isfinite(q).all()
        chunks.append(q.copy())
        return q
    code=inspect.getsource(rt.execute)
    needle="for a in act:\n                        task.take_action(np.array(a,dtype=np.float64),action_type='ee')"
    assert code.count(needle)==1
    code=code.replace(needle,"for a,q in zip(act,convert(tracks[-1][0][:14],act)):\n                        task.take_action(q.copy(),action_type='qpos')").replace("space='ee'","space='fast187'")
    ns=dict(vars(rt),convert=convert)
    exec(compile(code,'<fast187>','exec'),ns)
    start=time.monotonic();ep=rt.scene(t,seed,row,bank)
    try:
        ns['execute'](ep,5,None,ep.task,out,row,bank,client,time.monotonic()-start,dict(out=str(dest),revision=rev))
        if chunks:np.savez_compressed(out/'fast_q_plans.npz',**{'chunk'+str(i):q for i,q in enumerate(chunks)})
    finally:rt.close(ep)
if __name__=='__main__':
    if len(sys.argv)==1:pilot()
    else:
        try:
            if len(sys.argv)==3:
                t,j=map(int,sys.argv[1:])
                assert 0<=t<5 and 1<=j<48
                worker(t,j,True)
            else:worker(int(sys.argv[1]))
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
