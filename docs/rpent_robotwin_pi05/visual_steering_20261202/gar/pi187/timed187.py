"""True closed-loop fast-executor screen, separate from the official EE results."""
from pathlib import Path
import sys,os,json,subprocess,time,tempfile,hashlib,inspect,traceback
import signal
signal.signal(signal.SIGTERM,signal.SIG_DFL)
d=Path(__file__).resolve().parent.parent/'xlong186/checks187'
l=d.parent
m=l.parent
h=m.parent/'handoff182'
dest=d/'timed187'
source=h/'poolplus186/full/x186'
model=source/'run/step-050000.pt'
read=lambda p:json.loads(p.read_bytes())
rev=read(d/'independent.json')[model.name]['sha256']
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
    assert card==5==read(Path(os.environ['RLINF_OPENDW_GPU_SCOPE_MANIFEST']))['physical_gpu']
    seed=read(source/f'eval/step-050000/scores/core-{t}.json')['rows'][index]['seed']
    name=rt.tasks[t]
    bank=read(rt.D/'tasks'/name/'bank.json')
    row=bank['by_seed'][str(seed)]
    out=dest/str(t)/str(seed)
    if (out/'result.json').is_file():return
    rt._plans=ScenePlans(t,seed)
    client=rt.Tracer(rt.Client(6,rev))
    class Predict:
        def __init__(self,commands,mode):
            self.a=commands;self.mode=mode;self.cost=0.
            self.arms=arms
            assert self.mode=='constant'
        def begin(self,task):
            self.entry=task.take_action_cnt
            self.axes={}
            for side in ('left','right'):
                active=[j.get_name()for j in getattr(task.robot,side+'_entity').get_active_joints()]
                self.axes[side]=[active.index(s)for s in getattr(task.robot,side+'_arm_joints_name')]
                assert len(self.axes[side])==6
            for index,side in enumerate(['left','right']):
                def path(goal,i=index,s=side):
                    begin=time.perf_counter()
                    j=task.take_action_cnt-1-self.entry
                    assert np.max(np.abs(goal-self.a[j,i*8:i*8+7]))<1.e-6
                    size=self.n[j-self.offset,i]
                    q0=getattr(task.robot,s+'_entity').get_qpos()[self.axes[s]].astype(float)
                    dq=self.q[j-self.offset,i*7:i*7+6]-q0
                    t=np.linspace(0.,1.,size)[:,None]
                    k=t*t*(3-2*t)
                    grad=6*t*(1-t)/((size-1)*.004)
                    self.cost+=time.perf_counter()-begin
                    return dict(status='Success',position=q0[None,:]+k*dq,velocity=grad*dq)
                setattr(task.robot,side+'_plan_path',path)
        def take(self,task,j):
            if j%160:return
            toc=time.perf_counter();self.offset=j
            init=np.concatenate([np.r_[getattr(task.robot,s+'_entity').get_qpos()[self.axes[s]],0.]for s in ['left','right']])
            cmd=self.a[j:j+160]
            self.q=ee.convert(self.arms,init,cmd.reshape(-1,2,8),True)
            self.n=np.full((len(cmd),2),64)
            if self.mode!='raw':
                self.q[:,0]+=.02
                self.q[:,7]+=.01
            self.cost+=time.perf_counter()-toc
    def install(task,actions):
        plan=Predict(actions,'constant')
        plan.begin(task)
        plan.take(task,0)
    code=inspect.getsource(rt.execute)
    needle='                    for a in act:'
    assert code.count(needle)==1
    ns=dict(vars(rt),install=install)
    exec(compile(code.replace(needle,'                    install(task,act)\n'+needle).replace("space='ee'","space='timed187'"),'<timed187>','exec'),ns)
    start=time.monotonic();ep=rt.scene(t,seed,row,bank)
    try:ns['execute'](ep,5,None,ep.task,out,row,bank,client,time.monotonic()-start,dict(out=str(dest),revision=rev))
    finally:rt.close(ep)
def panel():
    sys.path.insert(0,str(l))
    import eval185 as ev
    w=ev.w
    dest.mkdir(exist_ok=True)
    def run(t):
        j=0
        while True:
            if not (Path(os.environ['X185_SOCKET'])/'6').is_socket():raise RuntimeError('No live X policy')
            lab=int(subprocess.check_output(['nvidia-smi','-i','5','--query-gpu=memory.used','--format=csv,noheader,nounits']))
            if lab<55296:break
            time.sleep(8)
        cfg=w.environment(5)
        cfg.update(SIM_TWIN_TASK=w.TASKS[t],X185_SOCKET=os.environ['X185_SOCKET'],
            SOLVER_CACHE_VERIFIED=str(m.parents[2]/'solver-cache-verified.json'))
        cfg['PYTHONPATH']+=os.pathsep+str(m/'multi181')
        work=w.launch(True,[w.AP,'-Bu',Path(__file__).resolve(),str(t)],cfg,dest/f'worker{t}.log')
        try:rc=work.wait(timeout=600)
        finally:w.end(work)
        print('trial',t,rc,time.ctime(),flush=True)
        assert rc==0
    run(0)
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(max_workers=2)as pool:list(pool.map(run,[1,2,3,4]))
if __name__=='__main__':
    if len(sys.argv)==1:panel()
    else:
        try:worker(int(sys.argv[1]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
