"""No test-scene planner or path input. Replay original X commands via the RT2 EE execution interface."""
import sys,os
from pathlib import Path
from duration187 import *
sys.path[:0]=[str(M/'baseline183'),str(H/'x186/eesmooth186')]
import eesmooth186 as ee
dest=D/'blend187'
def predict_features(actions):
    a=actions.reshape(-1,2,8).astype(float)
    delta=a-np.concatenate((a[:1],a[:-1]),axis=0)
    dist=np.linalg.norm(delta[:,:,:3],axis=-1)
    quat=a[:,:,3:7]
    rot=2*np.arccos(np.clip(abs((quat*np.concatenate((quat[:1],quat[:-1]),axis=0)).sum(axis=2)),0,1))
    return np.concatenate(((np.arange(len(a))==0)[:,None,None]*np.ones((1,2,1)),
            (80*dist)[:,:,None],(15*rot)[:,:,None],15*delta[:,:,:3],a[:,:,:3]*.2,
            np.tile(np.array([.1,0])[None,:,None],(len(a),1,1))),axis=-1)
class Predict:
    def __init__(self,commands,mode):
        self.a=commands;self.mode=mode;self.cost=0.
        self.arms=ee.arm183.load(H/'x185/kinematics.npz')
        with np.load(dest/'train.npz') as z:self.db=cKDTree(z['x']);self.targets=z['y']
    def begin(self,task):
        for index,side in enumerate(['left','right']):
            def path(goal,i=index,s=side):
                begin=time.perf_counter()
                j=task.take_action_cnt-1
                np.testing.assert_allclose(goal,self.a[j,i*8:i*8+7],rtol=0,atol=1e-6)
                size=self.n[j-self.offset,i]
                q0=getattr(task.robot,s+'_entity').get_qpos()[:6].astype(float)
                key=s[0]+str(j+1)+'_'
                if key+'position' not in self.real:return dict(status=self.real[key+'status'].item())
                native=self.real[key+'position']
                current=self.q[j-self.offset,i*7:i*7+6].copy()
                delta=current-native[-1]
                self.err.append([np.linalg.norm(native[0]-q0),np.linalg.norm(delta)])
                if self.mode=='start':q0=native[0]
                if self.mode=='ends':current=native[-1]
                if self.mode=='shape':
                    return dict(status='Success',position=native+delta[None,:],velocity=self.real[key+'velocity'])
                dq=current-q0
                t=np.linspace(0.,1.,size)[:,None]
                k=t*t*(3-2*t)
                grad=6*t*(1-t)/((size-1)*.004)
                self.cost+=time.perf_counter()-begin
                return dict(status='Success',position=q0[None,:]+k*dq,velocity=grad*dq)
            setattr(task.robot,side+'_plan_path',path)
    def take(self,task,j):
        if j%160:return
        toc=time.perf_counter();self.offset=j
        init=np.concatenate([np.r_[getattr(task.robot,s+'_entity').get_qpos()[:6],0.]for s in ['left','right']])
        cmd=self.a[j:j+160]
        self.q=ee.convert(self.arms,init,cmd.reshape(-1,2,8),True)
        if self.mode=='constant':
            self.n=np.full((len(cmd),2),64)
        else:
            off=max(0,j-1)
            x=predict_features(self.a[off:j+len(cmd)])[j-off:]
            self.n=np.rint(np.median(self.targets[self.db.query(x,k=17)[1]],axis=-1)).astype(int).clip(2,500)
        self.q[:,0]+=.02; self.q[:,7]+=.01
        self.cost+=time.perf_counter()-toc
def trial(src,mode):
    import xremedy186_pack as pk
    pk.init()
    t,s=map(int,src.name.split('-')[:2])
    row=pk.sim.bank(t)['by_seed'][str(s)]
    with np.load(src/'executed.npz')as z:a=z['commands']
    tic=time.perf_counter()
    obj=Predict(a,mode);obj.real=load(src/'plans.npz');obj.err=[]
    _,res=pk.replay(t,s,row,a,np.empty((0,14)),{},shoot=obj,strict=False)
    save(dest/(src.name+'-'+mode+'.json'),dict(success=bool(res['ok']),stable=bool(res['stable']),steps=int(res['n']),total=time.perf_counter()-tic,compute=obj.cost,err=np.percentile(obj.err,[10,50,90],axis=0).tolist(),max_motion=float(np.max(abs(_['w']-_['w'][0])))))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:
            with open(os.devnull,'w')as o,contextlib.redirect_stdout(o):trial(Path(sys.argv[1]),sys.argv[2])
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    dest.mkdir(exist_ok=True)
    root=H/'astra187/v2/live'
    train=read(RESULT/'times.json')['train']
    assert not set(train)&set(SCENES)
    if not (dest/'train.npz').exists() and (D/'path187/train.npz').exists():
        (dest/'train.npz').write_bytes((D/'path187/train.npz').read_bytes())
    if not (dest/'train.npz').exists():
        db=[data(load(root/s/'plans.npz'))for s in train]
        np.savez(dest/'train.npz',x=np.concatenate([d[0]for d in db]),y=np.concatenate([d[1]for d in db]))
    from cpu import AP,cfg
    import concurrent.futures as cf
    def work(job):
        name,mode=job
        if (dest/(name+'-'+mode+'.json')).is_file():return 0
        return subprocess.call([AP,'-Bu',str(Path(__file__).resolve()),str(root/name),mode],env=dict(cfg,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',stdin=subprocess.DEVNULL)
    assert work((SCENES[0],'ends'))==0
    with cf.ThreadPoolExecutor(max_workers=5)as pool:print('path test',list(pool.map(work,[(k,n)for n in ('start','ends','shape')for k in SCENES[:3]])))
