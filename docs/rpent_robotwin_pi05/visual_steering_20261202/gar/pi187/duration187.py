"""Predict timing from successive EE targets only. Paths are still solver paths; not a speed claim."""
import sys
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'ms187'))
from knots187 import *
from scipy.spatial import cKDTree
RESULT=D/'duration187'
def data(a):
    indices=[];values=[];y=[]
    for side in 'lr':
        prev=None
        for i in range(1,check(a)['commands']+1):
            k=side+str(i)+'_'
            req=a[k+'request']
            if prev is None:prev=req
            diff=req[:3]-prev[:3]
            angle=2*np.arccos(np.clip(abs(req[3:]@prev[3:]),0,1))
            prev=req
            if k+'position' not in a:continue
            p=a[k+'position']
            if len(p)<2:continue
            values.append([min(i,2)==1,80*np.linalg.norm(diff),angle*15,*list(diff*15),*list(req[:3]*.2),.1*(side=='l')])
            indices.append(k);y.append(len(p))
    return np.array(values,dtype=float),np.array(y),indices
def prep():
    root=H/'astra187/v2/live'
    logs={v.parent.name:data(load(v.parent/'plans.npz')) for v in sorted(root.glob('*-x/result.json'))
            if (v.parent/'plans.npz').exists() and v.parent.name not in SCENES}
    assert logs
    db,targets=[np.concatenate([v[j] for v in logs.values()])for j in (0,1)]
    tree=cKDTree(db)
    print('training',len(logs),len(targets),flush=True)
    info={'train':list(logs),'n':len(targets),'held_out':{}}
    for k in SCENES:
        fs,y,names=data(load(root/k/'plans.npz'))
        tic=time.perf_counter()
        pred=np.rint(np.median(targets[tree.query(fs,k=17)[1]],axis=1)).astype(int)
        sec=time.perf_counter()-tic
        info['held_out'][k]=dict(n=len(y),times=dict(zip(names,pred.tolist())),
            sums=[int(abs(y-64).sum()),int(abs(y-pred).sum())],seconds=sec)
    save(RESULT/'times.json',info)
def validate(src):
    import xremedy186_pack as pk
    pk.init()
    orig=read(src/'result.json');t=orig['t'];s=orig['seed']
    row=pk.sim.bank(t)['by_seed'][str(s)]
    a=load(src/'plans.npz')
    table=read(RESULT/'times.json')['held_out'][src.name]['times']
    changed=dict(a)
    for k,size in table.items():
        p=a[k+'position'];v=a[k+'velocity']
        at=np.unique(np.rint(np.linspace(0,len(p)-1,8)).astype(int))
        val=CubicSpline(at,np.concatenate((p,v),axis=1)[at])(np.linspace(0,len(p)-1,size)).astype(p.dtype)
        changed[k+'position']=val[:,:6].copy()
        changed[k+'velocity']=val[:,6:].copy()
    with np.load(src/'executed.npz')as z:actions=z['commands']
    got,res=pk.replay(t,s,row,actions,np.empty((0,14)),changed,strict=False)
    save(RESULT/(src.name+'.json'),dict(success=bool(res['ok']),stable=bool(res['stable']),steps=int(res['n'])))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:
            with open(os.devnull,'w') as o,contextlib.redirect_stdout(o):validate(Path(sys.argv[1]))
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    RESULT.mkdir(exist_ok=True)
    prep()
    from cpu import AP,cfg
    import concurrent.futures as cf
    def worker(name):
        return subprocess.call([AP,'-Bu',str(Path(__file__).resolve()),str(H/'astra187/v2/live'/name)],env=dict(cfg,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',stdin=subprocess.DEVNULL)
    with cf.ThreadPoolExecutor(max_workers=5)as pool:print('cpu replay',list(pool.map(worker,SCENES)))
