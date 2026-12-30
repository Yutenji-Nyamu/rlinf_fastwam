"""Counterfactual RT2 replay. Same observation, EE command, gripper and success logic. No GPU."""
from pathlib import Path
import sys,os,json,time,contextlib,traceback,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'recover187'))
from cohort187 import *
from plans187 import load,check
import numpy as np
OUT=D/'timing_ablation'
def alter(a,mode):
    b=dict(a)
    for k,pose in a.items():
        if not k.endswith('_position')or len(pose)<2:continue
        vk=k[:-8]+'velocity'
        if mode=='tip':
            for key in [k,vk]:b[key]=a[key][-1:].copy()
        if mode=='linear':
            # Keep the same per-arm timing, original first/last q, velocity commands.
            b[k]=np.linspace(pose[0],pose[-1],len(pose),dtype=pose.dtype)
        if mode=='no_velocity':b[vk]=np.zeros_like(a[vk])
    return b
def run(src):
    import xremedy186_pack as pk
    pk.init()
    actual=read(src/'result.json')
    assert actual['policy']=='x'and actual['state']=='official'
    t,s=actual['t'],actual['seed']
    row=pk.sim.bank(t)['by_seed'][str(s)]
    plans=load(src/'plans.npz');status=check(plans)
    with np.load(src/'executed.npz')as z:commands,states,world=[z[k]for k in ('commands','states','world')]
    assert len(commands)==status['commands']==actual['steps']
    info={}
    for mode in ['exact','tip','linear','no_velocity']:
        start=time.monotonic()
        got,result=pk.replay(t,s,row,commands,np.empty((0,14)),alter(plans,mode),strict=False)
        n=result['n']+1
        delta=np.abs(got['w'][:,:-2]-world[:n]).reshape(n,-1).max(1)
        err=max(float(np.max(np.abs(a-b)))for a,b in [(got['q'],states[:n,:14]),(got['robot'],states[:n,14:]),(got['w'][:,:-2],world[:n])])
        if mode=='exact':
            assert n==len(commands)+1 and result['ok']==actual['success']and result['stable']==actual['stable']and err<1e-5
        diff=np.flatnonzero(delta>1e-4)
        info[mode]=dict(ok=result['ok'],stable=result['stable'],steps=n-1,max_state_error=err,
                  world_max=float(delta.max()),first_world_difference=int(diff[0])if len(diff)else None,elapsed=round(time.monotonic()-start,3))
    save(OUT/(src.name+'.json'),dict(t=t,seed=s,results=info,**status))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:
            with open(os.devnull,'w')as o,contextlib.redirect_stdout(o):run(Path(sys.argv[1]))
            os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    from cpu import AP,cfg
    import concurrent.futures as cf
    paths=[p.parent for p in sorted((H/'astra187/v2/live').glob('*-x/result.json'))if (p.parent/'plans.npz').exists()and not (OUT/(p.parent.name+'.json')).exists()]
    print('verify',len(paths))
    def work(src):
        ret=subprocess.run([AP,'-Bu',str(Path(__file__).resolve()),str(src)],env=dict(cfg,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=B/'rpent',stdin=subprocess.DEVNULL)
        print(src.name,ret.returncode)
        return ret.returncode
    with cf.ThreadPoolExecutor(max_workers=6)as pool:assert not sum(list(pool.map(work,paths)))
