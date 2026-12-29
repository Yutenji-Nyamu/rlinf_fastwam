"""Measure the physical substeps at the largest object and wrist movements on admitted commands."""
from pathlib import Path
import os,sys,subprocess,contextlib,traceback
from unittest.mock import patch
import numpy as np
from recoverwide import H,D,pack,load,read,save,digest
CASES=[(0,53),(2,221),(2,154),(0,877),(3,337),(2,41)]
def one(r,summary):
    k=r['key'];t=r['t'];s=r['seed'];cut=r['cut']
    src=D/'candidate'/(k+'.npz');path=D/'candidate'/(k+'-plans.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz';path=src.parent/'plans.npz'
    buf=load(src);a=buf['act'];ee=buf['ee']
    plans=load(path)if len(ee)else {}
    assert digest(a)==r['control']
    row=pack.sim.bank(t)['by_seed'][str(s)]
    make=pack.sim.make;dt=[];world={j:[]for j in {summary['obj_step_at'],summary['tcp_step_at']}}
    def monitor(*args,**kw):
        ep=make(*args,**kw);task=ep.task
        base=task.check_success
        if hasattr(task.scene,'get_timestep'):dt.append(float(task.scene.get_timestep()))
        def record(*args,**kw):
            i=task.take_action_cnt-1
            if i in world and not task.eval_success:
                world[i].append(pack.sim.measure(ep)[1].copy())
            return base(*args,**kw)
        task.check_success=record
        return ep
    with patch.object(pack.sim,'make',monitor):
        actual,rec=pack.replay(t,s,row,ee,a[len(ee):],plans,validate=buf)
    assert rec['ok'] and rec['stable']and rec['error']<1e-5
    events=[]
    for j,v in sorted(world.items()):
        assert len(v)>0
        vals=np.stack([actual['w'][j],*v]);assert np.allclose(vals[-1],actual['w'][j+1],atol=1e-5,rtol=0.)
        d=1000*np.linalg.norm(np.diff(vals,axis=0),axis=2)
        full=1000*np.linalg.norm(vals[-1]-vals[0],axis=1)
        idx=int(full[:-2].argmax())
        samples=vals[np.linspace(0,len(v),6,dtype=int)]
        events.append(dict(at=j,substeps=len(v),seconds=float(dt[0]*len(v))if dt else None,
                           object_index=idx,object_mm=float(full[idx]),tcp_mm=float(full[-2:].max()),
                           max_substep_object_mm=float(d[:,:-2].max()),max_substep_tcp_mm=float(d[:,-2:].max()),
                           object_xyz_mm=(1000*samples[:,idx]).round().astype(int).tolist(),
                           initial_fingers=actual['q'][j,[6,13]].tolist(),final_fingers=actual['q'][j+1,[6,13]].tolist()))
    save(D/'contact'/f'{t}-{s}.json',dict(t=t,seed=s,key=k,cut=cut,n=r['n'],control=r['control'],replay=rec,
            events=events,settle_mm=(1000*(actual['after']-actual['w'][-1])).round().astype(int).tolist()))
def worker(rank,n):
    os.nice(17);pack.init()
    rows=read(D/'frozen.json')['items'];motion=read(D/'motion.json')['new']['items']
    for t,s in CASES[rank::n]:
        if (D/'contact'/f'{t}-{s}.json').exists():continue
        r,= [x for x in rows if x['t']==t and x['seed']==s]
        y,= [x for x in motion if x['t']==t and x['seed']==s]
        with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):one(r,y)
        print(r['key'],flush=True)
def main(n=2):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    (D/'contact').mkdir(exist_ok=True)
    ps=[]
    for i in range(n):
        with (D/f'contact-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),str(i),str(n)],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    items=[read(D/'contact'/f'{t}-{s}.json')for t,s in CASES]
    save(D/'contact.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
