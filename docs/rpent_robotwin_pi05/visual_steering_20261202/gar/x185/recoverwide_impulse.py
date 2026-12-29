"""CPU RT2 physics check for contiguous substep object translations under X and prior 185 interventions."""
from pathlib import Path
import os,sys,subprocess,contextlib,traceback
from unittest.mock import patch
import numpy as np
from recoverwide import H,D,pack,load,read,save,digest
def rows():
    return [*read(D/'frozen.json')['items'],*read(H/'recovery185/pi185-candidate.json')['items']]
def one(r):
    from world182 import objects
    k=r['key'];t=r['t'];s=r['seed'];cut=r['cut'];n=r['n']
    old=k.startswith('repair185')
    src=Path(r['folder'])/'execution.npz' if old else D/'candidate'/(k+'.npz')
    path=D/'candidate'/(k+'-plans.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz';path=src.parent/'plans.npz'
    buf=load(src);a=buf['act'];ee=buf.get('ee',[])
    plans=load(path)if len(ee)else {}
    assert digest(a)==r['control']
    row=pack.sim.bank(t)['by_seed'][str(s)]
    names=objects[t] if t else ('object',)
    make=pack.sim.make;dt=[];xyz=[];index=[]
    def monitor(*args,**kw):
        ep=make(*args,**kw);task=ep.task
        tracked=[getattr(task,name)for name in names]
        base=task.check_success
        dt.append(float(task.scene.get_timestep()))
        def record(*args,**kw):
            i=task.take_action_cnt-1
            if i>=cut and not task.eval_success:
                index.append(i)
                xyz.append([obj.get_pose().p.copy() for obj in tracked])
            return base(*args,**kw)
        task.check_success=record
        return ep
    with patch.object(pack.sim,'make',monitor):
        actual,rec=pack.replay(t,s,row,ee,a[len(ee):],plans,validate=buf)
    assert rec['ok'] and rec['stable'] and rec['error']<1e-5
    ix=np.array(index);ends=np.flatnonzero(np.diff(np.r_[ix,n]))
    assert np.array_equal(ix[ends],np.arange(cut,n)),(k,len(ix),ix[ends][:20],cut,n)
    w=actual['w'][:,0:len(names)]
    pos=np.concatenate([w[cut:cut+1],np.array(xyz)],axis=0)
    err=float(np.max(np.abs(pos[ends+1]-w[cut+1:n+1])))
    assert err<1e-5,(k,err)
    delta=1000*np.linalg.norm(np.diff(pos,axis=0),axis=2)
    m,oid=np.unravel_index(delta.argmax(),delta.shape)
    sl=slice(max(m-4,0),min(len(pos),m+6));j=int(ix[m])
    save(D/'impulse'/(k+'.json'),dict(t=t,seed=s,key=k,cut=cut,n=n,control=r['control'],old=old,replay=rec,
         timestep=dt[0],steps=len(ix),max_endpoint_error=err,at=j,physical_index=int(m),
         object=names[oid],peak_mm=float(delta[m,oid]),p99_mm=float(np.quantile(delta,.99)),
         over10=int((delta>10).sum()),over20=int((delta>20).sum()),over30=int((delta>30).sum()),
         mm=np.round(1000*pos[sl,oid],2).tolist(),index=ix[sl].tolist(),xyz_delta_mm=(1000*(pos[m+1,oid]-pos[m,oid])).tolist(),
         width=a[j,[6,13]].tolist(),z_end_mm=float(1000*pos[-1,oid,2]),z_start_mm=float(1000*pos[0,oid,2])))
def worker(rank,n):
    os.nice(16);pack.init()
    order=sorted(rows(),key=lambda r:(0 if (r['t'],r['seed']) in [(0,53),(2,221)] else 1 if r['t']in(0,2)else 2,r['seed']))
    for r in order[rank::n]:
        if (D/'impulse'/(r['key']+'.json')).exists():continue
        with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):one(r)
        print(r['key'],flush=True)
def main(n=14):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    (D/'impulse').mkdir(exist_ok=True)
    ps=[]
    for i in range(n):
        with (D/f'impulse-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),str(i),str(n)],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    items=[read(D/'impulse'/(r['key']+'.json'))for r in rows()]
    save(D/'impulse.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1:
        try:worker(*map(int,sys.argv[1:]));os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main()
