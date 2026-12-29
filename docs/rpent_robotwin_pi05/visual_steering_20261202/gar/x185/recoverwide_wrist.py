"""Track both wrist camera rigid links at each substep throughout each accepted control suffix."""
from pathlib import Path
import os,sys,subprocess,contextlib,traceback
from unittest.mock import patch
import numpy as np
from recoverwide import H,D,pack,load,read,save,digest
def one(r):
    k=r['key'];t=r['t'];s=r['seed'];cut=r['cut'];n=r['n']
    old=k.startswith('repair185');folder=D/'alternative' if k.endswith('smooth')else D
    src=Path(r['folder'])/'execution.npz' if old else folder/'candidate'/(k+'.npz')
    path=folder/'candidate'/(k+'-plans.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz';path=src.parent/'plans.npz'
    buf=load(src);a=buf['act'];ee=buf.get('ee',[])
    plans=load(path)if len(ee)else {}
    assert digest(a)==r['control']
    row=pack.sim.bank(t)['by_seed'][str(s)]
    make=pack.sim.make;steps=[];times=[]
    def monitor(*args,**kw):
        ep=make(*args,**kw);task=ep.task;robot=task.robot
        links={x.name:x for e in (robot.left_entity,robot.right_entity)for x in e.get_links()}
        left,right=[links[x+'_camera']for x in ('left','right')]
        previous=task.check_success
        def measure(*args,**kw):
            if not task.eval_success and task.take_action_cnt-1>=cut-1:
                times.append(task.take_action_cnt-1)
                steps.append((left.get_pose().p.copy(),right.get_pose().p.copy()))
            return previous(*args,**kw)
        task.check_success=measure
        return ep
    with patch.object(pack.sim,'make',monitor):
        actual,rec=pack.replay(t,s,row,ee,a[len(ee):],plans,validate=buf)
    assert rec['ok'] and rec['stable'] and rec['error']<1e-5
    ids=np.array(times);start=np.searchsorted(ids,cut);assert start>0 and ids[start-1]==cut-1
    xyz=np.array(steps)
    d=1000*np.linalg.norm(np.diff(xyz[start-1:],axis=0),axis=2)
    i,side=map(int,np.unravel_index(d.argmax(),d.shape));j=int(ids[start+i])
    expected=read(folder/'audit/impulse'/(k+'.json'))if k.endswith('smooth')else read(D/'impulse'/(k+'.json'))
    assert len(d)==expected['steps']
    save(D/'wrist'/(k+'.json'),dict(t=t,seed=s,key=k,cut=cut,n=n,control=r['control'],old=old,replay=rec,
         steps=len(d),at=j,physical_index=i,side=side,peak_mm=float(d[i,side]),
         over10=int((d>10).sum()),over5=int((d>5).sum()),opening=a[j,[6,13]].tolist(),
         pre_mm=(1000*xyz[start+i-1,side]).tolist(),post_mm=(1000*xyz[start+i,side]).tolist()))
def worker(rank,n,cases):
    from recoverwide_impulse import rows
    os.nice(8);pack.init()
    jobs={x['key']:x for x in rows()+read(D/'alternative/frozen.json')['items']}
    for k in cases[rank::n]:
        if (D/'wrist'/(k+'.json')).exists():continue
        r=jobs[k]
        with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):one(r)
        print(r['key'],flush=True)
def main(cases):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    if not cases:
        from recoverwide_impulse import rows
        cases=[r['key'] for r in sorted(rows()+read(D/'alternative/frozen.json')['items'],key=lambda v:(v['seed']!=53,v['seed'],v['t']))]
    assert cases and all(k.startswith(('xrecover186-','repair185-')) and '/'not in k for k in cases)
    (D/'wrist').mkdir(exist_ok=True)
    n=min(13,len(cases))
    ps=[]
    for i in range(n):
        with (D/f'wrist-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),'worker',str(i),str(n),*cases],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    items=[read(src) for src in sorted((D/'wrist').glob('*.json'))]
    save(D/'wrist.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        try:worker(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:]);os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main(sys.argv[1:])
