"""Direct scene.step observation at physical peak. Contacts, XYZ pre/post, TCP and qpos."""
from pathlib import Path
import os,sys,subprocess,contextlib,traceback
from unittest.mock import patch
import numpy as np
from recoverwide import H,D,pack,load,read,save,digest
def one(r):
    k=r['key'];t=r['t'];s=r['seed'];cut=r['cut'];n=r['n']
    obj=read(D/'impulse'/(k+'.json'));at=obj['at'];name=obj['object']
    old=k.startswith('repair185')
    src=Path(r['folder'])/'execution.npz' if old else D/'candidate'/(k+'.npz')
    path=D/'candidate'/(k+'-plans.npz')
    if not src.exists():src=D/'frames'/k/'execution.npz';path=src.parent/'plans.npz'
    buf=load(src);a=buf['act'];ee=buf.get('ee',[])
    plans=load(path)if len(ee)else {}
    assert digest(a)==r['control']
    row=pack.sim.bank(t)['by_seed'][str(s)]
    make=pack.sim.make;steps=[]
    def monitor(*args,**kw):
        ep=make(*args,**kw);task=ep.task
        scene=task.scene;tracked=getattr(task,name)
        class Trace:
            def __getattr__(self,x):return getattr(scene,x)
            def step(self,*args,**kw):
                if task.eval_success or task.take_action_cnt-1!=at:return scene.step(*args,**kw)
                assert getattr(task,name)is tracked
                p=tracked.get_pose().p.copy()
                before=pack.sim.measure(ep)[1][-2:].copy()
                qr0=np.array(pack.sim.state(ep)['arm_qpos_real12'])
                value=scene.step(*args,**kw)
                assert getattr(task,name)is tracked
                y=tracked.get_pose().p.copy()
                after=pack.sim.measure(ep)[1][-2:].copy()
                qr1=np.array(pack.sim.state(ep)['arm_qpos_real12'])
                contacts=[]
                for c in scene.get_contacts():
                    if not c.points:continue
                    entities=[b.entity.name for b in c.bodies]
                    deepest=min(float(pt.separation)for pt in c.points)
                    impulse=sum(float(np.linalg.norm(pt.impulse))for pt in c.points)
                    contacts.append([*entities,round(1000*deepest,3),round(impulse,5)])
                steps.append(dict(index=len(steps),mm=float(np.linalg.norm(y-p)*1000),pre=(1000*p).tolist(),
                    post=(1000*y).tolist(),tcp_mm=(1000*np.linalg.norm(after-before,axis=1)).tolist(),
                    joint_max_rad=float(np.max(np.abs(qr1-qr0))),contacts=contacts))
                return value
        task.scene=Trace()
        return ep
    with patch.object(pack.sim,'make',monitor):
        actual,rec=pack.replay(t,s,row,ee,a[len(ee):],plans,validate=buf)
    assert rec['ok'] and rec['stable'] and rec['error']<1e-5
    i=int(np.argmax([x['mm']for x in steps]))
    assert abs(steps[i]['mm']-obj['peak_mm'])<1e-4
    save(D/'trace'/(k+'.json'),dict(t=t,seed=s,key=k,cut=cut,n=n,control=r['control'],old=old,replay=rec,
        at=at,count=len(steps),peak=steps[i]['mm'],index=i,object=name,steps=steps[max(0,i-3):i+4]))
def worker(rank,n,cases):
    from recoverwide_impulse import rows
    os.nice(8);pack.init()
    jobs={x['key']:x for x in rows()}
    for k in cases[rank::n]:
        if (D/'trace'/(k+'.json')).exists():continue
        r=jobs[k]
        with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):one(r)
        print(r['key'],flush=True)
def main(cases):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    assert cases and all(k.startswith(('xrecover186-','repair185-')) and '/'not in k for k in cases)
    (D/'trace').mkdir(exist_ok=True)
    n=min(4,len(cases))
    ps=[]
    for i in range(n):
        with (D/f'trace-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),'worker',str(i),str(n),*cases],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    items=[read(src) for src in sorted((D/'trace').glob('*.json'))]
    save(D/'trace.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        try:worker(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:]);os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main(sys.argv[1:])
