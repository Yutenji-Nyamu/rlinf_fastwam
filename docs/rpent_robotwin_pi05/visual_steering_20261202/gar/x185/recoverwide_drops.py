"""Inspect actual object-container contact, position before and after, and gripper timing."""
from pathlib import Path
import os,sys,subprocess,contextlib,traceback,inspect
from unittest.mock import patch
import numpy as np
from recoverwide import H,D,pack,load,read,save,digest
def one(r):
    from world182 import objects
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
        dest=getattr(task,objects[t][-1])
        if not (D/f'standard{t}.txt').exists():(D/f'standard{t}.txt').write_text(inspect.getsource(task.check_success))
        class Trace:
            def __getattr__(self,x):return getattr(scene,x)
            def step(self,*args,**kw):
                if task.eval_success or task.take_action_cnt-1!=at:return scene.step(*args,**kw)
                assert getattr(task,name)is tracked
                p=tracked.get_pose().p.copy();c=dest.get_pose().p.copy()
                before=pack.sim.measure(ep)[1][-2:].copy()
                qr0=np.array(pack.sim.state(ep)['arm_qpos_real12'])
                value=scene.step(*args,**kw)
                assert getattr(task,name)is tracked
                y=tracked.get_pose().p.copy();z=dest.get_pose().p.copy()
                after=pack.sim.measure(ep)[1][-2:].copy()
                qr1=np.array(pack.sim.state(ep)['arm_qpos_real12'])
                contacts=[]
                for contact in scene.get_contacts():
                    if not contact.points:continue
                    entities=[b.entity.name for b in contact.bodies]
                    deepest=min(float(pt.separation)for pt in contact.points)
                    impulse=sum(float(np.linalg.norm(pt.impulse))for pt in contact.points)
                    if impulse>1e-4:contacts.append([*entities,round(1000*deepest,3),round(impulse,5)])
                steps.append(dict(index=len(steps),mm=float(np.linalg.norm(y-p)*1000),pre=(1000*(p-c)).tolist(),
                    post=(1000*(y-z)).tolist(),tcp_mm=(1000*np.linalg.norm(after-before,axis=1)).tolist(),
                    joint_max_rad=float(np.max(np.abs(qr1-qr0))),contacts=sorted(contacts,key=lambda x:-x[-1])[:8]))
                return value
        task.scene=Trace()
        return ep
    with patch.object(pack.sim,'make',monitor):
        actual,rec=pack.replay(t,s,row,ee,a[len(ee):],plans,validate=buf)
    assert rec['ok'] and rec['stable'] and rec['error']<1e-5
    i=int(np.argmax([x['mm']for x in steps]));peak=steps[i]
    assert abs(peak['mm']-obj['peak_mm'])<1e-4
    mid=objects[t].index(name)
    q=actual['q'][:,[6,13]]
    transitions=np.argwhere((q[:at+1]<.5)&(q[1:at+2]>=.5))
    release=[int(x)for x in transitions[-1]] if len(transitions)else None
    if release is not None:
        j=release[0];release_mm=(1000*(actual['w'][j,mid]-actual['w'][j,-3])).tolist()
    else:release_mm=None
    fin=(1000*(actual['after'][mid]-actual['after'][-3])).tolist()
    save(D/'drops'/(k+'.json'),dict(t=t,seed=s,key=k,cut=cut,n=n,control=r['control'],old=old,replay=rec,
        at=at,count=len(steps),peak=peak['mm'],index=i,object=name,step=peak,
        release=release,release_delta_mm=release_mm,settle_delta_mm=fin,command=a[at,[6,13]].tolist(),
        opening_at_start=q[at].tolist(),opening_end=q[at+1].tolist()))
def worker(rank,n,cases):
    from recoverwide_impulse import rows
    os.nice(8);pack.init()
    jobs={x['key']:x for x in rows()}
    for k in cases[rank::n]:
        if (D/'drops'/(k+'.json')).exists():continue
        r=jobs[k]
        with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):one(r)
        print(r['key'],flush=True)
def main(cases):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    assert cases and all(k.startswith(('xrecover186-','repair185-')) and '/'not in k for k in cases)
    (D/'drops').mkdir(exist_ok=True)
    n=min(7,len(cases))
    ps=[]
    for i in range(n):
        with (D/f'drops-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),'worker',str(i),str(n),*cases],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    items=[read(src) for src in sorted((D/'drops').glob('*.json'))]
    save(D/'drops.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        try:worker(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:]);os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main(sys.argv[1:])
