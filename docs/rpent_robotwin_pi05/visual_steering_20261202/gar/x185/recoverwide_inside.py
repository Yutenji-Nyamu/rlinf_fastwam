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
        indices=read(D/'drops'/(k+'.json'))
        release=indices['release'][0]
        class Trace:
            def __getattr__(self,x):return getattr(scene,x)
            def step(self,*args,**kw):
                j=task.take_action_cnt-1
                if task.eval_success or not release-2<=j<=at+1:return scene.step(*args,**kw)
                assert getattr(task,name)is tracked
                p=tracked.get_pose().p.copy()
                value=scene.step(*args,**kw)
                y=tracked.get_pose().p.copy()
                ctr=dest.get_pose().p.copy()
                if t==2:
                    target=1000*abs(y-ctr).sum()
                    targets=[1000*np.linalg.norm(y[:2]-ctr[:2])]
                else:
                    targets=[1000*np.linalg.norm(y[:2]-dest.get_functional_point(i)[:2])for i in (0,1)]
                    target=min(targets)
                touch=[]
                for c in scene.get_contacts():
                    if not c.points or not any(b.entity.name=='071_can'for b in c.bodies):continue
                    cans=[b.entity for b in c.bodies if b.entity.name=='071_can']
                    if t==3 and not any(np.linalg.norm(z.pose.p-y)<.001 for z in cans):continue
                    impulse=sum(float(np.linalg.norm(pt.impulse))for pt in c.points)
                    if impulse>1e-4:
                        touch.append([next((b.entity.name for b in c.bodies if b.entity.name!='071_can'),'other_can'),round(impulse,4)])
                steps.append(dict(at=j,mm=float(np.linalg.norm(y-p)*1000),delta=(1000*(y-ctr)).tolist(),
                           target=float(target),targets=list(map(float,targets)),touch=touch))
                return value
        task.scene=Trace()
        return ep
    with patch.object(pack.sim,'make',monitor):
        actual,rec=pack.replay(t,s,row,ee,a[len(ee):],plans,validate=buf)
    assert rec['ok'] and rec['stable'] and rec['error']<1e-5
    i=int(np.argmax([x['mm']for x in steps]));peak=steps[i]
    assert abs(peak['mm']-obj['peak_mm'])<1e-4
    threshold=150 if t==2 else 40
    first=lambda gen:next(gen,None)
    first_target=first(j for j,v in enumerate(steps)if v['target']<threshold)
    first_touch=first(j for j,v in enumerate(steps)if any(z in ('110_basket','062_plasticbox')for z,_ in v['touch']))
    last_gripped=first(j for j in range(i,-1,-1)if any(z.startswith(('fl_','fr_'))for z,_ in steps[j]['touch']))
    active=[(j-i,z,mag)for j,v in enumerate(steps)if abs(j-i)<10 for z,mag in v['touch']]
    active.sort(key=lambda row:-row[2])
    save(D/'inside'/(k+'.json'),dict(t=t,seed=s,key=k,cut=cut,n=n,control=r['control'],old=old,replay=rec,
        at=at,count=len(steps),peak=peak['mm'],index=i,object=name,contact_at_peak=active[:3],
        threshold=threshold,target_before=steps[i-1]['target'],target_after=peak['target'],
        target_past_min=min(v['target']for v in steps[:i]),targets_after_min=min(v['target']for v in steps[i:]),
        first_entry=first_target,first_contact=first_touch,last_gripped=last_gripped,
        grip_entity=steps[last_gripped]['touch']if last_gripped is not None else [],movement=peak['delta']))
def worker(rank,n,cases):
    from recoverwide_impulse import rows
    os.nice(8);pack.init()
    jobs={x['key']:x for x in rows()}
    for k in cases[rank::n]:
        if (D/'inside'/(k+'.json')).exists():continue
        r=jobs[k]
        with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):one(r)
        print(r['key'],flush=True)
def main(cases):
    from cpu import AP,B,cfg
    assert not cfg['CUDA_VISIBLE_DEVICES']and cfg['VK_DRIVER_FILES']=='/dev/null'
    assert cases and all(k.startswith(('xrecover186-','repair185-')) and '/'not in k for k in cases)
    (D/'inside').mkdir(exist_ok=True)
    n=min(6,len(cases))
    ps=[]
    for i in range(n):
        with (D/f'inside-{i}.log').open('ab')as stream:
            ps.append(subprocess.Popen([AP,'-Bu',Path(__file__).resolve(),'worker',str(i),str(n),*cases],cwd=B/'rpent',
                env=dict(cfg,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
                stdin=subprocess.DEVNULL,stdout=stream,stderr=stream))
    print('workers',[p.pid for p in ps],flush=True)
    print('exit',[p.wait()for p in ps],flush=True)
    items=[read(src) for src in sorted((D/'inside').glob('*.json'))]
    save(D/'inside.json',dict(items=items))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        try:worker(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:]);os._exit(0)
        except BaseException:traceback.print_exc();os._exit(1)
    else:main(sys.argv[1:])
