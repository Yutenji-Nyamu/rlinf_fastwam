"""Check a commanded lift, executed motion and carried objects separately, in two-can placement."""
from variant182 import *
from select182 import trajectory
from sim_cpu79 import prepare_physics

def original(arms,row):
    d=root(3,row['i']);c=row['goal']
    with np.load(d/'base.npz')as b,np.load(trajectory(row))as v:
        for i,arm in enumerate(arms):
            at=slice(7*i,7*i+6)
            zobs=[p['w'][c,-2+i,2]for p in (b,v)]
            zfk=[arm.fk(p['q'][c,at])[2]for p in (b,v)]
            obj=[p['w'][c,i,2]for p in (b,v)]
            yield dict(seed=row['seed'],side=i,cmd=round(float(1000*np.diff(zfk)[0]),3),
                true=round(float(1000*np.diff(zobs)[0]),3),item=round(float(1000*np.diff(obj)[0]),3),
                before=round(float((zobs[0]-zfk[0])*1000),3),after=round(float((zobs[1]-zfk[1])*1000),3))

def rerun(row,factor):
    t=3;i=row['i']
    dest=A/'height182'/f"{i}-{factor}.json"
    if dest.is_file():return
    m=read(root(t,i)/'meta.json')
    a,c,b,h=transfer(m)
    with np.load(trajectory(row))as f:proposed=f['act'].copy()
    raw=np.load(root(t,i)/'q.npy')[1:len(proposed)+1].astype(float)
    # Only vary the right-arm correction, inside the original transfer interval.
    proposed[:,7:13]=raw[:,7:13]+factor*(proposed[:,7:13]-raw[:,7:13])
    with np.load(root(t,i)/'base.npz')as f:base=f['w']
    e=make(t,m['seed'],m['params']);task=e.task
    rb=task.robot;arm=Arm(rb,'right')
    snapshot=[];poses=[world(e)[1]];dt=[]
    fn=rb.set_arm_joints
    def record(target_position,target_velocity,arm_tag):
        position,velocity,side=target_position,target_velocity,arm_tag
        if side=='right':
            dt.append([np.array(position).copy(),np.array(velocity).copy()])
        return fn(position,velocity,side)
    try:
        with patch.object(rb,'set_arm_joints',record):
            for k,x in enumerate(proposed,1):
                dt.clear()
                task.take_action(np.asarray(x,float),action_type='qpos')
                q,w=world(e);poses.append(w)
                if a-3<=k<=b+8:
                    truez=w[-1,2];z=arm.fk(x[7:13])[2]
                    snapshot.append(dict(k=k,cmd=float(z),actual=float(truez),baseline=float(base[k,-1,2]),
                        dz=round(float((truez-base[k,-1,2])*1000),2),item=round(float((w[1,2]-base[k,1,2])*1000),2),
                        lag=round(float((truez-z)*1000),2),travel=len(dt),
                        last_speed=round(float(np.linalg.norm(dt[-1][1])),4)if dt else None,
                        last_diff=round(float(np.linalg.norm(dt[-1][0]-x[7:13])),5)if dt else None))
                if task.eval_success:break
        ok=bool(task.eval_success)
        for _ in range(200):task.scene.step()
        stable=bool(task.check_success())
        r=next(x for x in snapshot if x['k']==c)
        z=np.asarray(poses)
        out=dict(seed=row['seed'],i=i,factor=factor,success=ok,settled=stable,n=len(z)-1,peak=c,
                 center=r,end=next(x for x in snapshot if x['k']==b),
                 max_up_mm=round(float(np.max(np.diff(z[a:b,-1,2]))*1000),3),
                 max_down_mm=round(float(-np.min(np.diff(z[a:b,-1,2]))*1000),3),detail=snapshot)
        write(dest,out)
    finally:close(e)

def main():
    prepare_physics();init()
    source=A/'preLift182.json'
    rows=[x for x in read(source if source.exists()else A/'study.json')['items']if x['t']==3 and x['style']=='lift_high']
    if len(sys.argv)==1:
        m=read(root(3,0)/'meta.json')
        e=make(3,m['seed'],m['params'])
        arms=[Arm(e.task.robot,s)for s in ('left','right')]
        close(e)
        write(A/'dualfk182.json',[x for r in rows for x in original(arms,r)])
        return
    for item in sys.argv[1:]:
        i,f=item.split(',')
        row=next(r for r in rows if r['i']==int(i))
        with open(os.devnull,'w')as sink,contextlib.redirect_stdout(sink):rerun(row,float(f))
        print('OK',item,flush=True)
if __name__=='__main__':
    try:main();sys.stdout.flush();os._exit(0)
    except BaseException:traceback.print_exc();os._exit(1)
