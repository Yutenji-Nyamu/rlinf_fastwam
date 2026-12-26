"""One-time diagnostics of the task's own placement sites, using no policy outputs or retraining."""
from audit182 import *
def check(t,good,i):
    folder=root(t,i)
    if good:
        ar=np.load(folder/'base.npz')
        q=ar['q'];w=ar['w']
    else:
        ar=np.load(folder/'reference.npz')
        q=ar['state'];w=ar['world']
    x=w[0];side=int(x[0,0]>0)
    d=dict(episode=i,stable=good)
    if t==1:
        i1=np.flatnonzero((q[:-1,13]>.45)&(q[1:,13]<=.45))
        if not len(i1):return d
        step=i1[0]+1
        d.update(t=int(step),delta=(w[step,0]-w[step,-1]).tolist(),z=float(w[step,0,2]-x[0,2]))
    if t==2:
        k=7*side+6
        turns=np.flatnonzero((q[:-1,k]<.2)&(q[1:,k]>=.2))
        if not len(turns):return d
        step=turns[0]+1
        meta=read(folder/'meta.json')
        e=make(t,meta['seed'],meta['params'])
        try:
            actor=e.task.basket
            anchors=np.array([actor.get_functional_point(k)[:3]for k in range(2)])
            target=w[step,0]
            anchors+=w[step,1]-actor.get_pose().p
            diff=anchors-target
            dist=np.linalg.norm(diff[:,:2],axis=1)
            d.update(t=int(step),delta=diff[np.argmin(dist)].tolist(),moved=float(np.linalg.norm(w[step,1]-x[1])),
                     norm=float(np.linalg.norm(w[step,1,:2]-target[:2])),z=float(w[step,0,2]-x[0,2]))
        finally:close(e)
    return d
def audit(t):
    from sim_cpu79 import prepare_physics
    prepare_physics();init()
    with open(os.devnull,'w') as null,contextlib.redirect_stdout(null):
        rows=[check(t,g,i) for g,i in cases(t)]
    write(A/f'anchors{t}.json',rows)
    for good in (True,False):
        r=[d for d in rows if d['stable']==good and 't'in d]
        err=np.array([d['delta'] for d in r])*1000
        print(t,good,len(r),np.rint(np.percentile(err,[10,50,90],axis=0)).tolist(),
              np.rint(np.percentile(np.linalg.norm(err[:,:2],axis=1),[0,10,50,90,100])).tolist(),flush=True)
if __name__=='__main__':
    try:audit(int(sys.argv[1]));os._exit(0)
    except BaseException:traceback.print_exc();os._exit(1)
