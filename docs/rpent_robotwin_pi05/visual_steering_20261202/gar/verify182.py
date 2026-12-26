"""Parity on real expert/failed prefixes. Uses the native scene and score function in a process without GPUs."""
from preview182 import *
import contextlib
def probe(engine,t,meta,r,uid):
    from variant182 import Arm
    total=0;calls=[];cmd=r['act'];w=r['w']
    while total<len(cmd):
        start=time.monotonic()
        plan=cmd[total:total+160].astype(float)
        a=engine.roll(t,meta['seed'],meta['params'],cmd[:total].astype(float),w[total],plan)
        real=w[total+1:total+len(plan)+1]
        if not len(real):break
        assert np.isfinite(value(a))
        err=float(np.max(abs(a.w[:len(real)]-real)))
        assert err<1e-5,(uid,total,err)
        arms=[Arm(engine.ep.task.robot,k)for k in ('left','right')]
        goals=recommend(a,arms)
        assert all(1<=d['slot']<=len(plan)for d in goals)
        calls.append(dict(start=total,seconds=round(time.monotonic()-start,3),max_error=err,goals=goals,quality=value(a)))
        total+=len(plan)
        if a.ok:break
    return dict(case=uid,success=bool(a.ok),checks=calls)
def main(t):
    from sim_cpu79 import prepare_physics
    prepare_physics()
    init()
    engine=Forecast()
    seen=[]
    # Pin original scene IDs. Later failed episodes must not change this benchmark.
    ids={1:[0,1,10,100002,100005,100008],2:[0,1,10,100000,100001,100004],3:[0,1,10,100003,100007,100008],4:[0,1,11,100003,100005,100007]}[t]
    stable=[root(t,i)/'test.json'for i in ids[:3]]
    failed=[root(t,i)/'meta.json'for i in ids[3:]]
    assert all(read(p)['stable']and read(p)['success']for p in stable)
    assert all(read(p)['error']<1e-5 and not read(p)['success']for p in failed)
    assert len(stable)==len(failed)==3
    for p in stable+failed:
        meta=read(p.parent/'meta.json')
        if p in stable:r=dict(np.load(p.parent/'base.npz'))
        else:
            z=np.load(p.parent/'reference.npz')
            r=dict(act=z['act'],w=z['world'])
        with open(os.devnull,'w')as null, contextlib.redirect_stdout(null):
            out=probe(engine,t,meta,r,int(p.parent.name))
        assert out['success']==(p in stable),(t,p,out)
        seen.append(out);write(A/f'preview-locked{t}.json',seen)
        print(t,p.parent.name,out['success'],len(out['checks']),flush=True)
if __name__=='__main__':
    try:main(int(sys.argv[1]));os._exit(0)
    except Exception:traceback.print_exc();os._exit(1)
