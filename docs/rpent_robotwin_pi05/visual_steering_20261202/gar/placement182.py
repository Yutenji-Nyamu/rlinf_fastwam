"""A matched counterfactual on the three rejected basket corrections. No model or score changes."""
from recovery182 import *
def study(seed):
    from sim_cpu79 import prepare_physics
    prepare_physics();init()
    meta,act,q,w,_=touch(2,seed)
    cut=160
    start=q[cut]
    through=min(len(act),cut+60)
    slowed=np.stack([(x+y)*.5 for x,y in zip(np.r_[start[None],act[cut:through-1]],act[cut:through])])
    pair=np.stack([slowed,act[cut:through]],1).reshape(-1,14)
    check=next(r for r in read(A/'study.json')['items'] if r['t']==2 and r['seed']==seed)
    profile=np.load(A/'candidate'/(check['key']+'.npz'))['act']
    trials={'original':act,'hold_12':np.vstack([act[:cut],np.tile(start,(12,1)),act[cut:]]),
            'slow_60':np.vstack([act[:cut],pair,act[through:]]),'center_before_open':profile}
    rows=[]
    for tag,cmd in trials.items():
        with open(os.devnull,'w')as null,contextlib.redirect_stdout(null):
            info,trace=play(2,seed,cmd[:len(act)],meta)
        k=cut if tag!='center_before_open'else check['cut']
        xyz=trace['w']
        error=float(np.max(abs(xyz[:k+1]-w[:k+1])))
        assert error<1e-5
        dis=np.linalg.norm(xyz[:,0,:2]-xyz[:,1,:2],axis=1)
        v=np.flatnonzero((xyz[:,0,2]-w[0,0,2])<-.02)
        rows.append(dict(variant=tag,seed=seed,start=k,max_error=error,official=info['success'],
                        stable=info['stable'],steps=info['n'],below=int(v[0])if len(v)else None,
                        at_160_mm=round(float(dis[160]*1000),1),end_mm=round(float(dis[-1]*1000),1)))
        print(rows[-1],flush=True)
    write(A/f'placement{seed}.json',rows)
if __name__=='__main__':
    try:study(int(sys.argv[1]));os._exit(0)
    except BaseException:traceback.print_exc();os._exit(1)
