"""Rebuild the 27 held, feedback and tailored plans in isolated jobs; retry after pose pruning."""
import semreduce186 as cut
from semreduce186 import se,base
import semextra186 as exp
import semextra186_arc as arc
import semextra186_center as center
import semextra186_cube as cube
from types import SimpleNamespace
from unittest.mock import patch

OUT=se.H/'semreduce186'
EARLY=se.H/'semextra186'


def panel():
    out=[]
    for t,task in enumerate(se.panel()):
        for i,(s,*_)in enumerate(task['cases']):
            if not cut.first.row(t,s,task)['sparse']:
                out.append((i,t,s))
    assert len(out)==27
    return sorted(out)


def trimmed(route,marks,budget):
    order=cut.reduce_points(route,marks)
    use=order if budget>1 else order[:1]
    thin=marks.copy()
    for h,k,_,_ in use:
        for j in (0,1):del thin[h,j,k]
    return thin,use


def late(t,s,arms,budget):
    # The legacy plan held the last command before deciding whether a terminal
    # basket lift or dual-arm scanner alignment was called for.
    np=se.np
    stem=f'{t}-{s}.json'
    scan=t==4
    if scan:
        assert s==537
        z=se.read(base.OUT/'scan/-2.json')
        tag='base'
    else:
        z=se.read(base.OUT/'end'/stem)
        tag=z['tag']
    a=se.read(se.OUT/stem if tag=='base' else base.alt.OUT/f'{t}-{s}/result.json')
    row,raw,w,route=base.get_route(a,arms)
    marks=se.marks(raw,t)
    for (h,j,k),label in list(marks.items()):
        if j==2 and label in ('grasp','release'):
            for field in (0,1):marks[h,field,k]=label+'_end'
    for _ in range(16):
        if not base.add(route,marks):break
    if scan:
        lo,hi=z['grasp']
        route[lo:hi+1,z['hand'],2]+=z['adjustment_mm']/1000
    expected=z.get('initial',z.get('guides'))
    assert cut.size(marks)==expected and a['source_hash']==z['source_hash']
    before=expected+(2 if scan else int(t==2))
    thin,order=trimmed(route,marks,budget)
    y=se.interp(route,thin)
    cmd,_=se.arm183.project(arms,raw[0],y[1:],pad=0.)
    full=np.vstack([cmd,np.tile(cmd[-1],(8 if scan else 12,1))])
    result,tr,ax=se.sim.replay(t,s,row,full,0,w,scan=scan)
    assert result['error']<=1e-5
    hold=(result['n'],result['ok'],result['stable'])
    edits=[]
    if not result['ok'] and t in (2,4) and result['n']==len(full):
        k=result['n']-1
        loc=tr['w'][k]
        q=tr['q'][k]
        dz=loc[:2,2]-tr['w'][0,:2,2]
        shift=np.zeros((2,3))
        side=int(w[0,0,0]<0)
        if t==2 and q[7*side+6]<=.5 and np.abs(loc[0]-loc[1]).sum()<.15 and dz[1]<=.02:
            shift[side,2]=.025
        if scan and (dz>.03).all() and (q[[6,13]]<.2).all():
            axis=se.Rotation.from_quat(np.roll(ax[k,3:],-1)).apply([0.,0.,-1.])
            delta=ax[k,:3]-.04*axis-loc[1]
            if np.linalg.norm(delta)<.21:
                shift[side]=.55*delta
                shift[1-side]=-.45*delta
        for h,d in enumerate(shift):
            if np.any(d):edits.append(dict(name='axis'if scan else 'lift',arm=h,at=k,shift_mm=(d*1000).tolist()))
        if edits:
            n=max(12,int(np.ceil(np.linalg.norm(shift,axis=1).max()/.003)))
            poses=np.tile(se.arm183.poses(arms,q,pad=0.),(n,1,1))
            poses[...,:3]+=np.linspace(0,1,n+1)[1:,None,None]*shift
            post,_=se.arm183.project(arms,q,poses,pad=0.)
            full=np.vstack([full[:k],post,np.tile(post[-1],(8,1))])
            result,_,_=se.sim.replay(t,s,row,full,k,tr['w'])
            assert result['error']<=1e-5
    return dict(t=t,seed=s,before=before,planned=cut.size(thin),after=cut.size(thin)+len(edits),
                order=order,edits=edits,source_hash=a['source_hash'],source=a['source'],
                hold=hold,targets=se.describe(route,thin),sha=se.digest(full),**result)


def extra(t,s,arms,budget):
    stem=f'{t}-{s}.json'
    checks=list(EARLY.glob('verify*/'+stem))
    assert len(checks)==1
    best=se.read(checks[0])['results'][-1]
    tag=best['name']
    original=se.read(EARLY/tag/stem)
    assert original['stable'] and best['command']==original['sha']
    args=SimpleNamespace(points=original['points'],speed=original['speed'],
                         amount=original['amount'],open_loop=not original['feedback'])
    evidence={}
    baseline=exp.try_scene
    def intercept(t,s,arms,points,speed,feedback,amount=0.,custom=None,source=None):
        def replace(t,s,arms,points):
            a,row,raw,w,route,marks=(source or exp.scene)(t,s,arms,points)
            assert a['source_hash']==original['source_hash'] and cut.size(marks)==original['guides']
            assert se.describe(route,marks)==original['targets']
            thin,order=trimmed(route,marks,budget)
            evidence.update(order=order,row=row,w=w)
            return a,row,raw,w,route,thin
        return baseline(t,s,arms,points,speed,feedback,amount,custom,replace)
    with patch.object(exp,'try_scene',intercept),patch.object(exp,'OUT',OUT/'feedback'):
        if tag.startswith('arc'):z=arc.run(t,s,arms,args)
        elif tag.startswith('center'):z=center.run(t,s,arms,args)
        elif tag.startswith('cube'):z=cube.run(t,s,arms,args)
        else:z=intercept(t,s,arms,args.points,args.speed,not args.open_loop)
    z.update(before=best['goals'],planned=z['guides'],after=z['guides']+len(z['edits']),order=evidence['order'])
    if z['stable'] and z['after']<z['before']:
        cmd=se.np.load(OUT/'feedback/actions'/(z['sha']+'.npy'))
        assert se.digest(cmd)==z['sha']
        check,_,_=se.sim.replay(t,s,evidence['row'],cmd,0,evidence['w'])
        assert check['error']<=1e-5
        z['recheck']=check
    return z


def run(scene,arms):
    _,t,s=scene
    exp.np=se.np
    run_case=extra if (t,s)in exp.CASES else late
    attempts=[]
    for budget in (6,1):
        z=run_case(t,s,arms,budget)
        check=z.get('recheck',z)
        assert abs(z['error'])<=1e-5
        success=z['ok'] and z['stable'] and z['after']<z['before'] and check['ok'] and check['stable'] and check['n']==z['n']
        z['accepted']=bool(success)
        attempts.append(z)
        if success or len(z['order'])<=1:break
    return dict(t=t,seed=s,trials=attempts)


if __name__=='__main__':
    cut.__file__=__file__
    cut.OUT=OUT/'feedback'
    cut.panel=panel
    cut.run=run
    cut.main()
