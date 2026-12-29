"""Second round on exactly the original semprune186 panel. Joint deletions require replay."""
import semprune186 as p
from semprune186 import se
import sys

MODES=('pair_xyz','pair_rot','trim','trim_more')
OLD=p.OUT


def run(scene,mode,arms):
    t,s,name,count=scene
    a,row,raw,w,route,marks=p.original(t,s,name,arms)
    ref=se.read(OLD/'full'/f'{t}-{s}.json')
    assert ref['stable'] and ref['source_hash']==a['source_hash'] and ref['budget']==count
    hand,lo,hi=ref['first_hand'],ref['grasp'],ref['close']
    if mode.startswith('pair'):
        col=int(mode=='pair_rot')
        keys=[(hand,col,k)for k in (lo,hi)]
    else:
        # Reuse the same intermediate waypoint as in the independent ablation.
        drop=se.read(OLD/'drop_waypoint'/f'{t}-{s}.json')
        keys=[tuple(r[:3])for r in drop['removed']]+[(hand,1,lo)]
        if mode=='trim_more':
            keys.extend(k for k,label in marks.items()if k[1]<2 and label in ('depart','release_end'))
            keys.append((hand,1,hi))
    removed=[(h,j,k,marks.pop((h,j,k))) for h,j,k in sorted(set(keys))]
    y=se.interp(route,marks)
    cmd,_=se.arm183.project(arms,raw[0],y[1:],pad=0.)
    result,tr,_=se.sim.replay(t,s,row,cmd,0,w)
    assert result['error']<=1e-5
    return dict(t=t,seed=s,recipe=name,budget=count,mode=mode,source_hash=a['source_hash'],
        sha=se.digest(cmd),removed=removed,first_hand=hand,grasp=lo,close=hi,ok=bool(result['ok']),
        stable=bool(result['stable'] and result['ok']),n=result['n'],
        max_lift_mm=(1000*(tr['w'][:,:-2,2]-tr['w'][0,:-2,2]).max(0)).round(1).tolist())


if __name__=='__main__':
    p.OUT=se.H/'semprune_pair186'
    p.__file__=__file__
    p.MODES=MODES
    p.run=run
    if '--lane' not in sys.argv:assert p.panel(4)==list(map(tuple,se.read(OLD/'scenes.json')))
    p.main()
