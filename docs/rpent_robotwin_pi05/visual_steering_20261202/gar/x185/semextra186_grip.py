"""Test added contact anchors from the recorded qpos targets in the state stream."""
import semextra186 as exp
from semextra186 import se


def run(t,s,arms,args):
    assert (t,s)==(0,877)
    def builder(t,s,arms,points):
        a,row,raw,w,route,marks=exp.scene(t,s,arms,points)
        assert a['source']=='native181'
        p=dict(exp.base.alt.options(t,s,a['task']))[a['source']]
        _,states=exp.base.alt.load_native(t,s,row,a['scenes'],p)
        def key(k,name):
            v=se.arm183.poses(arms,states[k-1,:14],pad=0.)[0]
            route[k,0,:7]=v[:7]
            route[k,0,2]+=args.amount/1000
            for j in (0,1):marks[0,j,k]=name
        def event(name):return min(k for (hand,j,k),label in marks.items()if label==name and hand==0)
        lo,hi=event('before_grasp'),event('grasp')
        for k,name in [(lo-5,'precontact'),(lo,'grasp_pose'),(lo+5,'close'),(hi,'grasp_end'),(hi+15,'depart')]:
            key(k,name)
        # During the wait, apply the same z offset to the recorded command targets.
        for k in sorted(k for h,j,k in marks if h==0 and j==0 and hi+15<k<len(route) and route[k,0,2]<.91):
            key(k,'wait')
        return a,row,raw,w,route,marks
    return exp.try_scene(t,s,arms,args.points,args.speed,not args.open_loop,args.amount,source=builder)


if __name__=='__main__':exp.main(__file__,run)
