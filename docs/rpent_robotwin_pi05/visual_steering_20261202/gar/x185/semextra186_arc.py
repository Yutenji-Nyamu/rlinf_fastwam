"""Test a sparse vertical lift before the basket crossing, and full final opening in the double-can scene."""
import semextra186 as exp
from semextra186 import se


def run(t,s,arms,args):
    np=se.np
    params={}
    def route_builder(t,s,arms,points):
        a,row,raw,w,route,marks=exp.scene(t,s,arms,points)
        if t==3:
            for (hand,j,k),label in marks.items():
                if j==2 and label=='release':route[k,hand,7]=1.
            if args.amount>0:
                release=next(k for (h,j,k),n in marks.items()if n=='release' and h==1)
                start=next(k for (h,j,k),n in marks.items()if n=='before_release' and h==1)
                route[start:release+1,1,2]+=args.amount/1000
            return a,row,raw,w,route,marks
        side=int(w[0,0,0]>0)
        def at(name):return min(k for (hand,j,k),label in marks.items() if label==name and hand==side)
        lo,hi=at('before_grasp'),at('grasp')
        def knot(k,pose,label):
            route[k,side,:7]=pose[:7]
            for j in (0,1):marks[side,j,k]=label
        if t==0:
            for k in [lo-9,lo-4,lo+6]:knot(k,route[k,side],'grasp_align')
            route[lo-4:hi+1,side,2]+=args.amount/1000
            return a,row,raw,w,route,marks
        ep=se.sim.make(t,s,row['episode_info'])
        try:
            assert ep.task.get_info()==row['episode_info']
            item,goal=exp.spatial(t,ep.task,side,w[0])
            shift=goal[:2]-item[:2]
            params.update(xy_mm=(1000*shift).tolist())
        finally:se.sim.close(ep)
        start,opened=at('before_release'),at('release')
        clear=opened+17
        for key in list(marks):
            h,j,k=key
            if h==side and hi<k<=clear and j<2:del marks[key]
        up=route[hi,side].copy()
        up[2]+=.2
        above=up.copy()
        above[:2]+=shift
        put=above.copy()
        put[2]-=.05-args.amount/1000
        leave=above.copy()
        leave[2]+=.055
        knot(hi+16,up,'vertical_lift')
        knot(start-10,above,'above_basket')
        knot(start,put,'release_pose')
        knot(opened,put,'release_end')
        knot(clear,leave,'leave_basket')
        return a,row,raw,w,route,marks
    z=exp.try_scene(t,s,arms,args.points,args.speed,not args.open_loop,args.amount,source=route_builder)
    z.update(params)
    return z


if __name__=='__main__':exp.main(__file__,run)
