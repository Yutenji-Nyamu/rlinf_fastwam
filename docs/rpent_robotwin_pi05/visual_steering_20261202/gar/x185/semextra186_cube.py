"""Cube grasp with a vertical approach, yaw aligned to a face, and early lift."""
import semextra186 as exp
from semextra186 import se


def run(t,s,arms,args):
    assert (t,s)==(0,877)
    np=se.np
    params={}
    def builder(t,s,arms,points):
        a,row,raw,w,route,marks=exp.scene(t,s,arms,points)
        ep=se.sim.make(t,s,row['episode_info'])
        try:
            assert ep.task.get_info()==row['episode_info']
            pose=ep.task.object.get_pose()
            center=np.array(pose.p,dtype=float)
            axes=se.arm183.matrix(pose.q)
            assert abs(center-w[0,0]).max()<=1e-5
        finally:
            se.sim.close(ep)
        before=next(k for (h,j,k),label in marks.items()if h==0 and label=='before_grasp')
        end=next(k for (h,j,k),label in marks.items()if h==0 and label=='grasp')
        direction=se.arm183.matrix(route[before,0,3:7])[:,1]
        y=max([v for axis in axes.T if abs(axis[2])<.4 for v in (axis,-axis)],key=lambda v:direction@v).copy()
        y[2]=0.
        y/=np.linalg.norm(y)
        x=np.array([0.,0.,-1.])
        quat=se.arm183.quat(np.stack((x,y,np.cross(x,y)),1))
        params.update(cube=center.tolist(),face=y.tolist())
        for h,j,k in list(marks):
            if h==0 and j<2 and before-22<=k<205:del marks[h,j,k]
        def key(k,z,label):
            route[k,0,:7]=np.r_[center+[0.,0.,.120+z+.001*args.amount],quat]
            for j in (0,1):marks[0,j,k]=label
        key(before-20,.090,'above_cube')
        key(before,.0,'grasp_pose')
        key(end,.0,'grasp_end')
        key(end+22,.080,'lift')
        key(182,.080,'wait')
        return a,row,raw,w,route,marks
    z=exp.try_scene(t,s,arms,args.points,args.speed,not args.open_loop,args.amount,source=builder)
    z.update(params)
    return z


if __name__=='__main__':exp.main(__file__,run)
