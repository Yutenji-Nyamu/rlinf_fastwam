"""Recenter the first closing motion using the privileged object center at reset."""
import semextra186 as exp
from semextra186 import se


def run(t,s,arms,args):
    np=se.np
    shifts=[]
    def centered(t,s,arms,points):
        a,row,raw,w,route,marks=exp.scene(t,s,arms,points)
        sides=[(0,0),(1,1)] if t==3 else [(int(w[0,0,0]>0),0)]
        for h,object_id in sides:
            def first(name):return min(k for (hand,j,k),label in marks.items() if label==name and j==0 and hand==h)
            lo,hi=first('grasp_pose'),first('grasp_end')
            pose=route[lo,h]
            tcp=pose[:3]+.12*se.arm183.matrix(pose[3:7])[:,0]
            delta=w[0,object_id]-tcp
            delta[2]+=(.033,.074,.070,.070)[t]
            if args.amount<0:delta[2]=0.
            shift=abs(args.amount)*np.clip(delta,-.025,.025)
            shifts.append(dict(arm=h,lo=lo,hi=hi,shift_mm=(1000*shift).tolist()))
            scale=np.interp(np.arange(len(route)),[0,max(1,lo-25),lo,hi,hi+24],[0.,0.,1.,1.,0.])
            route[:,h,:3]+=scale[:,None]*shift
        return a,row,raw,w,route,marks
    z=exp.try_scene(t,s,arms,args.points,args.speed,not args.open_loop,args.amount,source=centered)
    z.update(first_adjustments=shifts)
    return z


if __name__=='__main__':exp.main(__file__,run)
