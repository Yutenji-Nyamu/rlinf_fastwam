"""Pilot guidance tools for a left-hand grasp and a right-hand pull."""
import numpy as np
from action_bridge import Target

def give_targets(obs, origin):
    """First draft for the left-object drawer. No recorded future state, seed, or route."""
    targets=[]
    obj,drawer=np.asarray(obs["xyz"])
    L,R=np.asarray(obs["left"]),np.asarray(obs["right"])
    lg,rg=obs["grip"]
    on_obj=obs["contacts"][0][0]==3
    on_handle=obs["contacts"][1][1]==3
    travel=float(origin[1][1]-drawer[1])
    delta=drawer-obj
    holding=on_obj and lg<=.5 and np.linalg.norm(obj-L[:3])<.10
    near=np.max(np.abs(delta[:2]))<=.025
    raised= obj[2]-origin[0][2]>.08
    def pose(t,xyz):
        return Target("left",t,tuple(np.r_[xyz,L[3:]]))
    if on_handle and rg<=.5 and travel<.125:
        # The handle and drawer slide together along the cabinet's negative world Y.
        remain=max(0.,.16-travel)
        targets.append(Target("right",min(50,max(1,round(remain/.0032))),
                              tuple(R+np.r_[0.,-remain,0.,0.,0.,0.,0.]),0.))
    if not holding:
        if on_obj and lg>.5:
            targets.append(Target("left",7,jaw=0.))
            return "close",targets
        return ("localize" if not on_obj else "inspect"),targets
    if travel < .125:
        targets.append(Target("left",24,jaw=0.))
        return "pull" if on_handle and rg<=.5 else "seek_handle",targets
    if not raised:
        return "lift",[pose(26,L[:3]+[0.,0.,.12]),Target("left",26,jaw=0.)]
    if near and .007 < obj[2]-drawer[2]<.12:
        return "release",[Target("left",14,jaw=1.)]
    # The held object should move by the requested displacement. Retain wrist attitude.
    end=L[:3]+delta+[0.,0.,.085]
    if not near:
        away=L[:3].copy()
        away[1]=min(away[1],drawer[1]-.10)
        away[2]=max(away[2],drawer[2]+.20)
        over=end.copy()
        over[2]=away[2]
        targets+=[pose(10,away),pose(25,over)]
    targets+=[pose(36,end),Target("left",36,jaw=0.)]
    return "place",targets


def may_open(obs):
    obj,drawer=np.asarray(obs["xyz"])
    return (obs["contacts"][0][0]==3 and np.linalg.norm(obj-obs["left"][:3])<.10 and
            np.max(np.abs(obj[:2]-drawer[:2]))<=.025 and .007<obj[2]-drawer[2]<.12)


def functions(robot):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    def fk(side,q):
        body=getattr(robot,side+'_entity')
        names=[k.name for k in body.get_active_joints()]
        idx=[names.index(a.name) for a in getattr(robot,side+'_arm_joints')]
        orig=body.get_qpos().copy()
        p=orig.copy()
        try:
            p[idx]=q
            body.set_qpos(p)
            return np.array(getattr(robot,'get_'+side+'_tcp_pose')())
        finally:
            body.set_qpos(orig)
    def rot(wxyz):
        return Rotation.from_quat(np.roll(wxyz,-1))
    def solve(side,pose,seed):
        p=np.asarray(pose,float)
        def error(q):
            f=fk(side,q)
            return np.r_[f[:3]-p[:3],.15*(rot(f[3:]).inv()*rot(p[3:])).as_rotvec()]
        def jac(q):
            h=1e-3
            return np.column_stack([(error(q+e*h)-error(q-e*h))/(2*h)for e in np.eye(6)])
        body=getattr(robot,side+'_entity')
        names=[k.name for k in body.get_active_joints()]
        idx=[names.index(a.name) for a in getattr(robot,side+'_arm_joints')]
        lo,hi=np.asarray(body.get_qlimits())[idx].T
        fit=least_squares(error,seed,jac=jac,bounds=(lo,hi),max_nfev=45)
        return fit.x
    return fk,solve


def place_from_centers(anchors, obs, fk):
    """Fix the carried point. Let the wrist turn as little as feasible, only for point commands."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    def R(a):
        return Rotation.from_quat(np.roll(a[3:],-1))
    now=np.asarray(obs['left'])
    r0=R(now)
    offset=np.asarray(obs['xyz'][0])-now[:3]
    offset_local=r0.inv().apply(offset)
    q=np.array(obs['L'])
    result=[]
    for x in anchors:
        if x.side!='left' or x.pose is None:
            result.append(x)
            continue
        xyz=np.asarray(x.pose)[:3]+offset
        for weight in (.02,.004,.0005):
            def residual(j):
                tip=fk('left',j)
                r=R(tip)
                return np.r_[tip[:3]+r.apply(offset_local)-xyz, weight*(r0.inv()*r).as_rotvec(), .001*(j-q)]
            def derivative(j):
                return np.column_stack([(residual(j+e*.001)-residual(j-e*.001))/.002 for e in np.eye(6)])
            fit=least_squares(residual,q,jac=derivative,bounds=(q-1.5,q+1.5),max_nfev=45)
            if np.linalg.norm(residual(fit.x)[:3])<.001:break
        err=residual(fit.x)
        if np.linalg.norm(err[:3])>=.001:raise ValueError("point unreachable")
        q=fit.x
        result.append(Target('left',x.step,tuple(fk('left',q)),x.jaw))
    return result
