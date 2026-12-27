"""Calibrated bimanual kinematics, poses in metres with wxyz quaternions.

Use the active revolute joints and TCP snapshot measured on the real RT2 reset.
No solver changes the live scene to test joint values.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

def matrix(q):return Rotation.from_quat(np.roll(np.asarray(q),-1)).as_matrix()
def quat(r):return np.roll(Rotation.from_matrix(r).as_quat(),1)
def angular(r):return Rotation.from_matrix(r).as_rotvec()

class Chain:
    def __init__(self,collection,index):
        for name in ('q0','anchors','axes','lo','hi','tip'):
            setattr(self,name,collection[f'{index}_{name}'].copy().astype('d'))
    def compute(self,q,pad=.12):
        rot=Rotation.from_rotvec((q-self.q0)[:,None]*self.axes).as_matrix()
        acc=np.eye(3);offset=np.zeros(3)
        centers=[];axes=[]
        for center,axis,node in zip(self.anchors,self.axes,rot):
            centers.append(offset+acc@center);axes.append(acc@axis)
            offset+=acc@(center-node@center)
            acc=acc@node
        R=acc@self.tip[:3,:3]
        p=offset+acc@self.tip[:3,3]+(pad-.12)*R[:,0]
        J=np.concatenate((np.cross(axes,p-np.array(centers)),axes),axis=1).T
        return p,R,J
    def fk(self,q,pad=.12):
        p,r,_=self.compute(q,pad)
        return np.r_[p,quat(r)]
    def ik(self,p,r,last,pad=.12,wt=.075,damping=.003,max_iter=12):
        q=np.clip(last,self.lo,self.hi)
        reg=np.eye(6)*damping**2
        best=(np.inf,q,0.,0.)
        for _ in range(max_iter):
            x,y,J=self.compute(q,pad)
            dp=p-x;dr=angular(r@y.T);J[3:]*=wt
            delta=np.r_[dp,wt*dr]
            if delta@delta<best[0]:
                best=(delta@delta,q.copy(),np.linalg.norm(dp),np.linalg.norm(dr))
            if best[2]<.00004 and best[3]<.0005:break
            dq=np.linalg.solve(J.T@J+reg,J.T@delta+reg@(last-q))
            dq=dq/max(1.,np.max(abs(dq))/.24)
            q=np.clip(q+dq,self.lo,self.hi)
        return best[1:]
def load(path):
    with np.load(path,allow_pickle=False) as f:return [Chain(f,i)for i in range(2)]
def poses(arms,q,pad=.12):
    q=np.array(q).reshape(2,7)
    return np.array([np.r_[a.fk(row[:6],pad),row[6]]for a,row in zip(arms,q)])
def project(arms,init,route,pad=.12,wt=.075):
    q=init.reshape(2,7).copy().astype('d')
    output=[];errors=[]
    for pair in route:
        e=[]
        for j,(a,x) in enumerate(zip(arms,pair)):
            q[j,:6],pos,ang=a.ik(x[:3],matrix(x[3:7]),q[j,:6],pad,wt)
            q[j,6]=np.clip(x[7],0,1)
            e.append([pos,ang])
        output.append(q.ravel().copy());errors.append(e)
    return np.stack(output),np.stack(errors)
