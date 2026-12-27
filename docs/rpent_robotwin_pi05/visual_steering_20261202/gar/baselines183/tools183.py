"""Numeric RUA tools on the real bimanual arm. No scene state or policy decisions."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from arm183 import angular,matrix,quat
from oracodec import WORLD,HAND

TOOL=.143
# The joint frame differs by Rx(pi) from link6. RT2 already compensates for it.
MOUNT=np.eye(3)
ORIGIN=np.array([-45.,0.,76.5])
LIMITS=np.asarray([(-3.1,3.1),(-.2,3.1),(0.,3.1),(-1.75,1.75),(-1.52,1.52),(-3.1,3.1)])
def link(pitch=0,yaw=0,roll=0):
    return Rotation.from_euler('ZYX',[90+yaw,pitch,roll],degrees=True).as_matrix()
def angles(r):
    y,x,z=r[:,1],r[:,0],r[:,2]
    if np.linalg.norm(x[:2])<.01746:
        return (90.,math.degrees(math.atan2(-y[1],-y[0])),0.)
    a,b,c=Rotation.from_matrix(r).as_euler('ZYX',degrees=True)
    return b,(a+90)%360-180,c
def pear_state(p,r,opening):
    xyz=WORLD@p*100-ORIGIN
    rpy=Rotation.from_matrix(WORLD@r@HAND).as_euler('xyz')
    return np.r_[xyz,rpy,100*max(0.,.11*opening-.02)]
def pear_pose(row):
    r=WORLD.T@Rotation.from_euler('xyz',row[3:6]).as_matrix()@HAND.T
    p=WORLD.T@(row[:3]+ORIGIN)/100
    grip=0. if row[6]<=.1 else min(1.,(row[6]+2.)/11.)
    return p,r,grip
def observe(chain,q):
    p,r,_=chain.compute(q[:6],TOOL)
    return p,r@MOUNT,float(q[6])
def measured(tcp,gap):
    r=matrix(tcp[3:7])
    return tcp[:3]+(TOOL-.12)*r[:,0],r@MOUNT,gap
def profile(n):
    t=np.arange(1,n+1,dtype=float)/n
    return t*t*(3.-2.*t)
def target(chain,q,p,r):
    """Find a continuous elbow branch, avoiding the singular home pose."""
    p=np.asarray(p);goal=r@MOUNT
    assert p.shape==(3,) and np.isfinite(p).all()
    best=None
    for init in (q,np.array([0.,1.4,1.1,-.4,0.,0.]),np.array([0.,1.8,1.2,.7,0.,0.])):
        a,dp,dr=chain.ik(p,goal,init,pad=TOOL,wt=.088,damping=.0006,max_iter=65)
        cost=dp+.09*dr
        if best is None or cost<best[0]:best=(cost,a,dp,dr)
        if dp<.0004 and dr<.005:break
    _,a,dp,dr=best
    if dp>.008 or dr>.1:raise ValueError('unreachable %.4f m %.3f rad'%(dp,dr))
    return a
def route(chain,q,p=None,r=None,opening=None,path='auto',speed=1):
    chain.lo,chain.hi=LIMITS.T.copy()
    q=np.asarray(q,float)
    start,base,g=observe(chain,q)
    p=np.array(p) if p is not None else start
    r=r if r is not None else base
    opening=g if opening is None else float(np.clip(opening,0,1))
    dist=np.linalg.norm(p-start);turn=angular(r@base.T);ang=np.linalg.norm(turn)
    assert 0<speed<=2
    n=max(3,math.ceil(1.5*max(dist/.012,ang/.092,abs(g-opening)*9)/speed))
    if dist<1e-6 and ang<1e-4:
        seq=[q[:6]]*n
    else:
        goal=target(chain,q[:6],p,r)
        n=max(n,math.ceil(1.5*max(abs(goal-q[:6]))/(.11*speed)))
        seq=[]
        if path!='swing':
            last=q[:6]
            for w in profile(n):
                rot=Rotation.from_rotvec(w*turn).as_matrix()@base
                x,dp,dr=chain.ik(start+w*(p-start),rot@MOUNT,last,pad=TOOL,damping=.0016,max_iter=14)
                if max(abs(x-last))>.19 or dp>.003 or dr>.04:
                    if path=='line':raise ValueError('blocked linear IK path')
                    seq=[];break
                seq.append(x);last=x
        if not seq:seq=q[:6]+np.outer(profile(n),goal-q[:6])
    grips=g+(opening-g)*np.minimum(np.arange(1,n+1)/min(12,n),1.)
    return np.c_[seq,grips]
def merge(q,plans,hold=2):
    start=np.asarray(q).reshape(2,7)
    n=max(len(x) for x in plans.values())
    out=[]
    for i in range(n+hold):
        pair=np.stack([plans[j][min(i,len(plans[j])-1)]if j in plans else start[j]for j in [0,1]])
        out.append(pair.ravel())
    return np.array(out)
