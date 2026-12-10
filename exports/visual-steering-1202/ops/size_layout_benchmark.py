"""CPU-only comparison of fixed acceleration limits in the native trajectory solver."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from mplib.planner import Planner
from toppra.constraint import DiscretizationType, JointAccelerationConstraint
from size_official_cohort import B, save
from size_solver_cache import enable
from size_solver_replay import OLD

native=JointAccelerationConstraint.compute_constraint_params


@lru_cache(maxsize=16)
def layout(dof, limits):
    bounds=np.frombuffer(limits,dtype=np.float64).reshape(dof,2)
    single=np.vstack((np.eye(dof),-np.eye(dof)))
    matrix=np.zeros((4*dof,2*dof))
    matrix[:2*dof,:dof]=single
    matrix[2*dof:,dof:]=single
    bound=np.tile(np.r_[bounds[:,1],-bounds[:,0]],2)
    return matrix,bound


def reuse(self,path,gridpoints,*args,**kwargs):
    if self.discretization_type!=DiscretizationType.Interpolation or self.dof!=path.dof:
        return native(self,path,gridpoints,*args,**kwargs)
    n,d=len(gridpoints),path.dof
    a=path(gridpoints,order=1).reshape(n,d)
    b=path(gridpoints,order=2).reshape(n,d)
    ai=np.empty((n,2*d));bi=np.empty_like(ai)
    ai[:,:d]=a;ai[:-1,d:]=a[1:]+2*np.diff(gridpoints)[:,None]*b[1:];ai[-1,d:]=a[-1]
    bi[:,:d]=b;bi[:-1,d:]=b[1:];bi[-1,d:]=b[-1]
    f,g=layout(d,self.alim.tobytes())
    return ai,bi,np.zeros_like(ai),f.copy(),g.copy(),None,None


def main():
    enable()
    paths=[]
    for file in sorted(OLD.glob("seed-*/input-0000.npz"))[:12]:
        with np.load(file) as pack:
            commands=pack["actions"].astype(np.float64)
        paths.append([commands[i:i+2,k:k+6] for i in range(10) for k in (0,7)])
    limits=SimpleNamespace(joint_vel_limits=np.ones(6),joint_acc_limits=np.ones(6))
    def solve(items):
        digest=hashlib.sha256()
        for path in items:
            for item in Planner.TOPP(limits,path,1/250):digest.update(np.asarray(item).tobytes())
        return digest.hexdigest()
    timings={"native":[],"reuse":[]}
    reference=None
    for mode in ("native","reuse","reuse","native","reuse","native","native","reuse"):
        with patch.object(JointAccelerationConstraint,"compute_constraint_params",native if mode=="native" else reuse):
            start=time.monotonic()
            with ThreadPoolExecutor(max_workers=12) as pool:hashes=list(pool.map(solve,paths))
            timings[mode].append(time.monotonic()-start)
        if reference is None:reference=hashes
        if reference!=hashes:raise ValueError("Trajectory output changed")
    save(B/"public/size-layout-pairs.json",dict(paths=sum(map(len,paths)),workers=12,timings=timings,
         median={k:statistics.median(v) for k,v in timings.items()},trajectory_hashes=reference))


if __name__=="__main__":main()
