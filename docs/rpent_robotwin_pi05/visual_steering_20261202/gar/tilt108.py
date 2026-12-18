"""Variant for the descent diagnostic. Unchanged entry predicate and arm dynamics."""
import numpy as np
from fixed_policy import Placement
from action_bridge import Target
from drawer_tools import place_from_centers


class Tilted(Placement):
    def replan(self,obs,times,waypoints,reason):
        targets=[Target('left',dt,tuple(w))for dt,w in zip(times,waypoints)]
        q=obs['L']
        knots=[(self.i,q)]
        computed=place_from_centers(targets,obs,self.fk)
        if reason=='down':
            from scipy.spatial.transform import Rotation
            desired=Rotation.from_rotvec([.46,0,0])*Rotation.from_quat(np.roll(obs['left'][3:],-1))
            local=Rotation.from_quat(np.roll(obs['left'][3:],-1)).inv().apply(obs['xyz'][0]-obs['left'][:3])
            adjusted=[]
            for i,g in enumerate(computed):
                a=np.asarray(g.pose)
                r=Rotation.from_quat(np.roll(a[3:],-1))
                if i>=1:
                    a=np.r_[a[:3]+r.apply(local)-desired.apply(local),np.roll(desired.as_quat(),1)]
                adjusted.append(Target("left",g.step,tuple(a)))
            computed=adjusted
        for g in computed:
            q=self.solve('left',g.pose,q)
            if np.linalg.norm(self.fk('left',q)[:3]-g.pose[:3])>=.001:
                raise ValueError("unreachable detour")
            knots.append((self.i+g.step,q))
        self.knots=knots
        self.revision=self.i+1
        self.reason=reason
