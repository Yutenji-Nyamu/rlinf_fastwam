"""Independent case checks after the five paired full runs. No episode-ID logic in the controller."""
from chain109 import Release
from drawer_tools import may_open
from scipy.spatial.transform import Rotation
import numpy as np


class Persistent(Release):
    """Also test the lateral stall rule after step 15 and allow a second detour."""
    def check(self,obs):
        """Observe after i executed steps, then decide the next command."""
        obj,drawer=obs['xyz']
        d=obj-drawer
        now=obs['left']
        if self.open is None and may_open(obs):
            self.open=self.i+1
        if (self.open is None and self.reason=='relax' and self.i>=self.knots[-1][0]+3
            and obs['contacts'][0,0]==3 and max(abs(d[:2]))<.035 and .01<d[2]<.20):
            self.open=self.i+1
        if (self.open is None and (self.revision is None or self.reason=='side' and self.i>=self.knots[-1][0]) and self.i>=35
            and obs['contacts'][0,0]==3 and obs['blocked']
            and abs(d[0])<.025 and -.03<d[1]<.025 and .11<d[2]<.20):
            center=now.copy()
            center[:3]+=[-d[0],-.012-d[1],.004]
            self.replan(obs,[6],[center],'relax')
        if (self.open is None and self.revision is None and len(self.knots)>2
                and obs['blocked'] and obs['contacts'][0,0]==3):
            # First test after five steps of lateral travel.
            if self.i>=15 and d[0]<-.10 and abs(d[0]-self.history[-5][0])<.015:
                front=now.copy()
                front[1]-=d[1]+.18
                front[2]+=max(0.,.20-d[2])
                dest=now.copy()
                dest[:3]+=drawer-obj+[0.,0.,.085]
                cross=front.copy()
                cross[0]=dest[0]
                over=dest.copy()
                over[2]=front[2]
                self.replan(obs,[10,26,36,46],[front,cross,over,dest],'side')
            elif (self.i>=self.knots[-1][0]+3 and abs(obj[2]-self.history[-3][1])<.003
                  and np.max(np.abs(d[:2]))<.025 and d[2]>=.12):
                front=now.copy()
                front[1]-=.055
                drop=now.copy()
                drop[:3]+=drawer-obj+[0.,-.033,.085]
                dest=drop.copy()
                dest[1]+=.033
                self.replan(obs,[6,15,21],[front,drop,dest],'down')
        self.history.append((float(d[0]),float(obj[2])))


def shift(tip, xyz_mm=(0,0,0), yaw_deg=0):
    pose=np.array(tip,float)
    rot=Rotation.from_rotvec([0.,0.,np.deg2rad(yaw_deg)])*Rotation.from_quat(np.roll(pose[3:],-1))
    pose[3:]=np.roll(rot.as_quat(),1)
    pose[:3]+=np.array(xyz_mm)/1000
    return pose


def verify(controller, obs, k, previous):
    """Optional check. After an open command, do both fingers still move with the object?"""
    if controller.open and k>=controller.open+8 and previous is None and obs['contacts'][0,0]==3:
        pose=obs['left'].copy()
        pose[1]-=.044
        pose[2]+=.016
        q1=controller.solve('left',pose,obs['L'])
        previous=(k,np.linspace(obs['L'],q1,11))
    return previous
