"""Bench-only drawer functions. Reuse the previous physical replay entry and approach."""
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from chain109 import main
from drawer_tools import may_open
from fixed_policy import Placement
from grasp110 import grasp_pose
from vision109 import grasp_pose as original_grasp

class Carry(Placement):
    def __init__(self, obs, origin, fk, solve, relax=True):
        super().__init__(obs, origin, fk, solve)
        self.lift = obs['xyz'][0, 2] - origin[0, 2]
        self.ramp = 1

    def release_path(self, obs, delta):
        """Unload the wrist and move the object just in front of center."""
        center = obs['left'].copy()
        center[:3] += [-delta[0], -.012-delta[1], .004]
        self.replan(obs, [6], [center], 'relax')

    def check(self, obs):
        obj, drawer = obs['xyz']
        d = obj - drawer
        held = obs['contacts'][0, 0] == 3
        last = self.knots[-1][0]
        if self.open is None:
            if may_open(obs) or (self.reason == 'relax' and self.i >= last+3
                    and held and max(abs(d[:2])) < .035 and .01 < d[2] < .20):
                self.open = self.i + 1
            elif held and obs['blocked']:
                if ((self.revision is None or self.reason == 'side' and self.i >= last)
                        and self.i >= 35 and abs(d[0]) < .025 and -.03 < d[1] < .025
                        and .11 < d[2] < .20):
                    self.release_path(obs, d)
                elif (self.revision is None and len(self.knots) > 2 and self.i >= 15
                        and d[0] < -.10 and abs(d[0]-self.history[-5][0]) < .015):
                    # A stall may begin after step 15. Permit one detour and a later release.
                    front = obs['left'].copy()
                    front[1] -= d[1] + .18
                    front[2] += max(0., .20-d[2])
                    dest = obs['left'].copy()
                    dest[:3] += drawer-obj+[0., 0., .085]
                    cross = front.copy()
                    cross[0] = dest[0]
                    over = dest.copy()
                    over[2] = front[2]
                    self.replan(obs, [10, 26, 36, 46], [front, cross, over, dest], 'side')
        self.history.append((float(d[0]), float(obj[2])))


class Tilt(Carry):
    def release_path(self, obs, delta):
        """Rotate about the held object, then lower it. Keep the gripper closed."""
        now = obs['left']
        obj, drawer = obs['xyz']
        a = Rotation.from_rotvec([np.deg2rad(12), 0, 0])
        pose = now.copy()
        pose[3:] = np.roll((a*Rotation.from_quat(np.roll(now[3:], -1))).as_quat(), 1)
        q = obs['L']
        self.knots = [(self.i, q)]
        for dt, h in ((10, max(.180, delta[2])), (24, .090)):
            pose[:3] = drawer+[0., -.012, h]+a.apply(now[:3]-obj)
            q = self.solve('left', pose, q)
            self.knots.append((self.i+dt, q))
        self.revision = self.i + 1
        self.reason = 'relax'


class SelectiveTilt(Tilt):
    def release_path(self, obs, delta):
        if self.lift < .110 and abs(delta[0]) < .010 and delta[2] < .185:
            super().release_path(obs, delta)
        else:
            Carry.release_path(self, obs, delta)


if __name__ == '__main__':
    mode = sys.argv.pop(5)
    pose, controller = {'center': (grasp_pose, Carry), 'tilt_old': (original_grasp, Tilt),
                        'guard': (grasp_pose, SelectiveTilt)}[mode]
    sys.argv.insert(5, 'lift')
    main(pose, controller)
