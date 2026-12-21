"""CPU test only. Tilt the wrist on blocked, elevated placements instead of immediate release."""
from chain110 import Tilt
from fixed_policy import Placement

class HighTilt(Tilt):
    def check(self,obs):
        delta=obs['xyz'][0]-obs['xyz'][1]
        if (self.open is None and self.reason!='relax' and self.i>=30 and obs['contacts'][0,0]==3
                and abs(delta[0])<.025 and -.035<delta[1]<.025 and .10<delta[2]<.24):
            self.release_path(obs,delta)
            return
        if self.reason=='relax' and self.i<self.knots[-1][0]:
            return
        super().check(obs)
