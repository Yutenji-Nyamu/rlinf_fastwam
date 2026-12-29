"""One RT2 scene in a single X186 client. Reuse an actual solve only if
the initial joint vector and requested EE target match byte for byte.
"""
from collections import Counter
import time
import numpy as np

class ScenePlans:
    def __init__(self,t,seed):
        self.scene=(t,seed)
        self.seen={}
        self.stats=Counter()
        self.last=time.monotonic()

    def record(self,kind,start):
        # A completed path is useful progress even in a long branch replay.
        # Never hide a stalled solver with a periodic background heartbeat.
        now=time.monotonic()
        self.stats[kind]+=1
        self.stats[kind+'_seconds']+=now-start
        if now-self.last>=60:
            self.last=now
            print('ee-plans',*self.scene,dict(self.stats),flush=True)

    def bind(self,task,t,seed):
        assert self.scene==(t,seed)
        if getattr(task,'_exact186',None) is self:return
        robot=task.robot
        def bind_one(side):
            original=getattr(robot,side+'_plan_path')
            def solve(target,constraint_pose=None,use_point_cloud=False,use_attach=False,last_qpos=None):
                start=time.monotonic()
                if constraint_pose is not None or use_point_cloud or use_attach:
                    self.stats['other']+=1
                    return original(target,constraint_pose,use_point_cloud,use_attach,last_qpos)
                q=getattr(robot,side+'_entity').get_qpos() if last_qpos is None else last_qpos
                key=(side, *((arr.dtype.str,arr.shape,arr.tobytes()) for arr in (np.asarray(q),np.asarray(target))))
                if key not in self.seen:
                    r=original(target) if last_qpos is None else original(target,last_qpos=last_qpos)
                    self.seen[key]={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in r.items()}
                    self.record('solved',start)
                    return r
                r={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in self.seen[key].items()}
                self.record('replayed',start)
                return r
            setattr(robot,side+'_plan_path',solve)
        for side in ('left','right'):bind_one(side)
        task._exact186=self
        # Existing drawer forecast RPC uses both original and explicit start vectors.
        task._ee185=self.seen
