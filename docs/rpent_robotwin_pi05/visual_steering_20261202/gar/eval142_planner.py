"""Causal semantic guidance only. The model owns every issued action."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from cabinet_route112 import pull_alert
from cabinet_slots import handle_position,touched
import planner119 as base
from pose141 import cube_align
import route140 as route


@lru_cache(maxsize=1)
def clock():
    with np.load(Path(__file__).with_name('eval142clock.npz')) as ref:
        return route.Clock([(ref[f'q{i}'],ref[f'w{i}'],json.loads(str(ref[f's{i}'])))
                            for i in range(34)])


class Planner:
    def __init__(self,ep):
        self.ep=ep
        self.points=None
        self.q=[]
        self.w=[]
        self.phase='reset'
        self.closed_y=None
        self.ever_open=False

    def record(self,state,action,xyz):
        """One snapshot per executed command. Never advance or replay the scene."""
        if self.points is None:
            return
        raw=np.array(state['qpos_target14'],float)
        if action is not None:
            raw[6]=action[6]
        self.q.append(raw)
        c=self.contact()
        self.w.append(np.r_[xyz.ravel(),state['left_tcp_pose'][:3],state['right_tcp_pose'][:3],
                            state['left_gripper'],state['right_gripper'],xyz[1]+self.bar,c[0,0],c[1,1]])
        if state['right_gripper']>.5:
            self.closed_y=None
        elif self.closed_y is None:
            self.closed_y=state['right_tcp_pose'][1]
        self.ever_open |= bool(self.origin[1,1]-xyz[1,1]>=.125)

    def plan(self,observation,budget):
        if not budget:
            return route.pack('free',0,[])
        state=observation['robot_state']
        task=self.ep.task
        if self.points is None:
            assert self.ep.step==0
            self.left=base.Arm(task.robot,'left')
            head=observation['views']['head']['rgb']
            raw=base.anchors(self.left,base.Arm(task.robot,'right'),self.ep.meta,head)
            self.points=cube_align(self.left,head,self.ep.meta,raw,self.ep.goal)
            self.origin=base.centers(task)
            self.quat=task.object.get_pose().q.copy()
            self.contact=touched(task,[task.object,task.cabinet])
            self.bar=handle_position(task)-self.origin[1]
            self.record(state,None,self.origin)
        w,q=np.asarray(self.w),np.asarray(self.q)
        assert len(w)==self.ep.step+1
        obs=base.feedback(task,state)
        alarm='empty_pull' if pull_alert(self.origin[1,1],self.ever_open,obs['xyz'],state,
                          w[-1,17:],self.closed_y) else None
        def resolve(role):
            if role!='place':
                return self.points[role]
            try:
                _,targets=base.transfer(self.ep.step,obs,self.origin,self.left,self.points)
            except ValueError as exc:
                if str(exc)!='point unreachable':
                    raise
                return None
            return next((v for t,r,v in targets if r=='place'),None)
        plan=route.plan(clock(),q,w,budget,resolve,alarm=alarm)
        # Never send reset-grasp targets until opening has actually happened.
        if (self.phase=='reacquire' and w[-1,12]>.5 and w[-1,17]!=3 and
                self.points['pick'] is not None):
            initial=self.left.fk(self.points['pick'])
            update=route.reobserve(self.left,q[-1],np.array(obs['left'],float),w[-1,:3],
                                  initial[2]-self.origin[0,2],budget,pick_rotation=initial[3:],
                                  old_quat=self.quat,new_quat=task.object.get_pose().q)
            plan.update(update)
            plan['progress_pct']=min(plan['progress_pct'],round(clock().anchor['approach'],2))
        self.phase=plan['phase']
        return plan
