"""Reconstruct a live prefix, pass *one* model proposal into block(), then execute on a fresh CPU scene."""
from route141_native import block
from route141_replay import recover
from planner119 import Arm
from cabinet_slots import handle_position
import numpy as np

def check(sim,clock,cal,factory,past,proposed):
    ep=factory()
    task=ep.task
    arm=Arm(task.robot,'left')
    start=sim['points'](task).copy()
    contact=sim['touched'](task,[task.object,task.cabinet])
    states=[]
    commands=[]
    def sample():
        s=ep.env._robot_state(ep.sub)
        bits=contact()
        states.append(np.r_[sim['points'](task).ravel(),s['left_tcp_pose'][:3],s['right_tcp_pose'][:3],
                            s['left_gripper'],s['right_gripper'],handle_position(task),
                            bits[0,0],bits[1,1]])
        commands.append(np.asarray(s['qpos_target14']).copy())
    sample()
    for command in past:
        task.take_action(command.astype(float,copy=True),action_type='qpos')
        sample()
    h=np.array(commands)
    h[1:,6]=past[:,6]
    ticket=block(clock,factory,sim,past,h,np.array(states),proposed,cal)
    if ticket['route'] in ('continue','review'):return dict(decision=ticket)
    for command in proposed[:ticket['cut']-len(past)]:
        task.take_action(command.astype(float,copy=True),action_type='qpos')
    replay=recover(ep,sim,arm,start,ticket,cal,proposed,ticket.get('axis','x'),ticket.get('tilt',False))
    return dict(decision=ticket,result=replay)
