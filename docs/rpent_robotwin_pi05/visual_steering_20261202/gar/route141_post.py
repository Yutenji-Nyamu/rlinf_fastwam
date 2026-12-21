"""Diagnostic only. Continue the CPU simulator after the official stopping instant."""
import numpy as np

def postcheck(ep,sim,arm):
    task=ep.task
    contact=sim['touched'](task,[task.object,task.cabinet])
    def snapshot():
        obj,drawer=sim['points'](task)
        cmd=ep.env._robot_state(ep.sub)
        return dict(touch=int(contact()[0,0]),inside=bool(task.check_success()),
                    tip_z=round(1000*float(cmd['left_tcp_pose'][2]),2),
                    offset_mm=(1000*(obj-drawer)).round(2).tolist())
    out=dict(initial=snapshot())
    def lift(mm,n):
        target=np.array(task.robot.get_left_tcp_pose())
        target[2]+=mm*.001
        joints=np.asarray(task.robot.get_left_arm_real_jointState()[:6],float)
        goal=arm.solve(target,joints)
        if goal is None:return dict(stop='unreachable')
        for i in range(1,n+1):
            f=i/n
            cmd=joints+(goal-joints)*(3-2*f)*f*f
            task.robot.set_arm_joints(cmd,np.zeros(6),'left')
            task.robot.set_gripper(1.,'left')
            task.scene.step()
        for _ in range(200):
            task.robot.set_gripper(1.,'left')
            task.scene.step()
        return snapshot()
    out['raise30']=lift(30,150)
    if 'stop' not in out['raise30']:out['raise60']=lift(30,150)
    return out
