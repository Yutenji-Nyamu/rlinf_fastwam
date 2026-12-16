"""Dojo dual X5 control ablations. Keep the native interpolation, limit and substeps.

Test on CPU joint buffers only. Install once on a worker's robot manager after a
fresh reset, after the existing training optimizations. No global module changes.
"""
import numpy as np
import torch


def bind(manager,meta_type,mode):
    assert mode in ('read','pack','pair')
    robots=manager.robot_list
    assert len(robots)==2
    arms=[]
    for i,r in enumerate(robots):
        assert r.type=='target' and r.robot_type=='arm' and r.ee_type=='gripper'
        assert len(r.arm_joint_indices)==6 and len(r.gripper_joint_indices)==2
        arm=manager.robot_key[i]
        assert arm.data.joint_pos.device.type=='cpu' and arm.data.joint_pos.dtype==torch.float32
        arms.append((r,arm,manager.process_name(r.arm_name),manager.process_name(r.gripper_name)))
    def read(attr):
        def values(robot,env_idx_list=None):
            key=manager.robot_key[robots.index(robot)]
            matrix=key.data.joint_pos.detach().numpy()
            ids=getattr(robot,attr)
            out=dict.fromkeys(range(manager.num_envs))
            for i in out if env_idx_list is None else env_idx_list:
                out[i]=np.take(matrix[i],ids)
            return out
        return values
    manager.get_joint=read('arm_joint_indices')
    manager.get_end_effector_real_val=read('gripper_joint_indices')
    if mode=='read':return
    original=manager.control_robot
    ctrl=manager.control_manager
    next_pop=None
    if mode=='pair':
        pop=ctrl.pop
        def once(*args,**kwargs):
            nonlocal next_pop
            next_pop=pop(*args,**kwargs)
            return next_pop
        ctrl.pop=once
    def apply(meta_control_list=None):
        nonlocal next_pop
        sample=next_pop
        next_pop=None
        rows=[i for i,x in enumerate(meta_control_list) if isinstance(x,meta_type)]
        if not rows or any(type(meta_control_list[i])is not meta_type for i in rows):
            return original(meta_control_list)
        if sample is meta_control_list:
            # pop() updated prev_control with exactly this expanded MetaControl.
            # Only the immediately following write, before any sim_step, may use it.
            cmds=[ctrl.prev_control[i]for i in rows]
        else:
            cmds=[meta_control_list[i].get_action(manager,env_idx=i)for i in rows]
        ids=torch.tensor(rows,dtype=torch.int32,device='cpu')
        for r,arm,key,grip in arms:
            position=torch.as_tensor(np.asarray([c[key]['position'] for c in cmds],np.float32),device='cpu')
            speed=np.asarray([c[key]['velocity'] for c in cmds],np.float32)
            if speed.ndim==1:speed=np.repeat(speed[:,None],6,axis=1)
            velocity=torch.as_tensor(speed,device='cpu')
            jaw=torch.as_tensor(np.asarray([c[grip]['position'] for c in cmds],np.float32),device='cpu')
            arm.set_joint_position_target(position,joint_ids=r.arm_joint_indices,env_ids=ids)
            arm.set_joint_velocity_target(velocity,joint_ids=r.arm_joint_indices,env_ids=ids)
            arm.set_joint_position_target(jaw,joint_ids=r.gripper_joint_indices,env_ids=ids)
    manager.control_robot=apply
