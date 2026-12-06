"""Use the installed RoboTwin expert's object geometry and action constructors during offline recovery."""
import json
import numpy as np


def native_scene(task):
    from robots.robotwin.scene_points import capture_scene_points
    scene=json.loads(capture_scene_points(task).tobytes())
    for name,actor in scene_actors(task):
        if name not in scene:
            pose=actor.get_pose()
            scene[name]=dict(pose_wxyz=[*map(float,pose.p),*map(float,pose.q)],points={})
    return scene


def scene_actors(task):
    for attr,value in vars(task).items():
        if attr.startswith('_') or attr in ('wall','table','scene','robot','camera','viewer'):continue
        items=value.items() if isinstance(value,dict) else enumerate(value) if isinstance(value,(list,tuple)) else [(None,value)]
        for index,actor in items:
            key=attr if index is None else f'{attr}[{index}]'
            if callable(getattr(actor,'get_pose',None)):yield key,actor


def native_actor(task,name):
    for key,actor in scene_actors(task):
        if name==key:return actor
    raise ValueError(f'No native task actor named {name!r}')


def native_finger_contacts(task,name,arm):
    if arm not in ('left','right'):raise ValueError('Expected left or right arm')
    obj=native_actor(task,name)
    entity=getattr(obj,'actor',obj)
    fingers=[joint[0].child_link.entity for joint in getattr(task.robot,arm+'_gripper')]
    touched=set()
    for contact in task.scene.get_contacts():
        if not len(contact.points):continue
        a,b=(body.entity for body in contact.bodies)
        other=b if a==entity else a if b==entity else None
        for i,finger in enumerate(fingers):
            if finger==other:touched.add(i)
    return dict(contacting_fingers=len(touched),bilateral=len(touched)>=2)


def native_stage(task,arm,action,actor=None,target_actor=None,target_point=None,target_pose=None,options=None):
    from robotwin.envs.utils import ArmTag
    if arm not in ('left','right'):raise ValueError('Expected left or right arm')
    tag=ArmTag(arm)
    options=dict(options or {})
    if action=='grasp_actor':
        _,moves=task.grasp_actor(native_actor(task,actor),arm_tag=tag,**options)
    elif action=='place_actor':
        if (target_actor is None)==(target_pose is None):
            raise ValueError('Specify the native target actor or a world target pose')
        if target_actor is not None:
            target=native_actor(task,target_actor)
            if target_point is None:
                pose=target.get_pose()
                target_pose=[*pose.p,*pose.q]
            else:target_pose=target.get_functional_point(target_point)
        _,moves=task.place_actor(native_actor(task,actor),arm_tag=tag,target_pose=target_pose,**options)
    elif action in ('move_by_displacement','back_to_origin','open_gripper','close_gripper'):
        _,moves=getattr(task,action)(arm_tag=tag,**options)
    else:raise ValueError(f'Unsupported official stage {action!r}')
    if not moves:raise RuntimeError(f'The native expert produced no actions for {action}')
    result=[]
    for move in moves:
        if move.action=='move':
            pose=np.asarray(move.target_pose,dtype=float)
            if pose.shape!=(7,) or not np.isfinite(pose).all():raise ValueError('Invalid native expert pose')
            result.append(dict(kind='move',pose=pose.tolist(),constraint=move.args.get('constraint_pose')))
        else:
            val=float(move.target_gripper_pos)
            if not 0<=val<=1:raise ValueError('Invalid native gripper command')
            result.append(dict(kind='grip',value=val))
    return result


def run_expert_stage(primitive,arm,action,**kwargs):
    call=primitive.env._client.call
    moves=call('recovery.expert_stage',kwargs=dict(arm=arm,action=action,**kwargs),timeout_s=120)
    log=[]
    for move in moves:
        if move['kind']=='grip':
            out=primitive.set_gripper(arm=arm,val=move['value'],steps=10).data
        elif move.get('constraint') is None:
            pose=move['pose']
            out=primitive.move_to(arm=arm,xyz=pose[:3],quat=pose[3:],substeps=0).data
        else:
            planned=call('recovery.constrained_path',kwargs=dict(arm=arm,pose=move['pose'],constraint=move['constraint']),timeout_s=120)
            if planned['status']!='Success' or not len(planned.get('positions',[])):
                return dict(completed=False,reason='plan_failed',executed=log,plan_status=planned['status'])
            updates=[dict(arm=arm,arm_qpos=q) for q in planned['positions']]
            execution=primitive.apply_qpos_updates(updates)
            count=int(execution['executed_actions'])
            primitive.native_actions+=count
            out=primitive._completion(requested=len(updates),executed=count,status=execution['episode_status'])
        log.append(dict(kind=move['kind'],stop_reason=out.get('stop_reason'),steps=out.get('executed_steps',0)))
        if primitive.status()['eval_success']:return dict(completed=True,native_success=True,executed=log)
        if out.get('stop_reason')!='completed':return dict(completed=False,reason=out.get('stop_reason'),executed=log)
    return dict(completed=True,native_success=False,executed=log)
