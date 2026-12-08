"""Use the installed RoboTwin expert's object geometry and action constructors during offline recovery."""
import numpy as np

# RoboTwin 11702113, envs/stamp_seal.py. The installed release still uses 0.10 m.
STAMP_PLACEMENT_PRE_DIS = 0.03


# These installed play_once methods each grasp one object and call place_actor once.
# Their target may be a functional point, a constrained strike, or a relative position.
SINGLE_OBJECT_PLACEMENT=frozenset("""
adjust_bottle beat_block_hammer move_can_pot move_pillbottle_pad move_stapler_pad
place_a2b_left place_a2b_right place_container_plate place_empty_cup place_fan
place_mouse_pad place_object_scale place_object_stand place_phone_stand place_shoe
rotate_qrcode stamp_seal
""".split())


class _PlacementReached(Exception):
    def __init__(self,actor,arm,target_pose,options):
        self.actor,self.arm,self.target_pose,self.options=actor,str(arm),target_pose,options


class _PlacementView:
    """Evaluate the installed task's target calculation with motion disabled."""
    def __init__(self,task):
        self.__dict__.update(vars(task))

    @staticmethod
    def move(*args,**kwargs):pass
    grasp_actor=move
    move_by_displacement=move
    close_gripper=move
    open_gripper=move

    @staticmethod
    def place_actor(actor,arm_tag,target_pose,**options):
        raise _PlacementReached(actor,arm_tag,target_pose,options)


def official_held_placement(task,task_name):
    if task_name not in SINGLE_OBJECT_PLACEMENT:return None
    try:
        type(task).play_once(_PlacementView(task))
    except _PlacementReached as stage:
        actor=next((name for name,obj in scene_actors(task) if obj is stage.actor),None)
        if actor is None or not native_finger_contacts(task,actor,stage.arm)['holding_contact']:return None
        pose=stage.target_pose
        if hasattr(pose,'p') and hasattr(pose,'q'):pose=[*pose.p,*pose.q]
        pose=np.asarray(pose,dtype=float)
        if pose.shape not in ((3,),(7,)) or not np.isfinite(pose).all():
            raise ValueError(f'Unexpected target pose in {task_name}.play_once')
        if task_name == 'stamp_seal':
            stage.options['pre_dis'] = STAMP_PLACEMENT_PRE_DIS
        return dict(arm=stage.arm,action='place_actor',actor=actor,target_pose=pose.tolist(),options=stage.options)
    return None


def native_scene(task):
    scene={}
    for name,actor in scene_actors(task):
        pose=actor.get_pose()
        points={}
        scene[name]=dict(pose_wxyz=[*map(float,pose.p),*map(float,pose.q)],points=points)
        config = getattr(actor, "config", {})
        if not isinstance(config,dict):continue
        # Actor and ArticulationActor expose different native field names for the same roles.
        roles=getattr(actor,'POINTS',{'contact':'contact_points_pose','target':'target_pose',
                                      'functional':'functional_matrix','orientation':'orientation_point'})
        for role,field in roles.items():
            descriptions=config.get(field)
            if descriptions is None:continue
            # RoboTwin bottle assets store one orientation transform directly,
            # whereas contact and functional points are lists of transforms.
            if role == 'orientation' and np.shape(descriptions) == (4, 4):
                local = np.array(descriptions, dtype=float, copy=True)
                local[:3, 3] *= np.asarray(config['scale'], dtype=float)
                xyz = (pose.to_transformation_matrix() @ local)[:3, 3]
                if np.isfinite(xyz).all():
                    points['orientation:0'] = xyz.tolist()
                continue
            for index,description in enumerate(descriptions):
                try:
                    point=(actor.get_contact_point(index) if role=='contact'
                           else actor.get_point(role,index,'list'))
                except (ValueError,TypeError,IndexError):
                    # Some assets store integer matrices. Articulated geometry uses the named link frame.
                    reference=actor
                    if isinstance(description,dict):
                        reference=actor.link_dict[description['base']]
                        description=description['matrix']
                    local=np.array(description,dtype=float,copy=True)
                    if local.shape!=(4,4):continue
                    local[:3,3]*=np.asarray(config['scale'],dtype=float)
                    point=(reference.get_pose().to_transformation_matrix()@local)[:3,3]
                if point is not None and np.isfinite(point[:3]).all():
                    points[f'{role}:{index}']=list(map(float,point[:3]))
    return scene


def scene_actors(task):
    for attr,value in vars(task).items():
        if attr.startswith('_') or attr in ('wall','table','scene','robot','camera','viewer','direction_light_lst','point_light_lst'):continue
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
    entities=([link.entity for link in entity.get_links()] if callable(getattr(entity,'get_links',None)) else [entity])
    fingers=[joint[0].child_link.entity for joint in getattr(task.robot,arm+'_gripper')]
    touched=set()
    for contact in task.scene.get_contacts():
        if not len(contact.points):continue
        a,b=(body.entity for body in contact.bodies)
        other=b if a in entities else a if b in entities else None
        for i,finger in enumerate(fingers):
            if finger==other:touched.add(i)
    jaw_open = bool(getattr(task.robot, f"is_{arm}_gripper_open")())
    return dict(contacting_fingers=len(touched), bilateral=len(touched)>=2,
                holding_contact=len(touched)>=2 and not jaw_open)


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
    from rpent.utils.rpc.rpc_client import RpcError

    call=primitive.env._client.call
    try:
        moves=call('recovery.expert_stage',kwargs=dict(arm=arm,action=action,**kwargs),timeout_s=120)
    except RpcError as error:
        # The official grasp constructor can return an empty pose before it issues the first move.
        if action != 'grasp_actor' or str(error) != 'recovery.expert_stage: target_pose cannot be None for move action.':
            raise
        return dict(completed=False, reason='grasp_pose_unavailable', arm=arm, actor=kwargs.get('actor'),
                    contact_point_id=(kwargs.get('options') or {}).get('contact_point_id'), executed=[], executed_steps=0)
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
