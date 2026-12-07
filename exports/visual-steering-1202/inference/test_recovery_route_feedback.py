import json
from natural_failure_pipeline import recovery_feedback,recovery_infrastructure_error,teacher_route_unavailable


def test_single_orientation_transform_keeps_both_bottle_inventories():
    import numpy as np
    from types import SimpleNamespace as S
    from expert_stages import native_scene
    world=np.eye(4);world[:3,3]=[.1,.2,.8]
    local=np.eye(4);local[1,3]=2.
    pose=S(p=world[:3,3],q=[1,0,0,0],to_transformation_matrix=lambda:world)
    def get_point(role,index,_):
        assert role=='functional'
        return [.1,.2,.8,1,0,0,0]
    bottle=S(get_pose=lambda:pose,get_point=get_point,config={'scale':[.2,.2,.2],
             'orientation_point':local.tolist(),'functional_matrix':[np.eye(4).tolist()]})
    scene=native_scene(S(bottle1=bottle,bottle2=bottle))
    for name in ('bottle1','bottle2'):
        assert np.allclose(scene[name]['points']['orientation:0'],[.1,.6,.8])
        assert np.allclose(scene[name]['points']['functional:0'],[.1,.2,.8])


def test_recorded_teacher_can_read_native_helpers_as_motion_data(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from behavior_recovery_smoke import run_teacher
    pose = [0.1, 0.2, 0.75, 1, 0, 0, 0]
    scene = {'pillbottle': {'pose_wxyz': pose, 'points': {'functional:0': pose[:3]}}}
    def rpc(method, **kwargs):
        return scene if method == 'recovery.expert_scene' else {'holding_contact': True}
    primitive = SimpleNamespace(env=SimpleNamespace(_client=SimpleNamespace(call=rpc)),
                                status=lambda: {'eval_success': False}, move_to=lambda **kwargs: None)
    (tmp_path/'run.json').write_text(json.dumps({'task_name': 'move_pillbottle_pad'}))
    program = tmp_path/'teacher.py'
    program.write_text("def recover(p):\n"
                       "    scene = p.expert_scene().data\n"
                       "    assert scene['pillbottle']['pose'] == scene['pillbottle']['pose_wxyz']\n"
                       "    assert p.finger_contacts('pillbottle', 'right').data['holding_contact']\n"
                       "    assert not p.status().data['eval_success']\n"
                       "    return p.run_expert_stage('right', 'grasp_actor', actor='pillbottle').data\n")
    monkeypatch.setattr('expert_stages.run_expert_stage', lambda *args, **kwargs: {'completed': True, 'executed': []})
    result=json.loads(json.dumps(run_teacher(program, primitive)))
    assert result == {'completed': True, 'executed': [], 'grasp_contact': {'arm':'right','actor':'pillbottle','holding_contact':True}}
    assert recovery_feedback(tmp_path, {})['last_completed_grasp_contact'] == result['grasp_contact']
    assert 'pose' not in scene['pillbottle']
    assert type(primitive.status()) is dict


def test_place_stops_only_after_two_zero_contact_readings(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from behavior_recovery_smoke import run_teacher

    (tmp_path/'run.json').write_text('{"task_name":"move_pillbottle_pad"}')
    script = tmp_path/'teacher.py'
    script.write_text("def recover(p):\n    p.run_expert_stage('right','grasp_actor',actor='pillbottle')\n"
                      "    return p.run_expert_stage('right','place_actor',actor='pillbottle',target_actor='pad')\n")
    for readings, expect_place in [([0, 0], False), ([0, 1], True), ([1], True)]:
        counts = iter(readings)
        stages = []
        def stage(primitive, arm, action, **kwargs):
            stages.append(action)
            return {'completed': True}
        def contact(method, **kwargs):
            return {'contacting_fingers': next(counts)}
        monkeypatch.setattr('expert_stages.run_expert_stage', stage)
        primitive = SimpleNamespace(status=lambda: {'eval_success': False}, move_to=lambda **kwargs: None,
                                    env=SimpleNamespace(_client=SimpleNamespace(call=contact)))
        result = run_teacher(script, primitive)
        assert ('place_actor' in stages) is expect_place
        assert result['completed'] is expect_place
        if not expect_place:
            assert recovery_feedback(tmp_path, {})['last_rejected_motion']['reason'] == 'object_not_held'


def test_official_grasp_without_a_pose_reaches_the_next_teacher(tmp_path):
    from types import SimpleNamespace
    import pytest
    from behavior_recovery_smoke import run_teacher
    from rpent.utils.rpc.rpc_client import RpcError

    error = 'target_pose cannot be None for move action.'
    def failed_plan(method, **kwargs):
        raise RpcError(method, error)
    primitive = SimpleNamespace(env=SimpleNamespace(_client=SimpleNamespace(call=failed_plan)),
                                status=lambda: {'eval_success': False}, move_to=lambda **kwargs: None)
    program = tmp_path/'teacher.py'
    (tmp_path/'run.json').write_text('{"task_name": "move_pillbottle_pad"}')
    program.write_text("def recover(p):\n    return p.run_expert_stage('left', 'grasp_actor', actor='pillbottle')\n")
    result = run_teacher(program, primitive)
    assert not result['completed'] and result['executed_steps'] == 0
    feedback = recovery_feedback(tmp_path, {})['last_rejected_motion']
    assert (feedback['reason'], feedback['arm'], feedback['actor']) == ('grasp_pose_unavailable', 'left', 'pillbottle')
    error = 'HTTP request failed: timed out'
    with pytest.raises(RpcError, match='timed out'):
        run_teacher(program, primitive)
    assert recovery_feedback(tmp_path, {})['last_rejected_motion']['reason'] == 'grasp_planning_timeout'


def test_recorded_terminal_requires_replayed_prefix_and_real_successful_teacher_action(tmp_path, monkeypatch):
    from pathlib import Path
    import pytest
    from behavior_recovery_smoke import teacher_goal_recorded
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'ops'))
    from reconcile_teacher_contract import retained_from_raw
    run=tmp_path/'recovery-02'
    policy=tmp_path/'policy'
    policy.mkdir()
    (policy/'collection.json').write_text(json.dumps({'policy_actions':5,'policy_status':{'eval_success':False}}))
    run.mkdir()
    (run/'ready-for-teacher.json').write_text(json.dumps({'episode_status':{'eval_success':False,'actual_seed':12,'take_action_cnt':1}}))
    (run/'error.json').write_text(json.dumps({'error':"AttributeError: 'dict' object has no attribute 'data'"}))
    paths=[]
    for count,phase in enumerate(('prefix_replay','teacher')):
        folder=run/'native_steps'/phase
        folder.mkdir(parents=True)
        (folder/'frame.npz').touch()
        record=dict(before_action_count=count,phase=phase,arrays='frame.npz',
                    episode_status=dict(actual_seed=12,take_action_cnt=count+1,eval_success=False))
        paths.append(folder/'steps.jsonl')
        paths[-1].write_text(json.dumps(record)+'\n')
    assert not teacher_goal_recorded(run)
    assert retained_from_raw(tmp_path,run,{'seed':12}) is None
    record['episode_status']['eval_success']=True
    paths[-1].write_text(json.dumps(record)+'\n')
    assert teacher_goal_recorded(run)
    assert retained_from_raw(tmp_path,run,{'seed':12})['observed_corrections']==1
    paths[0].write_text('')
    with pytest.raises(ValueError, match='Inconsistent physical step'):
        retained_from_raw(tmp_path,run,{'seed':12})

def test_separate_budget_starts_with_issued_code_and_real_corrective_actions(tmp_path):
    import os
    from natural_failure_pipeline import corrective_time_remaining
    assert corrective_time_remaining(tmp_path,1500,2000)==0
    program=tmp_path/'teacher_program.executed.json'
    program.write_text('{}')
    os.utime(program,(1200,1200))
    assert corrective_time_remaining(tmp_path,1500,2000)==0
    actions=tmp_path/'native_steps/teacher/steps.jsonl'
    actions.parent.mkdir(parents=True)
    actions.write_text('{}\n')
    assert corrective_time_remaining(tmp_path,1500,2000)==700
    assert corrective_time_remaining(tmp_path,1500,2701)==0
    assert corrective_time_remaining(tmp_path,1500,1100)==1500

def test_mug_uses_native_functional_points_and_both_alignment_poses():
    from contextlib import nullcontext
    from types import SimpleNamespace
    import pytest
    from robots.robotwin.env_server import RoboTwinEnvFacade
    mug=SimpleNamespace(get_functional_point=lambda i:[.08,.12,.91,1,0,0,0],get_pose=lambda:SimpleNamespace(p=[.1,.1,.9]))
    rack=SimpleNamespace(get_functional_point=lambda i:[.2,.2,.95,1,0,0,0],get_pose=lambda:SimpleNamespace(p=[0,.1,.8]))
    calls=[]
    def native_pose(actor,pre_dis,**options):
        calls.append((actor,pre_dis,options))
        return [pre_dis,0,.9,1,0,0,0]
    task=SimpleNamespace(mug=mug,rack=rack,plan_success=True,get_place_pose=native_pose,is_right_gripper_open=lambda:False)
    facade=SimpleNamespace(_env=SimpleNamespace(_sub_env=lambda _:SimpleNamespace(lock=nullcontext(),task=task)),_metadata={'task_name':'hanging_mug'})
    reading=RoboTwinEnvFacade.recovery_goal_outcome(facade)
    assert reading['target_minus_handle_xy_mm']==pytest.approx([20,30])
    assert reading['handle_height_mm']==pytest.approx(910) and not reading['right_gripper_open']
    poses=RoboTwinEnvFacade.mug_hang_poses(facade)
    assert [poses['approach'][0],poses['seat'][0]]==[.05,-.05]
    assert [c[1] for c in calls]==[.05,-.05]
    assert all(c[0] is mug and c[2]==dict(arm_tag='right',target_pose=rack.get_functional_point(0),functional_point_id=0,constrain='align',pre_dis_axis='fp') for c in calls)

def test_env_reset_timeout_before_first_robot_action_is_infrastructure(tmp_path):
    (tmp_path/'error.json').write_text(json.dumps({'error':'RuntimeError: [env] wait / client connect failed: env.reset: HTTP request failed: timed out'}))
    assert recovery_infrastructure_error(tmp_path)=='env_reset_timeout'
    (tmp_path/'teacher_program.executed.py').write_text('pass')
    assert recovery_infrastructure_error(tmp_path) is None


def test_wrong_env_seed_is_setup_failure_before_program_only(tmp_path):
    (tmp_path/'error.json').write_text(json.dumps({'error':'RuntimeError: [env] wait / client connect failed: env_meta mismatch: expected=12 actual=35'}))
    assert recovery_infrastructure_error(tmp_path)=='env_identity_mismatch'
    (tmp_path/'teacher_program.executed.py').write_text('pass')
    assert recovery_infrastructure_error(tmp_path) is None


def test_zero_action_scene_lookup_gives_the_next_teacher_concrete_feedback(tmp_path):
    (tmp_path/'native-teacher-calls.json').write_text('{"expert_scene":1}')
    proof=recovery_feedback(tmp_path,{'has_corrective_action':False})
    assert proof['read_state_without_motion']=={'calls':{'expert_scene':1},'executed_actions':0}

def test_route_outage_can_be_deferred_only_before_a_candidate(tmp_path):
    (tmp_path/'teacher-generation.log').write_text('workspace routing discovery failed')
    assert teacher_route_unavailable(tmp_path)
    (tmp_path/'teacher_program.executed.py').write_text('def recover(primitives): pass')
    assert not teacher_route_unavailable(tmp_path)

def test_next_attempt_receives_the_actual_primitive_failure(tmp_path):
    (tmp_path/'teacher.py').write_text('def recover(primitives): pass')
    evidence={'stage':'approach','plan_failed':True,'reason':'no IK solution'}
    (tmp_path/'teacher-program-result.json').write_text(json.dumps({'return':[evidence]}))
    feedback=recovery_feedback(tmp_path,{'successful_teacher_candidate':False,'final_status':{'eval_success':False}})
    assert feedback['execution_result']==[evidence]
    (tmp_path/'teacher-program-result.json').write_text(json.dumps({'return':{'steps':[evidence],'trace':[0]*3000}}))
    assert recovery_feedback(tmp_path,{})['execution_issues']==[evidence]

def test_long_missed_grasp_result_keeps_reason_and_object_motion(tmp_path):
    readings=[{'action_count':t,'measurement':{'target_minus_block_xyz_mm':v}}
              for t,v in [(266,[236,82,-21]),(779,[263.4,59.8,-24]),(903,[263.6,59.7,-24])]]
    (tmp_path/'teacher-goal-readings.json').write_text(json.dumps(readings))
    (tmp_path/'teacher-program-result.json').write_text(json.dumps({'return':{
        'stopped':'Block did not follow the right gripper','trace':[0]*3000}}))
    feedback=recovery_feedback(tmp_path,{})
    assert feedback['program_stop_reason']=='Block did not follow the right gripper'
    assert feedback['last_object_measurements']==readings[-2:]

def test_next_program_receives_native_stamp_distances(tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import pytest
    from robots.robotwin.env_server import RoboTwinEnvFacade
    def actor(x,y):
        return SimpleNamespace(get_pose=lambda:SimpleNamespace(p=[x,y,.8]))
    robot=SimpleNamespace(is_left_gripper_open=lambda:True,is_right_gripper_open=lambda:False)
    sub=SimpleNamespace(lock=nullcontext(),task=SimpleNamespace(seal=actor(.10,.04),target=actor(.12,.035),robot=robot))
    facade=SimpleNamespace(_env=SimpleNamespace(_sub_env=lambda _:sub),_metadata={'task_name':'stamp_seal'})
    result=RoboTwinEnvFacade.recovery_goal_outcome(facade)
    assert result['target_minus_seal_xy_mm']==pytest.approx([20,-5])
    assert result['left_gripper_open'] and not result['right_gripper_open']
    (tmp_path/'native-goal-diagnostic.json').write_text(json.dumps(result))
    assert recovery_feedback(tmp_path,{})['previous_final_goal_measurement']==result
    facade._metadata['task_name']='handover_block'
    sub.task=SimpleNamespace(box=SimpleNamespace(get_functional_point=lambda i,s:SimpleNamespace(p=[.12,.03,.85])),
        target_box=SimpleNamespace(get_functional_point=lambda i,s:SimpleNamespace(p=[.10,.04,.80])),
        is_right_gripper_open=lambda:True)
    result=RoboTwinEnvFacade.recovery_goal_outcome(facade)
    assert result['target_minus_block_xyz_mm']==pytest.approx([-20,10,-50])
    assert result['right_gripper_open'] and result['xyz_tolerance_mm']==[30,30,10]


def test_official_place_resolves_true_target_and_keeps_native_arguments():
    from types import SimpleNamespace
    from expert_stages import native_stage
    target=SimpleNamespace(get_pose=lambda:SimpleNamespace(p=[.2,-.1,.74],q=[1,0,0,0]))
    seal=SimpleNamespace(get_pose=lambda:None)
    captured=[]
    def place(obj,arm_tag,target_pose,**kwargs):
        captured.append((obj,str(arm_tag),target_pose,kwargs))
        return arm_tag,[SimpleNamespace(action='open',target_gripper_pos=1)]
    task=SimpleNamespace(seal=seal,target=target,place_actor=place)
    assert native_stage(task,'left','place_actor',actor='seal',target_actor='target',
                        options=dict(pre_dis=.1,constrain='auto'))==[dict(kind='grip',value=1)]
    assert captured==[(seal,'left',[.2,-.1,.74,1,0,0,0],dict(pre_dis=.1,constrain='auto'))]


def test_finger_contacts_belong_to_selected_actor_and_arm():
    from types import SimpleNamespace as S
    from expert_stages import native_finger_contacts
    obj,left1,left2,right=[object() for _ in range(4)]
    joints=lambda entities:[(S(child_link=S(entity=e)),1,0) for e in entities]
    touch=lambda a,b:S(points=[1],bodies=[S(entity=a),S(entity=b)])
    task=S(seal=S(actor=obj,get_pose=lambda:None),robot=S(left_gripper=joints([left1,left2]),right_gripper=joints([right]),
           is_left_gripper_open=lambda:False,is_right_gripper_open=lambda:True),
           scene=S(get_contacts=lambda:[touch(obj,left1),touch(left2,obj),touch(obj,left1),touch(right,left2)]))
    assert native_finger_contacts(task,'seal','left')==dict(contacting_fingers=2,bilateral=True,holding_contact=True)
    assert native_finger_contacts(task,'seal','right')==dict(contacting_fingers=0,bilateral=False,holding_contact=False)
    task.robot.is_left_gripper_open=lambda:True
    assert not native_finger_contacts(task,'seal','left')['holding_contact']


def test_stamp_in_holding_hand_skips_regrasp_and_reuses_official_target():
    from types import SimpleNamespace as S
    from stamp_official_stage import recover
    calls=[]
    def execute(arm,action,**options):
        calls.append((arm,action,options))
        return dict(completed=True,native_success=True)
    p=S(expert_scene=lambda:{'seal':{'pose_wxyz':[-.2,0,.8,1,0,0,0]}},
        finger_contacts=lambda _,arm:dict(holding_contact=arm=='right'),run_expert_stage=execute)
    assert recover(p)['held_at_entry']
    assert calls==[('right','place_actor',dict(actor='seal',target_actor='target',options=dict(pre_dis=.03,constrain='auto')))]


def test_actual_installed_task_sources_supply_single_object_targets(monkeypatch):
    import importlib
    from types import SimpleNamespace
    import numpy as np
    from robotwin.envs.utils import ArmTag
    import expert_stages
    class Actor:
        def __init__(self,x):self.x=x
        def get_pose(self):return SimpleNamespace(p=np.array([self.x,.05,.75]),q=np.array([1.,0,0,0]))
        def get_functional_point(self,i,ret='list'):
            xyz=np.array([self.x,.05,.75+.02*i])
            return SimpleNamespace(p=xyz,q=np.array([1.,0,0,0])) if ret=='pose' else [*xyz,1.,0,0,0]
    actors=('bottle hammer block can pillbottle pad stapler object target_object container plate cup coaster fan mouse '
            'scale displaystand phone stand shoe target_block qrcode seal target').split()
    monkeypatch.setattr(expert_stages,'native_finger_contacts',lambda *_:dict(holding_contact=True))
    found={}
    for name in sorted(expert_stages.SINGLE_OBJECT_PLACEMENT):
        task_class=getattr(importlib.import_module('robotwin.envs.'+name),name)
        task=object.__new__(task_class)
        for i,actor in enumerate(actors):setattr(task,actor,Actor(.05+.005*i))
        for field in ('right_target_pose','left_target_pose','pad_pose','target_pose'):
            setattr(task,field,[.13,.05,.83,1,0,0,0])
        task.arm_tag=ArmTag('right');task.qpose_tag=1
        task.info={}
        stage=expert_stages.official_held_placement(task,name)
        assert stage and stage['arm']=='right' and stage['action']=='place_actor',name
        assert not task.info
        found[name]=stage
    assert len(found)==17
    assert found['beat_block_hammer']['actor']=='hammer'
    assert found['beat_block_hammer']['options']['is_open'] is False
    assert np.isclose(found['place_a2b_right']['target_pose'][0]-found['place_a2b_left']['target_pose'][0],.26)
    assert found['place_empty_cup']['options']['functional_point_id']==0
    assert found['stamp_seal']['options']['pre_dis']==.03
    monkeypatch.setattr(expert_stages,'native_finger_contacts',lambda *_:dict(holding_contact=False))
    assert expert_stages.official_held_placement(task,'stamp_seal') is None


def test_pregrasp_entry_uses_real_supported_grasp_before_the_unreachable_pose(tmp_path):
    import numpy as np
    from official_entries import stamp_pregrasp_entry
    root=tmp_path/'native_steps/policy'
    root.mkdir(parents=True)
    actions=np.zeros((8,14))
    actions[:,13]=[1,1,0,0,1,1,0,0]
    np.save(tmp_path/'executed-policy-actions.npy',actions)
    rows=[]
    for i,action in enumerate(actions):
        scene={'seal':{'pose_wxyz':[.1,0,.74 if i<4 else .87,1,0,0,0]}}
        file=f'step-{i}.npz'
        np.savez(root/file,scene_points_json=np.frombuffer(json.dumps(scene).encode(),dtype=np.uint8),
                 qpos_target14=action)
        rows.append(json.dumps({'arrays':file}))
    (root/'steps.jsonl').write_text('\n'.join(rows))
    entry=stamp_pregrasp_entry(tmp_path,dict(prefix_steps=7))
    assert entry['prefix_steps']==1 and entry['native_arm']=='right'
    assert entry['restart_official_grasp']


def test_only_rejected_zero_motion_official_stamp_placement_changes_entry(tmp_path):
    from official_entries import held_stamp_placement_rejected
    receipt=dict(successful_teacher_candidate=False,has_corrective_action=False)
    assert not held_stamp_placement_rejected(tmp_path,receipt)
    (tmp_path/'teacher_program.executed.json').write_text(json.dumps(dict(
        model_configuration={'model':'official-task-code'},official_stage={'action':'place_actor','actor':'seal'})))
    (tmp_path/'teacher-program-result.json').write_text(json.dumps({'return':{'reason':'plan_failed'}}))
    assert held_stamp_placement_rejected(tmp_path,receipt)
    assert not held_stamp_placement_rejected(tmp_path,{**receipt,'has_corrective_action':True})


def test_offline_teacher_sees_native_hand_contact_points_without_changing_recorded_schema():
    import numpy as np
    from types import SimpleNamespace
    from robots.robotwin.scene_points import capture_scene_points
    from expert_stages import native_scene
    pose=SimpleNamespace(p=np.array([0.,0.,0.]),q=np.array([1.,0.,0.,0.]),to_transformation_matrix=lambda:np.eye(4))
    actor=SimpleNamespace(get_pose=lambda:pose,get_point=lambda *args:None,
        config=dict(scale=[1,1,1],contact_points_pose=[np.eye(4),np.eye(4)]),
        get_contact_point=lambda i:[.1*i,.2,.75,1.,0.,0.,0.])
    task=SimpleNamespace(pot=actor)
    assert json.loads(capture_scene_points(task).tobytes())['pot']['points']=={}
    assert native_scene(task)['pot']['points']=={'contact:0':[0.,.2,.75],'contact:1':[.1,.2,.75]}


def test_articulated_handle_uses_its_native_fields_and_link_pose():
    from types import SimpleNamespace as S
    import numpy as np
    from robotwin.envs.utils.actor_utils import ArticulationActor
    from expert_stages import native_finger_contacts, native_scene
    shape=object.__new__(ArticulationActor)
    link_matrix=np.eye(4)
    link_matrix[:3,3]=[.1,.2,.75]
    link_pose=S(to_transformation_matrix=lambda:link_matrix)
    handle=S(entity=object(),get_pose=lambda:link_pose)
    base_pose=S(p=[0,0,.7],q=[1,0,0,0])
    shape.actor=S(get_links=lambda:[handle],get_root_pose=lambda:base_pose)
    shape.get_pose=lambda:base_pose
    shape.link_dict={'body':handle}
    left=np.eye(4,dtype=int);left[0,3]=-1
    right=np.eye(4,dtype=int);right[0,3]=1
    shape.config=dict(scale=.05,contact_points=[{'base':'body','matrix':m} for m in (left,right)])
    fingers=[object(),object()]
    task=S(pot=shape,robot=S(left_gripper=[(S(child_link=S(entity=f)),1,0) for f in fingers],
                              is_left_gripper_open=lambda:False),
           scene=S(get_contacts=lambda:[S(points=[1],bodies=[S(entity=f),S(entity=handle.entity)]) for f in fingers]))
    points=native_scene(task)['pot']['points']
    assert np.allclose([points['contact:0'],points['contact:1']],[[.05,.2,.75],[.15,.2,.75]])
    assert native_finger_contacts(task,'pot','left')['holding_contact']
