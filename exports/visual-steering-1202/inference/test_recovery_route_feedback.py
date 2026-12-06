import json
from natural_failure_pipeline import recovery_feedback,recovery_infrastructure_error,teacher_route_unavailable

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
    task=S(seal=S(actor=obj,get_pose=lambda:None),robot=S(left_gripper=joints([left1,left2]),right_gripper=joints([right])),
           scene=S(get_contacts=lambda:[touch(obj,left1),touch(left2,obj),touch(obj,left1),touch(right,left2)]))
    assert native_finger_contacts(task,'seal','left')==dict(contacting_fingers=2,bilateral=True)
    assert native_finger_contacts(task,'seal','right')==dict(contacting_fingers=0,bilateral=False)


def test_stamp_in_holding_hand_skips_regrasp_and_reuses_official_target():
    from types import SimpleNamespace as S
    from stamp_official_stage import recover
    calls=[]
    def execute(arm,action,**options):
        calls.append((arm,action,options))
        return dict(completed=True,native_success=True)
    p=S(expert_scene=lambda:{'seal':{'pose_wxyz':[-.2,0,.8,1,0,0,0]}},
        finger_contacts=lambda _,arm:dict(bilateral=arm=='right'),run_expert_stage=execute)
    assert recover(p)['held_at_entry']
    assert calls==[('right','place_actor',dict(actor='seal',target_actor='target',options=dict(pre_dis=.1,constrain='auto')))]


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
    monkeypatch.setattr(expert_stages,'native_finger_contacts',lambda *_:dict(bilateral=True))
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
    monkeypatch.setattr(expert_stages,'native_finger_contacts',lambda *_:dict(bilateral=False))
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
