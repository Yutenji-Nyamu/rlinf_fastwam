import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from behavior_recovery_smoke import run_teacher
from generate_teacher_program import outcome_context
from select_failure_entry import focus_on_observed_fall


def test_observed_fall_refines_time_without_adding_images():
    frames=list(range(0,900,60))
    focused=focus_on_observed_fall(frames,lambda t:740 if t<37 else 30)
    assert len(set(focused))==len(frames) and focused==sorted(focused)
    assert focused[0]==0 and 60 in focused and focused[-1]==frames[-1]
    assert len([x for x in focused if 0<x<60])==8
    assert focus_on_observed_fall(frames,lambda t:750)==frames
    assert focus_on_observed_fall(frames,lambda t:None)==frames


def test_teacher_gets_the_matching_failure_and_two_distinct_views(tmp_path):
    previous=tmp_path/'recovery-01';current=tmp_path/'recovery-02'
    previous.mkdir();current.mkdir()
    (tmp_path/'failure-entry.json').write_text(json.dumps(dict(source='actual_policy_failure',
        source_run=str(tmp_path/'policy'),prefix_steps=7,failure_mode='the object landed beside the pad',evidence='final view')))
    ready=current/'ready-for-teacher.json'
    ready.write_text(json.dumps({'episode_status':{'take_action_cnt':7}}))
    feedback=tmp_path/'feedback-01.json';feedback.write_text('{"prior_program":"pass"}')
    (previous/'teacher_program.executed.json').write_text('{}')
    rgb=np.zeros((4,5,3),dtype=np.uint8)
    Image.fromarray(rgb+125).save(previous/'final-head.png')
    prompt,other,receipt=outcome_context(current,feedback,rgb)
    assert receipt['selected_failure'] and receipt['previous_end_image'] and other
    assert 'landed beside' in prompt and 'Only image 1' in prompt
    ready.write_text(json.dumps({'episode_status':{'take_action_cnt':3}}))
    Image.fromarray(rgb).save(previous/'final-head.png')
    _,other,receipt=outcome_context(current,feedback,rgb)
    assert not receipt['selected_failure'] and other is None


def test_teacher_runs_next_to_its_geometry_and_records_rejected_eef(tmp_path):
    np.savez(tmp_path/'replay-entry-geometry.npz',point=[.2,.3,.8])
    code=tmp_path/'teacher_program.executed.py'
    code.write_text("def recover(primitives):\n import numpy as np\n with np.load('replay-entry-geometry.npz') as geo:\n  primitives.move_to(arm='right',xyz=geo['point'].tolist())\n")
    primitive=SimpleNamespace(env=SimpleNamespace(last_info={'robot_state':{'right_eef_pose':[0,0,0,1,0,0,0]}}),
        move_to=lambda **kwargs:SimpleNamespace(data={'stop_reason':'plan_failed','executed_steps':0,'plan_status':'Fail'}))
    original=primitive.move_to;cwd=Path.cwd()
    run_teacher(code,primitive)
    receipt=json.loads((tmp_path/'last-rejected-motion.json').read_bytes())
    assert receipt['requested_eef_xyz']==[.2,.3,.8] and receipt['executed_steps']==0
    assert Path.cwd()==cwd and primitive.move_to is original


def test_timeout_supplies_last_real_observation_identified_as_pre_action(tmp_path):
    prior=tmp_path/'recovery-01';current=tmp_path/'recovery-02'
    steps=prior/'native_steps/teacher'
    steps.mkdir(parents=True);current.mkdir()
    (prior/'teacher_program.executed.json').write_text('{}')
    rgb=np.zeros((3,4,3),dtype=np.uint8)
    np.savez(steps/'step-000078.npz',head=rgb+20)
    (steps/'steps.jsonl').write_text(json.dumps({'arrays':'step-000078.npz','before_action_count':78})+'\n')
    feedback=tmp_path/'feedback-01.json';feedback.write_text('{}')
    prompt,img,proof=outcome_context(current,feedback,rgb)
    assert img and proof['previous_outcome_image_source']=='last_saved_pre_action'
    assert not proof['previous_end_image'] and proof['previous_last_observed_action']==78
    assert 'interrupted candidate' in prompt and 'Only image 1' in prompt


@pytest.mark.parametrize('first_steps,expected_calls',[(0,2),(3,1)])
def test_alternate_approach_only_after_zero_motion(tmp_path,first_steps,expected_calls):
    code=tmp_path/'teacher_program.executed.py'
    code.write_text("def recover(p):\n return p.move_to_candidates(arm='left',poses=[{'xyz':[1,2,3]},{'xyz':[1,2,4]}],gripper=0)\n")
    replies=iter([dict(stop_reason='plan_failed',executed_steps=first_steps),dict(stop_reason='completed',executed_steps=2)])
    primitive=SimpleNamespace(env=SimpleNamespace(last_info={'robot_state':{'left_eef_pose':[0,0,0,1,0,0,0]}}),
        move_to=lambda **kwargs:SimpleNamespace(data=next(replies)))
    result=run_teacher(code,primitive)
    assert len(json.loads((tmp_path/'motion-options.json').read_text()))==expected_calls
    assert result.data['stop_reason']==('completed' if first_steps==0 else 'plan_failed')


def test_teacher_can_measure_real_placement_without_moving(tmp_path):
    (tmp_path/'run.json').write_text('{"task_name":"handover_block"}')
    code=tmp_path/'teacher_program.executed.py'
    code.write_text('def recover(p):\n return p.measure_placement()\n')
    displacement={'target_minus_block_xyz_mm':[12,32,15]}
    env=SimpleNamespace(_client=SimpleNamespace(call=lambda name,timeout_s:displacement))
    primitive=SimpleNamespace(env=env,move_to=None,status=lambda:{'take_action_cnt':266})
    assert run_teacher(code,primitive)==displacement
    assert json.loads((tmp_path/'teacher-goal-readings.json').read_text())==[{'action_count':266,'measurement':displacement}]
    assert not hasattr(primitive,'measure_placement')
