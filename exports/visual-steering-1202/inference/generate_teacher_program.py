# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Ask the existing Codex client for one program grounded in a replay snapshot."""

import argparse
from collections import deque
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from rpent.planner.codex import run_probe_turn


def format_retry_feedback(feedback):
    outcome = {key:value for key,value in feedback.items() if key != 'prior_program'}
    result = json.dumps(outcome, ensure_ascii=False, separators=(',', ':'))
    if feedback.get('prior_program'):
        result += '\nPrevious executed program:\n' + feedback['prior_program']
    return result


def outcome_context(snapshot, feedback_path, rgb, entry_path=None):
    case=snapshot.parent
    diagnostic=entry_path or case/'failure-entry.json'
    text=[];previous_photo=None
    evidence=dict(version='replay-and-outcome-v1',selected_failure=False,previous_end_image=False)
    if diagnostic.is_file():
        entry=json.loads(diagnostic.read_bytes())
        ready=json.loads((snapshot/'ready-for-teacher.json').read_bytes())
        if (entry.get('source')=='actual_policy_failure' and Path(entry.get('source_run','')).resolve()==(case/'policy').resolve()
                and entry.get('prefix_steps')==ready['episode_status'].get('take_action_cnt')):
            details={k:entry[k] for k in ('prefix_steps','failure_mode','evidence') if k in entry}
            text.append('The failed policy rollout was inspected before replay. Its observed failure may occur after the selected entry. Check which steps are still needed at image 1.\n'+json.dumps(details,ensure_ascii=False))
            evidence['selected_failure']=True
    if feedback_path:
        previous=json.loads(feedback_path.read_bytes())
        previous_prefix=previous.get('receipt',{}).get('replay_prefix_steps')
        location=f' after {previous_prefix} original policy actions' if previous_prefix is not None else ''
        text.append(f'Previous actual execution{location}:\n'+format_retry_feedback(previous))
        evidence['last_rejected_motion']='last_rejected_motion' in previous
        suffix=feedback_path.stem.removeprefix('feedback-')
        if feedback_path.parent.resolve()==case.resolve() and suffix.isdigit():
            prior=case/f'recovery-{int(suffix):02d}'
            final=prior/'final-head.png'
            executed=(prior/'teacher_program.executed.json').is_file()
            last_rgb=None
            image_origin=None
            if executed and final.is_file():
                with Image.open(final) as im:
                    last_rgb=np.array(im.convert('RGB'))
                image_origin='previous_final'
            elif executed:
                steps=prior/'native_steps/teacher/steps.jsonl'
                if steps.is_file():
                    with steps.open() as stream:last=deque(stream,maxlen=1)
                    if last:
                        row=json.loads(last[0])
                        filename=Path(row['arrays']).name
                        frame=steps.parent/filename
                        if frame.is_file():
                            with np.load(frame,allow_pickle=False) as arrays:last_rgb=arrays['head']
                            image_origin='last_saved_pre_action'
                            evidence['previous_last_observed_action']=row.get('before_action_count')
            if last_rgb is not None and not np.array_equal(last_rgb,rgb):
                if image_origin=='previous_final':
                    previous_photo=final.read_bytes()
                    text.append('Image 2 shows the end of the previous candidate.')
                else:
                    buffer=io.BytesIO()
                    Image.fromarray(last_rgb).save(buffer,format='PNG')
                    previous_photo=buffer.getvalue()
                    text.append('Image 2 is the last recorded view before an action of the interrupted candidate. Its final outcome was not recorded.')
                evidence['previous_end_image']=image_origin=='previous_final'
                evidence['previous_outcome_image_source']=image_origin
                text.append('Use image 2 to identify missed or unfinished actions. Only image 1 has the current replay geometry and valid pixel coordinates for this program.')
    return '\n'.join(text),previous_photo,evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--task-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-s", type=int, default=150)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--failure-entry", type=Path)
    parser.add_argument('--model',default=os.environ.get('RPENT_TEACHER_MODEL'))
    parser.add_argument('--effort',default=os.environ.get('RPENT_TEACHER_EFFORT'))
    args = parser.parse_args()
    with np.load(args.snapshot_dir / "replay-entry-geometry.npz", allow_pickle=False) as snapshot:
        rgb = snapshot["head"]
        state = {key: snapshot[key].tolist() for key in (
            "left_eef_pose", "right_eef_pose", "left_tcp_pose", "right_tcp_pose",
            "left_gripper", "right_gripper", "qpos_target14",
        )}
    request = json.loads((args.snapshot_dir / "request.json").read_text())
    image = io.BytesIO()
    Image.fromarray(rgb).save(image, format="PNG")
    task=(request.get('original_instruction') or request['instruction']).removeprefix('Task goal: ').split('\nCurrent instruction:',1)[0].strip()
    prompt = f'''Write one executable recovery/continuation candidate for the shown CURRENT replay state.
Use the original expert implementation below to understand the task, grasp/place geometry and success condition.
Return JSON with python_code, rationale, and recovery_instruction. Do not claim success before execution.
recovery_instruction is the current corrective instruction grounded in the shown image:
describe the visible issue to correct, acting arm, current object, corrective action and target.
Write the instruction for the recovery actions this program will execute, rather than copying
the original task sentence unchanged. Base any description of an error on the current observation.
The code must define recover(primitives). Use the named native scene and official stages described below when available. The low-level motion methods are:
  primitives.move_to(arm="left"|"right", xyz=[x,y,z], quat=[qw,qx,qy,qz] or None, gripper=0..1 or None, substeps=0)
  primitives.set_gripper(arm=..., val=0..1, steps=10)
  primitives.release(arm=..., steps=10)
  primitives.move_to_candidates(arm=..., poses=[{{"xyz":[x,y,z],"quat":[qw,qx,qy,qz]}}, ...], gripper=...)
Use substeps=0 for move_to. For a reachability issue, move_to_candidates can try geometrically equivalent approach poses you specify; it advances to the next pose only if the planner executed zero steps. Preserve the task's final target and required orientation. These four low-level motion methods return ToolResult: read result.data to check the actual outcome.
Read current state from primitives.env.last_info["robot_state"]; task success is primitives.status()["eval_success"].
Use numpy and pathlib if needed. No shell, networking, package installation, scene edits, success overrides or dummy actions.
The executed program is beside replay-entry-geometry.npz. It contains world_xyz[ROW,COLUMN] in metres,
all current left/right EEF/TCP poses and qpos_target14, and head RGB. When visual localization is needed,
read world coordinates from that array and check finite geometry before moving.
move_to consumes EEF xyz, not TCP: use the stored EEF/TCP offset for the retained orientation.
Use the native check_success function below to identify the remaining task conditions. A successful move_to only confirms a motion. Inspect the actual task outcome after release or contact.
Return a concise record of tool results. This is one candidate; actual native success labels it afterward.

ORIGINAL TASK SOURCE:
{args.task_source.read_text(encoding="utf-8")}
'''
    detail,previous_photo,evidence=outcome_context(args.snapshot_dir,args.feedback,rgb,args.failure_entry)
    native_inventory=args.snapshot_dir/'expert-scene.json'
    if native_inventory.is_file():
        scene=json.loads(native_inventory.read_bytes())
        actors={name:dict(pose_wxyz=[round(v,4) for v in obj['pose_wxyz']],point_names=list(obj['points']))
                for name,obj in scene.items()}
        prompt+="""\nThis offline teacher can use true simulator state. Start at the remaining stage in ORIGINAL TASK SOURCE.
Use primitives.expert_scene() for current named object poses (position and wxyz quaternion) and functional points, and primitives.finger_contacts(actor,arm) for actual finger contacts. Reuse the official grasp_actor, place_actor, move_by_displacement, back_to_origin, open_gripper or close_gripper through primitives.run_expert_stage(arm,action,**kwargs). Pass actor='name', target_actor='name' with an optional target_point index, or target_pose=[x,y,z,qw,qx,qy,qz]. Put original task arguments (e.g. functional_point_id, constrain, pre_dis) in the options dictionary. One call executes one arm and returns completed and recorded motion results. Stop on native_success or a failed motion. Use the real actor geometry for known objects."""
        prompt+="""
The following native helpers return mappings. Use these exact fields:
  scene = primitives.expert_scene()                         # keyed directly by actor name
  x,y,z,qw,qx,qy,qz = scene[actor_name]['pose_wxyz']       # world metres and quaternion
  points = scene[actor_name]['points']                      # named world xyz, e.g. 'functional:0' when available
  held = primitives.finger_contacts(actor_name, arm)['holding_contact']
  stage = primitives.run_expert_stage(arm, action, **kwargs)
  if not stage['completed']: return stage                   # failed action or budget captured
  success = primitives.status()['eval_success']
Check individual action argument names against the official source, in particular grasp_actor and place_actor take different options.
After grasp_actor, completed describes the arm motion. Read stage['grasp_contact'] when available. If it shows no contact, verify the object is held before transporting it; otherwise correct the approach and regrasp.
If the previous grasp planner timed out or returned no pose, inspect the reported arm and contact point. Use a different named contact from the official grasp, or a different task-compatible approach, when supported by the scene.
"""
        prompt+='\nNative actors and available point names at this intervention: '+json.dumps(actors,separators=(',',':'))
        evidence['native_expert_scene_and_stages']=True
    if args.task_source.stem in ('stamp_seal','handover_block'):
        field='target_minus_seal_xy_mm' if args.task_source.stem=='stamp_seal' else 'target_minus_block_xyz_mm'
        prompt+=f"\nSimulation teacher: primitives.measure_placement() returns {field}, signed target minus object displacement in world axes (mm), plus native tolerances and gripper states. Compare readings before and after the first intended transport motion. If the hand moves but the object stays put, reacquire its graspable part before carrying on. Once it follows, correct the measured object offset and verify alignment before release. Keep the task's handover and grasp sequence."
        evidence['teacher_placement_readout_available']=True
    if args.task_source.stem=='hanging_mug':
        prompt+="\nThe simulation teacher can call primitives.measure_placement() for the actual mug center, handle height and target-minus-handle XY in mm. Confirm that the mug follows the right gripper before hanging. Once it is held, primitives.mug_hang_poses() returns the official expert's approach and seat right-EEF poses [x,y,z,qw,qx,qy,qz] for this grasp. Use both in sequence with move_to, then open the right gripper and check the native outcome. During regrasp, use the current image and the measurements."
        evidence['teacher_placement_readout_available']=True
        evidence['expert_mug_geometry_available']=True
    # Keep shared tools and task source ahead of seed-specific text.
    prompt+=f"\nTask: {task}\nCurrent robot state: {json.dumps(state,separators=(',',':'))}\nImage: {rgb.shape[1]} columns x {rgb.shape[0]} rows, original pixels."
    if detail:prompt+='\n'+detail
    photos=[image.getvalue()]
    if previous_photo:photos.append(previous_photo)
    from model_budget import probe_config,recovery_trial_effort
    role=os.environ.get('RPENT_TEACHER_MODEL_ROLE','recovery')
    if role=='recovery_retry' and args.model is None and args.effort is None:
        args.effort=recovery_trial_effort(args.snapshot_dir)
    config,selected=probe_config(role,model=args.model,effort=args.effort)
    answer = run_probe_turn(
        config, prompt=prompt, model=selected['model'], timeout_s=args.timeout_s,
        image_bytes=photos, output_schema={
            "type": "object", "properties": {
                "python_code": {"type": "string"}, "rationale": {"type": "string"},
                "recovery_instruction": {"type": "string"},
            }, "required": ["python_code", "rationale", "recovery_instruction"], "additionalProperties": False,
        },
    )
    result = json.loads(answer)
    result['model_configuration']=selected
    result['execution_evidence']=evidence
    result["recovery_instruction"] = result["recovery_instruction"].strip()
    if not result["recovery_instruction"]:
        raise ValueError("Teacher candidate requires a nonempty current recovery_instruction")
    compile(result["python_code"], str(args.output), "exec")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_name(args.output.name + ".next")
    pending.write_text(result["python_code"], encoding="utf-8")
    metadata = args.output.with_suffix(".json")
    metadata_pending = metadata.with_name(metadata.name + ".next")
    metadata_pending.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata_pending.replace(metadata)
    # Publish the program after its paired instruction is available to the driver.
    pending.replace(args.output)


if __name__ == "__main__":
    main()
