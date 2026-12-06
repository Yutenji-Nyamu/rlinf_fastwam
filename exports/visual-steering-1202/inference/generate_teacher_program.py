# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Ask the existing Codex client for one program grounded in a replay snapshot."""

import argparse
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
        text.append('Previous actual execution at this same entry:\n'+format_retry_feedback(previous))
        evidence['last_rejected_motion']='last_rejected_motion' in previous
        suffix=feedback_path.stem.removeprefix('feedback-')
        if feedback_path.parent.resolve()==case.resolve() and suffix.isdigit():
            prior=case/f'recovery-{int(suffix):02d}'
            final=prior/'final-head.png'
            if (prior/'teacher_program.executed.json').is_file() and final.is_file():
                with Image.open(final) as im:
                    different=not np.array_equal(np.asarray(im.convert('RGB')),rgb)
                if different:
                    previous_photo=final.read_bytes()
                    evidence['previous_end_image']=True
                    text.append('Image 2 is where the previous candidate ended. Use it to identify a missed or unfinished action. Only image 1 has the current replay geometry and valid pixel coordinates for this program.')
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
Task: {task}
Current robot state: {json.dumps(state)}
Image: {rgb.shape[1]} columns x {rgb.shape[0]} rows, original pixels.
Use the original expert implementation below to understand the task, grasp/place geometry and success condition.
Return JSON with python_code, rationale, and recovery_instruction. Do not claim success before execution.
recovery_instruction is the current corrective instruction grounded in the shown image:
describe the visible issue to correct, acting arm, current object, corrective action and target.
Write the instruction for the recovery actions this program will execute, rather than copying
the original task sentence unchanged. Base any description of an error on the current observation.
The code must define recover(primitives). Call only existing native robot methods:
  primitives.move_to(arm="left"|"right", xyz=[x,y,z], quat=[qw,qx,qy,qz] or None, gripper=0..1 or None, substeps=0)
  primitives.set_gripper(arm=..., val=0..1, steps=10)
  primitives.release(arm=..., steps=10)
  primitives.move_to_candidates(arm=..., poses=[{{"xyz":[x,y,z],"quat":[qw,qx,qy,qz]}}, ...], gripper=...)
Use substeps=0 for move_to. For a reachability issue, move_to_candidates can try geometrically equivalent approach poses you specify; it advances to the next pose only if the planner executed zero steps. Preserve the task's final target and required orientation. Check the returned ToolResult.data and stop on a runtime failure.
Read current state from primitives.env.last_info["robot_state"]; task success is primitives.status()["eval_success"].
Use numpy and pathlib if needed. No shell, networking, package installation, scene edits, success overrides or dummy actions.
The executed program is beside replay-entry-geometry.npz. It contains world_xyz[ROW,COLUMN] in metres,
all current left/right EEF/TCP poses and qpos_target14, and head RGB. Choose visible pixels in this image
and read their actual world coordinates from that array. Check finite geometry before moving.
move_to consumes EEF xyz, not TCP: use the stored EEF/TCP offset for the retained orientation.
Do not invent actor access, grasp_actor, inverse kinematics or unavailable API methods.
Use the native check_success function below to identify the remaining task conditions. A successful move_to only confirms a motion. Inspect the actual task outcome after release or contact.
Return a concise record of tool results. This is one candidate; actual native success labels it afterward.

ORIGINAL TASK SOURCE:
{args.task_source.read_text(encoding="utf-8")}
'''
    detail,previous_photo,evidence=outcome_context(args.snapshot_dir,args.feedback,rgb,args.failure_entry)
    if args.task_source.stem in ('stamp_seal','handover_block'):
        field='target_minus_seal_xy_mm' if args.task_source.stem=='stamp_seal' else 'target_minus_block_xyz_mm'
        prompt+=f"\nIn this simulator teacher only, primitives.measure_placement() returns a read-only dict with {field} (signed target minus object displacement in world axes, millimetres), the native tolerances and required gripper states. Read it after the grasp or approach and before release. If the object is secured, use the measured displacement to correct its placement, accounting for the grasp offset, clearance and the required release. Check whether the actual object responded after moving. Keep the task's handover and grasp sequence. Measurements execute no actions; only native task success qualifies."
        evidence['teacher_placement_readout_available']=True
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
