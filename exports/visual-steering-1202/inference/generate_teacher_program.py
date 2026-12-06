# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Ask the existing Codex client for one program grounded in a replay snapshot."""

import argparse
from dataclasses import replace
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from rpent.planner.codex import build_probe_config, run_probe_turn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--task-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-s", type=int, default=150)
    parser.add_argument("--feedback", type=Path)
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
    prompt = f'''Write one executable recovery/continuation candidate for the shown CURRENT replay state.
Task: {request["instruction"]}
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
Use substeps=0 for move_to so the existing planner's complete path is executed.
These methods return ToolResult.data; check plan_failed/runtime failure and stop the program on failure.
Read current state from primitives.env.last_info["robot_state"]; task success is primitives.status()["eval_success"].
Use numpy and pathlib if needed. No shell, networking, package installation, scene edits, success overrides or dummy actions.
The executed program is beside replay-entry-geometry.npz. It contains world_xyz[ROW,COLUMN] in metres,
all current left/right EEF/TCP poses and qpos_target14, and head RGB. Choose visible pixels in this image
and read their actual world coordinates from that array. Check finite geometry before moving.
move_to consumes EEF xyz, not TCP: use the stored EEF/TCP offset for the retained orientation.
Do not invent actor access, grasp_actor, inverse kinematics or unavailable API methods.
Return a concise record of tool results. This is one candidate; actual native success labels it afterward.

ORIGINAL TASK SOURCE:
{args.task_source.read_text(encoding="utf-8")}
'''
    if args.feedback:
        prompt += '\nPREVIOUS REAL EXECUTION FEEDBACK (repair that program):\n' + args.feedback.read_text()
    from model_budget import probe_config,recovery_trial_effort
    role=os.environ.get('RPENT_TEACHER_MODEL_ROLE','recovery')
    if role=='recovery_retry' and args.model is None and args.effort is None:
        args.effort=recovery_trial_effort(args.snapshot_dir)
    config,selected=probe_config(role,model=args.model,effort=args.effort)
    answer = run_probe_turn(
        config, prompt=prompt, model=selected['model'], timeout_s=args.timeout_s,
        image_bytes=image.getvalue(), output_schema={
            "type": "object", "properties": {
                "python_code": {"type": "string"}, "rationale": {"type": "string"},
                "recovery_instruction": {"type": "string"},
            }, "required": ["python_code", "rationale", "recovery_instruction"], "additionalProperties": False,
        },
    )
    result = json.loads(answer)
    result['model_configuration']=selected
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
