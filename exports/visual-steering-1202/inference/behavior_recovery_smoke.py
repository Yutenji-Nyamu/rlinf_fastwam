# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Run original H50 calls, then optionally replay a prefix and invoke one teacher program."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import chdir
import hashlib
import json
import logging
import os
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import time
from zipfile import BadZipFile

import numpy as np

from rpc_smoke import (
    Events, RoboTwinPrimitives, _add_cli_args, _init_runtime,
    capture, stop_owned_daemons, write_json,
)


def save_policy_actions(records: Path, output: Path) -> list:
    """Read only native-loop records that were written after an action executed."""
    manifest = records / "policy/steps.jsonl"
    items = [json.loads(line) for line in manifest.read_text().splitlines()] if manifest.is_file() else []
    actions = []
    for item in items:
        with np.load(records / "policy" / item["arrays"], allow_pickle=False) as saved:
            actions.append(saved["action14"].copy())
    np.save(output / "executed-policy-actions.npy", np.asarray(actions).reshape(-1, 14))
    return actions


def replay_starts_at_reference(output: Path, source: Path, status: dict) -> bool:
    if status.get('native_actions') != 0 or status.get('policy_actions') != 0 or status.get('take_action_cnt') != 0:
        return False
    reference = source / 'native_steps/policy/step-000000.npz'
    if not reference.is_file():
        return False
    try:
        with np.load(output / 'initial.npz', allow_pickle=False) as current, np.load(reference, allow_pickle=False) as prior:
            return all(key in current and key in prior and np.array_equal(current[key], prior[key])
                       for key in ('head','left_wrist','right_wrist','qpos_target14'))
    except (OSError, ValueError, EOFError, BadZipFile):
        return False


def run_teacher(program: Path, primitive):
    original = primitive.move_to
    options=[]
    measurements=[]
    native_calls=Counter()
    run_info=program.parent/'run.json'
    task=json.loads(run_info.read_bytes()).get('task_name') if run_info.is_file() else None
    def measure_placement():
        result=primitive.env._client.call("recovery.goal_outcome",timeout_s=5)
        measurements.append(dict(action_count=primitive.status().get('take_action_cnt'),measurement=result))
        return result
    def record_motion(**kwargs):
        arm=kwargs['arm']
        before=list(primitive.env.last_info['robot_state'][arm+'_eef_pose'])
        result=original(**kwargs)
        if result.data.get('stop_reason')=='plan_failed':
            write_json(program.parent/'last-rejected-motion.json', dict(
                arm=arm,start_eef=before,requested_eef_xyz=kwargs['xyz'],
                requested_wxyz=kwargs.get('quat') if kwargs.get('quat') is not None else before[3:],
                plan_status=result.data.get('plan_status'),executed_steps=result.data.get('executed_steps')))
        return result
    def move_to_candidates(*,arm,poses,gripper=None):
        """Try equivalent approach poses only while the planner reports zero executed steps."""
        if not poses:raise ValueError('Expected at least one pose')
        for index,pose in enumerate(poses):
            result=record_motion(arm=arm,xyz=pose['xyz'],quat=pose.get('quat'),gripper=gripper,substeps=0)
            data=result.data
            options.append(dict(arm=arm,option=index,stop_reason=data.get('stop_reason'),steps=data.get('executed_steps')))
            if data.get('stop_reason')!='plan_failed' or data.get('executed_steps')!=0:break
        return result
    primitive.move_to=record_motion
    primitive.move_to_candidates=move_to_candidates
    if task:
        from expert_stages import run_expert_stage
        def expert_scene():
            native_calls['expert_scene']+=1
            return primitive.env._client.call('recovery.expert_scene',timeout_s=10)
        def expert_stage(arm,action,**kwargs):
            native_calls[action]+=1
            return run_expert_stage(primitive,arm,action,**kwargs)
        def finger_contacts(actor,arm):
            native_calls['finger_contacts']+=1
            return primitive.env._client.call('recovery.finger_contacts',kwargs=dict(actor=actor,arm=arm),timeout_s=10)
        primitive.expert_scene=expert_scene
        primitive.run_expert_stage=expert_stage
        primitive.finger_contacts=finger_contacts
    supports_measurement=task in ('stamp_seal','handover_block','hanging_mug')
    if supports_measurement:primitive.measure_placement=measure_placement
    if task=='hanging_mug':
        primitive.mug_hang_poses=lambda:primitive.env._client.call('recovery.mug_hang_poses',timeout_s=5)
    try:
        with chdir(program.parent):
            return runpy.run_path(str(program))['recover'](primitive)
    finally:
        primitive.move_to=original
        del primitive.move_to_candidates
        if task:del primitive.run_expert_stage,primitive.expert_scene,primitive.finger_contacts
        if supports_measurement:del primitive.measure_placement
        if task=='hanging_mug':del primitive.mug_hang_poses
        if measurements:write_json(program.parent/'teacher-goal-readings.json',measurements)
        if options:write_json(program.parent/'motion-options.json',options)
        if task:write_json(program.parent/'native-teacher-calls.json',dict(native_calls))


def install_official_teacher(args,filename,instruction,contacts,stage=None,*,restart_grasp=False):
    """Try a matching official stage once at this state, preserving actual feedback on retry."""
    program=Path(__file__).with_name(filename).read_bytes()
    if args.teacher_feedback:
        prior=json.loads(args.teacher_feedback.read_bytes()).get('prior_program','')
        if prior.strip()==program.decode().strip():return
        case=args.teacher_feedback.parent
        previous_id=args.teacher_feedback.stem.removeprefix('feedback-')
        if previous_id.isdigit():
            for n in range(1,int(previous_id)+1):
                executed=case/f'recovery-{n:02d}/teacher_program.executed.py'
                if executed.is_file() and executed.read_bytes()==program:return
    write_json(args.teacher_script.with_suffix('.json'),dict(
        recovery_instruction=instruction,source=f'RoboTwin {args.task_name}.play_once',
        observed_contacts=contacts,official_stage=stage,restart_official_grasp=restart_grasp,
        model_configuration={'model':'official-task-code','effort':None}))
    args.teacher_script.write_bytes(program)


def main() -> int:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    parser = argparse.ArgumentParser(description=__doc__)
    _add_cli_args(parser, use_dashboard=False)
    parser.set_defaults(vla_backend="pi05")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--request-json", type=Path, required=True)
    execution = parser.add_mutually_exclusive_group(required=True)
    execution.add_argument("--max-policy-chunks", type=int)
    execution.add_argument("--replay-source-run", type=Path)
    parser.add_argument("--teacher-script", type=Path)
    parser.add_argument("--replay-prefix-steps", type=int)
    parser.add_argument("--teacher-wait-seconds", type=float, default=0)
    parser.add_argument("--teacher-task-source", type=Path)
    parser.add_argument("--teacher-feedback", type=Path)
    parser.add_argument("--teacher-failure-entry", type=Path)
    parser.add_argument("--monitor-code-file", type=Path)
    parser.add_argument("--perturbation-script", type=Path)
    args = parser.parse_args()
    if args.max_policy_chunks is not None and args.max_policy_chunks < 1:
        parser.error("--max-policy-chunks must be positive")
    if args.replay_source_run and not args.teacher_script:
        parser.error("--replay-source-run requires --teacher-script")
    if args.monitor_code_file and args.replay_source_run:
        parser.error("--monitor-code-file applies to policy execution, not prefix replay")
    if args.perturbation_script and not args.teacher_script:
        parser.error("--perturbation-script requires a teacher continuation")
    if args.teacher_script and (args.replay_prefix_steps is None or args.replay_prefix_steps < 0):
        parser.error("teacher continuation requires an explicit nonnegative --replay-prefix-steps")
    if not np.isfinite(args.teacher_wait_seconds) or args.teacher_wait_seconds < 0:
        parser.error("--teacher-wait-seconds must be finite and nonnegative")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    records = output / "native_steps"
    records.mkdir()
    request = json.loads(args.request_json.read_text(encoding="utf-8"))
    write_json(output / "request.json", request)
    run_identity = {"task_name": args.task_name, "task_config": args.task_config, "seed": args.seed}
    write_json(output / "run.json", run_identity)
    instruction = request["instruction"]

    def phase(name, instruction_override=None):
        write_json(records / "phase.json", {
            "phase": name,
            "instruction": instruction if instruction_override is None else instruction_override,
            "original_instruction": instruction,
            "instruction_source": "original_task" if instruction_override is None else "recovery_instruction",
            "task_name": args.task_name, "task_config": args.task_config,
            "seed": args.seed, "requested_policy_guidance": request.get("guidance"),
        })

    phase("policy")
    os.environ["RPENT_RECOVERY_RECORD_DIR"] = str(records)
    if args.replay_source_run:
        os.environ["RPENT_TEACHER_DIAGNOSTICS"] = "1"
    os.environ["RPENT_PI05_INPUT_RECORD_DIR"] = str(output / "policy_inputs")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    events = Events()
    owned = []
    try:
        owned, runtime = _init_runtime(
            args, output, events, components={"env"} if args.replay_source_run else None
        )
        if args.replay_source_run:
            runtime.update(model=None, vla_backend="pi05")
        primitive = RoboTwinPrimitives(check_cancelled=lambda: None, **runtime)
        initial = capture(primitive, output, "initial")
        if args.monitor_code_file:
            from agent_tools import GuidedStageTools

            source = args.monitor_code_file.read_text(encoding="utf-8")
            (output / "monitor.executed.py").write_text(source, encoding="utf-8")
            monitor_tools = GuidedStageTools(primitive)
            write_json(output / "monitor-registration.json", monitor_tools.register_monitor(
                code=source, name=args.monitor_code_file.stem
            ).data)
            original_act = primitive.pi05_act
            chunk_number = [0]

            def recorded_act(**kwargs):
                result = original_act(**kwargs)
                index = chunk_number[0]
                write_json(output / f"chunk-{index:03d}.json", result.data)
                capture(primitive, output, f"chunk-{index:03d}-after")
                chunk_number[0] += 1
                return result

            primitive.pi05_act = recorded_act
            monitor_result = monitor_tools.run_monitored_policy(
                instruction=instruction, guidance=request["guidance"],
                max_chunks=args.max_policy_chunks,
            )
            write_json(output / "monitor-result.json", monitor_result.data)
            primitive.pi05_act = original_act
        for index in range(0 if args.monitor_code_file else (args.max_policy_chunks or 0)):
            if primitive.env.terminated or primitive.env.truncated:
                break
            result = primitive.pi05_act(chunks=1, use_length=50, **request)
            write_json(output / f"chunk-{index:03d}.json", result.data)
            capture(primitive, output, f"chunk-{index:03d}-after")
            if result.data["executed_steps"] == 0 or primitive.status().get("eval_success") is True:
                break
        if args.replay_source_run:
            source = args.replay_source_run
            if json.loads((source / "run.json").read_text()) != run_identity:
                raise ValueError("replay source must have the same task, task config and seed")
            actions = list(np.load(source / "executed-policy-actions.npy", allow_pickle=False))
            policy_status = json.loads((source / "policy-result.json").read_text())
            np.save(output / "executed-policy-actions.npy", np.asarray(actions).reshape(-1, 14))
        else:
            policy_status = primitive.status()
            actions = save_policy_actions(records, output)
        write_json(output / "policy-result.json", policy_status)
        teacher_executed = False
        if args.teacher_script:
            if args.replay_prefix_steps > len(actions):
                raise ValueError("requested replay prefix exceeds actually executed policy actions")
            phase("prefix_replay")
            same_start = bool(args.replay_source_run) and replay_starts_at_reference(
                output, args.replay_source_run, initial['episode_status'])
            if not same_start:
                primitive.reset()
            write_json(output/'prefix-start.json', {'reused_first_reset':same_start})
            prefix = np.asarray(actions[:args.replay_prefix_steps])
            if len(prefix):
                primitive.env.chunk_step(prefix, action_type="qpos")
            if primitive.env.terminated or primitive.env.truncated:
                raise RuntimeError("selected replay prefix is terminal; choose an earlier intervention frame")
            if args.perturbation_script:
                capture(primitive, output, "before-controlled-perturbation")
                program = args.perturbation_script.read_bytes()
                executed_perturbation = output / "perturbation_program.executed.py"
                executed_perturbation.write_bytes(program)
                phase("perturbation")
                result = runpy.run_path(str(executed_perturbation))["perturb"](primitive)
                write_json(output / "controlled-perturbation.json", {
                    "kind": "controlled_perturbation",
                    "source_sha256": hashlib.sha256(program).hexdigest(),
                    "result": result,
                })
            replay_status = capture(primitive, output, "replay-entry")
            from robots.robotwin.toolkit import _world_from_depth

            rgb, depth = primitive.env.render_camera("head", depth=True)
            camera_meta = primitive.env.get_camera_meta("head")
            np.savez(
                output / "replay-entry-geometry.npz",
                head=np.asarray(rgb), world_xyz=_world_from_depth(depth, camera_meta),
                **{key: np.asarray(value) for key, value in primitive.env.last_info["robot_state"].items()},
            )
            if primitive.env.terminated or primitive.env.truncated:
                raise RuntimeError("selected replay prefix is terminal; choose an earlier intervention frame")
            write_json(output / "ready-for-teacher.json", replay_status)
            if args.replay_source_run and args.teacher_task_source and not args.teacher_script.exists():
                try:
                    scene=primitive.env._client.call('recovery.expert_scene',timeout_s=15)
                    write_json(output/'expert-scene.json',scene)
                    if (args.task_name=='stamp_seal' and args.teacher_failure_entry
                            and json.loads(args.teacher_failure_entry.read_bytes()).get('restart_official_grasp')):
                        install_official_teacher(args,'stamp_official_stage.py',
                            'Regrasp the stamp, lift it and place it on the colored target.',{},restart_grasp=True)
                    elif args.task_name=='hanging_mug':
                        fingers=primitive.env._client.call('recovery.finger_contacts',kwargs={'actor':'mug','arm':'right'},timeout_s=10)
                        if fingers['holding_contact']:
                            install_official_teacher(args,'mug_official_stage.py',
                                'Seat the held mug handle on the rack with the right arm and release it.',fingers)
                    else:
                        from expert_stages import SINGLE_OBJECT_PLACEMENT
                        if args.task_name in SINGLE_OBJECT_PLACEMENT:
                            stage=primitive.env._client.call('recovery.held_placement',timeout_s=10)
                            if stage:
                                if args.task_name=='beat_block_hammer':
                                    action_text='Strike the block with the held hammer.'
                                elif args.task_name=='adjust_bottle':
                                    action_text='Lift and orient the held bottle into its target pose.'
                                else:
                                    action_text='Align the held object with its target and release it.'
                                stage_instruction=f"With the {stage['arm']} hand, continue the {stage['actor']} manipulation. {action_text} Overall goal: {instruction}"
                                install_official_teacher(args,'held_official_stage.py',stage_instruction,{'bilateral':True},stage)
                            elif args.task_name=='stamp_seal' and {'seal','target'}<=scene.keys():
                                install_official_teacher(args,'stamp_official_stage.py',
                                    'Grasp the stamp, place it on the colored target and release it.',{})
                except (RuntimeError,KeyError,ValueError,AttributeError,TimeoutError) as error:
                    logging.warning("Official expert state unavailable at this intervention: %s",error)
            if args.teacher_task_source and not args.teacher_script.exists():
                command=[sys.executable,'-uB',str(Path(__file__).with_name('generate_teacher_program.py')),
                         '--snapshot-dir',str(output),'--task-source',str(args.teacher_task_source),
                         '--output',str(args.teacher_script),'--timeout-s',str(int(args.teacher_wait_seconds))]
                if args.teacher_feedback:command+=['--feedback',str(args.teacher_feedback)]
                if args.teacher_failure_entry:command+=['--failure-entry',str(args.teacher_failure_entry)]
                with (output/'teacher-generation.log').open('w') as log:
                    subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,
                                   timeout=args.teacher_wait_seconds+30)
            deadline = time.monotonic() + args.teacher_wait_seconds
            teacher_metadata_path = args.teacher_script.with_suffix(".json")
            while not args.teacher_script.is_file() and time.monotonic() < deadline:
                time.sleep(0.25)
            teacher_metadata = (
                json.loads(teacher_metadata_path.read_text(encoding="utf-8"))
                if teacher_metadata_path.is_file() else {}
            )
            recovery_instruction = teacher_metadata.get("recovery_instruction")
            recovery_instruction = (
                recovery_instruction.strip() if isinstance(recovery_instruction, str) else None
            ) or None
            program = args.teacher_script.read_bytes()
            executed_program = output / "teacher_program.executed.py"
            executed_program.write_bytes(program)
            write_json(output / "teacher_program.executed.json", {
                **teacher_metadata, "original_instruction": instruction,
                "has_recovery_instruction": recovery_instruction is not None,
            })
            phase("teacher", instruction_override=recovery_instruction)
            result = run_teacher(executed_program, primitive)
            teacher_executed = True
            write_json(output / "teacher-program-result.json", {
                "source_sha256": hashlib.sha256(program).hexdigest(), "return": result,
                "recovery_instruction": recovery_instruction,
                "original_instruction": instruction,
            })
        final = capture(primitive, output, "final")
        teacher_steps = records / "teacher" / "steps.jsonl"
        has_corrective_action = teacher_steps.is_file() and teacher_steps.stat().st_size > 0
        recovered = (teacher_executed and has_corrective_action
                     and replay_status["episode_status"].get("eval_success") is False
                     and final["episode_status"].get("eval_success") is True)
        if args.replay_source_run and args.task_name in ("stamp_seal", "handover_block", "hanging_mug") and teacher_executed:
            try:
                residual = primitive.env._client.call("recovery.goal_outcome", timeout_s=5)
                write_json(output / "native-goal-diagnostic.json", residual)
            except Exception as error:
                logging.warning("Could not read the final task offsets: %s", error)
        finish = primitive.finish(status="completed", summary="Original policy and optional teacher continuation executed.")
        write_json(output / "finish.json", finish.data)
        write_json(output / "receipt.json", {
            "policy_status": policy_status,
            "policy_status_source": "reference_completed_rollout" if args.replay_source_run else "current_rollout",
            "policy_actions": 0 if args.replay_source_run else len(actions),
            "reference_policy_actions": len(actions) if args.replay_source_run else None,
            "replayed_policy_actions": args.replay_prefix_steps if args.replay_source_run else 0,
            "teacher_executed": teacher_executed,
            "controlled_perturbation": args.perturbation_script is not None,
            "replay_prefix_steps": args.replay_prefix_steps if teacher_executed else None,
            "final_status": final["episode_status"],
            "has_corrective_action": has_corrective_action,
            "successful_teacher_candidate": recovered,
            "native_steps": str(records),
        })
        return 0
    except Exception as error:
        write_json(output / "error.json", {"error": f"{type(error).__name__}: {error}"})
        if not args.replay_source_run:
            save_policy_actions(records, output)
        raise
    finally:
        stop_owned_daemons({f"continuation_{i}": daemon for i, daemon in enumerate(owned)}, events)


if __name__ == "__main__":
    raise SystemExit(main())
