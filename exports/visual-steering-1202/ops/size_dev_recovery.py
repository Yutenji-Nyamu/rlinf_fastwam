"""Bounded DAgger-style correction on held-out teacher rollouts of the current expert."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / name) for name in ("training", "inference", "data")]
from size_stage_monitor import ARMS, NAMES, SizeStageMonitor
from size_pools import raw_root
from size_runtime import TEACHER_VERSION

TASK = "blocks_ranking_size"


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


def trace_entry(rows, initial):
    """Post-hoc oracle flags provide a reproducible pre-error state, independent of grasp order."""
    monitor = SizeStageMonitor()
    blocks = lambda xyz: {n: {"visible": True, "world_xyz": v} for n, v in zip(NAMES, xyz)}
    if "tcp" in initial:
        monitor.observe(0, blocks(initial["xyz"]), dict(zip(ARMS, np.asarray(initial["initial_qpos"])[[6, 13]])),
                        initial["tcp"])
    else:
        row=rows[0]
        monitor.observe(1, blocks(row[1:10].reshape(3,3)), dict(zip(ARMS,row[16:18])),
                        dict(zip(ARMS,row[10:16].reshape(2,3))))
    for row in rows[24::25]:
        step = int(row[0])
        out = monitor.observe(step, blocks(row[1:10].reshape(3, 3)),
                              dict(zip(ARMS, row[16:18])), dict(zip(ARMS, row[10:16].reshape(2, 3))))
        if out["trigger"]:
            reason = out["reason"]
            if reason == "sustained_stall":
                start = step - out["evidence"]["stationary_steps"]
            elif reason == "settled_neighbor_order_wrong":
                start = max(0, step - 50)
            else:
                start = max(0, step - 25)
            return {"prefix": start, "observed_step": step, "reason": reason, "monitor": out}
    return None


def source_data(source, expected_success=False):
    native = read(source / "result.json")
    initial = read(source / "initial.json")
    if native["native_success"] is not expected_success or initial["task"] != TASK or native["seed"] != initial["seed"]:
        raise ValueError("Expected a completed size-ranking trajectory with the specified native outcome")
    with np.load(source / "scorer.npz", allow_pickle=False) as z:
        rows = z["step_xyz_tcp_grip_qpos"]
    actions, step = [], 0
    for line in (source / "chunks.jsonl").read_bytes().splitlines():
        chunk = json.loads(line)
        start, end = chunk["start"], chunk["end"]
        if start != step or not 0 < end-start <= 50:
            raise ValueError("Non-contiguous executed chunks")
        with np.load(source / f"input-{start:04d}.npz", allow_pickle=False) as z:
            actions.extend(z["actions"][:end-start])
        step = end
    actions = np.asarray(actions)
    if (len(rows) != native["steps"] or rows.shape != (step, 32) or actions.shape != (step, 14)
            or not np.isfinite(rows).all() or not np.isfinite(actions).all()
            or not np.array_equal(rows[:, 0], np.arange(1, step + 1))):
        raise ValueError("Actual QPOS actions and scored states do not align")
    return initial, rows, actions


def earlier_grasp_entry(source, entry, review):
    """Identify an observed held or supported state before an infeasible corrective re-grasp."""
    active=review.get('stage') or {}
    reason=review.get('reason','')
    failed_lift=(active.get('stage')=='move_by_displacement' and
                 active.get('instruction','').startswith('Lift ') and reason.startswith('Planning failed at '))
    exhausted=reason.startswith('No reachable official grasp:') or failed_lift
    if active.get('stage')!='grasp_actor' and not failed_lift:
        return None
    block=(review.get('stage') or {}).get('block')
    if block not in NAMES:
        return None
    initial,rows,_=source_data(source)
    index=NAMES.index(block)
    stop=entry['prefix']
    points=rows[:stop,1:10].reshape(-1,3,3)[:,index,:]
    height=initial['xyz'][index][2]
    # Recover from an actual hold before a wrong table placement. The worker also verifies two-finger contact.
    if stop and abs(points[-1,2]-height)<.025:
        hands=rows[:stop,10:16].reshape(-1,2,3)
        close=(np.linalg.norm(hands-points[:,None,:],axis=2)<.045) & (rows[:stop,16:18]<.4)
        lifted=close & (points[:,2,None]-height>.045)
        for t in range(stop-5,max(3,stop-125),-1):
            for side in np.flatnonzero(lifted[t-3:t].all(axis=0)):
                return dict(prefix=t,observed_step=entry.get('observed_step',stop),reason='before_misplacement',
                            original_prefix=stop,block=block,arm=ARMS[side],previous_reason=entry.get('reason'))
    if not exhausted:
        return None
    for t in range(stop-1,20,-1):
        point=points[t-1]
        if abs(point[2]-height)>.025 or np.linalg.norm(point-points[-1])<.045:
            continue
        if np.max(np.linalg.norm(points[t-20:t]-point,axis=1))>.01:
            continue
        hands=rows[t-1,10:16].reshape(2,3)
        if np.min(np.linalg.norm(hands-point,axis=1))<.07:
            continue
        return dict(prefix=t,observed_step=entry.get('observed_step',stop),reason='before_unreachable_displacement',
                    original_prefix=stop,block=block,previous_reason=entry.get('reason'))
    return None


def native_attempt(source, attempt, entry):
    from robots.robotwin.env_server import make_env
    from robots.robotwin.rlinf_env import _camera_meta
    from size_dev_teacher import SizeTeacher, StageFailure
    initial, rows, actions = source_data(source)
    seed = initial["seed"]
    env = make_env(TASK, "demo_clean", seed, os.environ["ROBOTWIN_ASSETS_PATH"], 4000)
    try:
        env.reset(env_idx=[0], env_seeds=[seed])
        sub = env._sub_env(0)
        task = sub.task
        if env._episode_status(sub)["actual_seed"] != seed:
            raise ValueError("Scene reset substituted a different seed")
        env.set_task_language(initial["goal"])
        plan=read(attempt/"case-plan.json") if (attempt/"case-plan.json").exists() else None
        teacher = SizeTeacher(env, sub, _camera_meta(env._get_camera(sub, "head")), initial, attempt, plan)
        prefix = entry["prefix"]
        initial_error = np.max(np.abs(teacher.xyz() - initial["xyz"]))
        if initial_error > .002:
            raise ValueError(f"Initial cube mismatch: {initial_error:.4f} m")
        for action in actions[:prefix]:
            task.take_action(action.astype(np.float64), action_type="qpos")
        reference_xyz = rows[prefix-1, 1:10].reshape(3, 3) if prefix else initial["xyz"]
        reference_q = rows[prefix-1, 18:32] if prefix else initial["initial_qpos"]
        xyz_delta = float(np.max(np.linalg.norm(teacher.xyz() - reference_xyz, axis=1)))
        q_delta = float(np.max(np.abs(env._robot_state(sub)["qpos_target14"] - reference_q)))
        save(attempt/"replay.json", {"source": str(source), "prefix": prefix,
             "action_sha256": hashlib.sha256(actions[:prefix].tobytes()).hexdigest(),
             "max_block_drift_m": xyz_delta, "max_qpos_error": q_delta, "observed": entry})
        if task.eval_success or task.take_action_cnt != prefix or xyz_delta > .015 or q_delta > .025:
            raise ValueError("Intervention state differs from recorded unfinished policy state")
        try:
            if entry.get('reason')=='before_misplacement':
                from robots.robotwin.expert_stages import native_finger_contacts
                actor=f"block{NAMES.index(entry['block'])+1}"
                if not native_finger_contacts(task,actor,entry['arm'])['holding_contact']:
                    raise StageFailure('Candidate earlier hold lacked two-finger contact on replay')
            teacher.complete()
            if not task.eval_success:
                raise StageFailure("Official stages finished but RoboTwin check_success is false")
        except StageFailure as exc:
            from PIL import Image
            from robots.robotwin.expert_stages import native_scene
            scene=native_scene(task)
            contacts={name:[int(key.split(":")[1]) for key in scene[f"block{i}"]["points"]
                      if key.startswith("contact:")] for i,name in enumerate(NAMES,1)}
            Image.fromarray(task.get_obs()["observation"]["head_camera"]["rgb"]).save(attempt/"case-review.png")
            save(attempt/"case-review.json",dict(reason=str(exc),stage=teacher.active,teacher_version=TEACHER_VERSION,
                 actual_steps=int(task.take_action_cnt)-prefix,initial_xyz=initial["xyz"],
                 intervention_xyz=np.asarray(reference_xyz).tolist(),current_xyz=teacher.xyz().tolist(),
                 target_xyz=teacher.targets[:,:3].tolist() if teacher.targets is not None else [],
                 seeded_target_xyz=[list(getattr(task,f'block{i}_target_pose')[:3]) for i in (1,2,3)],contacts=contacts))
            raise
        if not teacher.spans:
            raise ValueError("Success had zero corrective actions")
        save(attempt/"native-success.json", {"native_success": True, "teacher_version":TEACHER_VERSION, "seed": seed, "prefix": prefix,
             "source": str(source), "initial": initial, "spans": teacher.spans,
             "executed_actions":int(task.take_action_cnt)-prefix})
    finally:
        env.offload(clear_cache=True)


def prepare(source, attempt):
    from size_dev_teacher import export_labels
    from recovery_to_lerobot import convert
    meta = read(attempt/"native-success.json")
    packing=attempt/f"pack-{time.time_ns()}"
    packing.mkdir()
    preview = packing/"labelled"
    export_labels(attempt, preview, meta)
    output = packing/"joint"
    converted = convert(preview, raw_root(), output)
    if converted["frames"] != meta.get("executed_actions",meta["spans"][-1][1]):
        raise ValueError("Written trajectory length differs from executed action count")
    import pyarrow.parquet as pq
    from io import BytesIO
    from PIL import Image
    parquet = next((output/"data").rglob("*.parquet"))
    names = ["observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_right_wrist"]
    table = pq.read_table(parquet, columns=[*names, "action", "observation.state"])
    for idx in sorted({0, table.num_rows//2, table.num_rows-1}):
        for col in names:
            with Image.open(BytesIO(table[col][idx].as_py()["bytes"])) as im:
                im.verify()
        if not all(np.isfinite(table[col][idx].as_py()).all() for col in ("action", "observation.state")):
            raise ValueError("Cannot read complete finite corrective vectors")
    return dict(root=str(output.resolve()), scene=f"policy-{meta['seed']}", offset=0, spans=meta["spans"],
                origin=str(source.resolve()), prefix_frames=meta["prefix"], native_success=True)


def plan_case(directory, *, model=None, effort=None, tag=None, destination=None):
    """One inexpensive structured decision only on a diagnosed physical teacher failure."""
    from rpent.planner.codex import run_probe_turn
    from model_budget import probe_config
    case=read(directory/"case-review.json")
    fields={"retry":{"type":"boolean"},"reason":{"type":"string"},
            "block":{"type":"string","enum":list(NAMES)},"arm":{"type":"string","enum":["automatic",*ARMS]},
            "contact_id":{"type":"integer"},"use_seeded_slots":{"type":"boolean"}}
    moved=np.linalg.norm(np.asarray(case['current_xyz'])-case['intervention_xyz'],axis=1)
    phase=(case.get('stage') or {}).get('stage')
    complex_case=phase=='place_actor' or sum(moved>.04)>=2
    role='size_recovery_complex' if complex_case else 'size_recovery'
    config,model=probe_config(role,model=model,effort=effort)
    compact={key:case[key] for key in ('reason','intervention_xyz','current_xyz','target_xyz','contacts')}
    compact['stage']={key:(case.get('stage') or {}).get(key) for key in ('block','arm','stage')}
    for key in ('intervention_xyz','current_xyz','target_xyz'):
        compact[key]=np.round(compact[key],3).tolist()
    intervention=read(directory/'entry.json') if (directory/'entry.json').is_file() else {}
    if intervention.get('reason')=='before_misplacement' and phase=='place_actor':
        held_arm,held_block=intervention['arm'],intervention['block']
        compact['held_at_intervention']={'arm':held_arm,'block':held_block,'confirmed_by_two_finger_contact':True}
        compact['available_change']='The block is already held. Only changing the target layout can affect this placement. Decline an unchanged layout.'
        fields['arm']['enum']=[held_arm]
        fields['block']['enum']=[held_block]
        fields['contact_id']['enum']=[-1]
        if 'seeded_target_xyz' in case:
            compact['seeded_target_xyz']=np.round(case['seeded_target_xyz'],3).tolist()
    prompt=("Privileged RoboTwin size-ranking teacher needs one case review. Its official grasp/place "
            "stages use current contact geometry and seeded centre row adjusted to preserve placements. "
            "Decide whether a single retry from the ORIGINAL intervention is justified. Choose first block, "
            "arm and contact_id (-1 means official automatic contact; otherwise use a listed ID); held blocks "
            "always go first. use_seeded_slots resets target row to official instead of preserving neighbours. "
            "Decline if an identical retry or no safe fix. Image shows the actual failed teacher endpoint, "
            "arrays list large, middle, small. Choose the arm for the ORIGINAL intervention. "
            "The privilege teacher executes; your job is only to change a failing decision. "
            "If the prior choice already failed, do not send it back unchanged. "
            + json.dumps(compact,separators=(",",":")))
    if tag:
        prompt=tag+"\n"+prompt
    response=run_probe_turn(config,prompt=prompt,model=model["model"],timeout_s=95,
                 image_bytes=[(directory/"case-review.png").read_bytes()],
                 output_schema={"type":"object","properties":fields,"required":list(fields),"additionalProperties":False})
    value=json.loads(response)
    if value["contact_id"] not in [-1,*case["contacts"][value["block"]]]:
        raise ValueError("Unlisted contact ID")
    result={**value,"model":model}
    save(destination or directory/"agent-review.json",result)
    return result


def recover_one(source, case, entry, gpu, timeout=None):
    from size_runtime import environment, AP, B, setting
    seed=read(source/"result.json")["seed"]
    resumed=None
    resume_mode=None
    current_unsolved=None
    if (case/"outcome.json").exists():
        old=read(case/"outcome.json")
        stale=old.get("teacher_version")!=TEACHER_VERSION
        if old["status"]=="recovered":
            return old
        if old["status"]=="teacher_unsolved" and not stale:
            current_unsolved=old
        previous=Path(old.get("retry_attempt",old["attempt"]))
        if (previous/"native-success.json").exists():
            resumed,resume_mode=previous,"pack"
        elif not stale and old.get("failed_phase")=="case" and (previous/"case-review.json").exists():
            resumed,resume_mode=previous,"case"
    # If an owner handoff interrupted packing, reuse the native success already committed to disk.
    if resume_mode!="pack":
        for receipt in sorted(case.glob("attempt-*/native-success.json"),reverse=True):
            meta=read(receipt)
            if meta.get("seed")==seed and meta.get("source")==str(source) and meta.get("native_success"):
                resumed,resume_mode=receipt.parent,"pack"
                break
    if current_unsolved and resume_mode!="pack":
        return current_unsolved
    attempt=resumed or (case/f"attempt-{time.time_ns()}")
    if resumed is None:
        attempt.mkdir(parents=True)
        save(attempt/"entry.json", entry)
    else:
        entry=read(attempt/"entry.json")
    outcome = dict(seed=seed, source=str(source), attempt=str(attempt),teacher_version=TEACHER_VERSION)
    if resume_mode=="pack" and (attempt/"admitted.json").is_file():
        outcome["status"]="recovered"
        save(case/"outcome.json",outcome)
        return outcome
    def run(mode,folder):
        python=setting("--pi05-python") if mode=="pack" else AP
        env=environment(gpu) if mode!="pack" else dict(os.environ,CUDA_VISIBLE_DEVICES="")
        if mode=="case":
            env.update(CUDA_VISIBLE_DEVICES="")
        # Capturing three cameras through 4,000 native actions can exceed 40 minutes.
        seconds=timeout if timeout is not None else (4800 if mode=="native" else 2400)
        with (folder/f"{mode}.log").open("w") as log:
            subprocess.run([python,"-uB",__file__,"--worker",mode,"--dev",str(source),"--output",str(folder)],
                           cwd=B/"rpent",env=env,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=seconds)
    def native(folder):
        try:
            run("native",folder)
            return True
        except subprocess.CalledProcessError:
            if not (folder/"case-review.json").exists():
                raise
            return False

    def retry_folder(intervention,plan):
        folder=case/f"attempt-{time.time_ns()}"
        folder.mkdir()
        save(folder/"entry.json",intervention)
        save(folder/"case-plan.json",plan)
        outcome["retry_attempt"]=str(folder)
        return folder

    try:
        mode="native"
        success=resume_mode=="pack" or (resume_mode!="case" and native(attempt))
        if not success and resume_mode!="case" and entry.get("reason")=="held_at_policy_endpoint" and entry.get("monitor_entry"):
            entry=entry["monitor_entry"]
            attempt=retry_folder(entry,dict(retry=True,source="return_to_recorded_monitor_stage"))
            success=native(attempt)
        if not success and resume_mode!="case" and "original_prefix" not in entry:
            alternative=earlier_grasp_entry(source,entry,read(attempt/"case-review.json"))
            if alternative:
                entry=alternative
                attempt=retry_folder(entry,dict(retry=True,block=entry["block"],arm="automatic",contact_id=-1,
                                                use_seeded_slots=False,source=entry["reason"]))
                outcome["stage_attempt"]=str(attempt)
                success=native(attempt)
        if not success:
            mode="case"
            cooldown=case.parent/".case-service-last-error"
            review=read(attempt/'case-review.json')
            try:
                if review.get('reason','').startswith('No reachable official grasp:'):
                    proposal=dict(retry=False,source='both_arms_exhausted_without_an_earlier_pose')
                elif cooldown.exists() and time.time()-cooldown.stat().st_mtime<120:
                    raise subprocess.TimeoutExpired("case service cooldown",0)
                else:
                    run(mode,attempt)
                    proposal=read(attempt/"agent-review.json")
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                if not (cooldown.exists() and time.time()-cooldown.stat().st_mtime<120):
                    cooldown.touch()
                review=read(attempt/"case-review.json")
                stage=review.get("stage") or {}
                name,arm=stage.get("block"),stage.get("arm")
                ids=review.get("contacts",{}).get(name,[])
                save(attempt/"case-deferred.json",dict(reason=type(exc).__name__,stage=stage))
                if name not in NAMES or arm not in ARMS or not ids or stage.get("stage")!="grasp_actor":
                    raise
                proposal=dict(retry=True,block=name,arm=arm,contact_id=ids[0],use_seeded_slots=False,
                              source="official_contact_fallback_after_unavailable_review")
                outcome["diagnosis_deferred"]=True
            previous=read(attempt/"case-plan.json") if (attempt/"case-plan.json").is_file() else {}
            same=previous and all(previous.get(k)==proposal.get(k) for k in ("arm","block","contact_id","use_seeded_slots"))
            stage=review.get('stage') or {}
            if (previous and entry.get('reason')=='before_misplacement' and stage.get('stage')=='place_actor'
                    and stage.get('block')==entry.get('block') and proposal.get('use_seeded_slots')==previous.get('use_seeded_slots')):
                same=True  # The verified held block goes first with its actual arm, irrespective of a proposed grasp.
            if not proposal["retry"] or same:
                raise RuntimeError("No distinct corrective action from this intervention")
            mode="native"
            attempt=retry_folder(entry,proposal)
            run(mode,attempt)
        mode="pack"
        run(mode,attempt)
        outcome["status"] = "recovered"
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError) as error:
        status=("pack_error" if mode=="pack" else "teacher_unsolved" if
                ((attempt/"case-review.json").exists() and (mode=="native" or isinstance(error,RuntimeError)))
                else "infrastructure_error")
        if mode=="case" and not isinstance(error,RuntimeError):
            status="diagnosis_deferred"
        outcome.update(status=status,failed_phase=mode,error=str(error),log=str(attempt/f"{mode}.log"))
    save(case/"outcome.json",outcome)
    return outcome


def driver(args):
    import fcntl
    dev, out = args.dev.resolve(), args.output.resolve()
    if dev.name != "A" or dev.parent.name != "teacher" or not dev.is_dir():
        raise ValueError("Supply the dedicated teacher/A rollout directory")
    if not 1 <= args.limit <= 2:
        raise ValueError("Each round accepts one or two failed cases")
    manifests = sorted(dev.glob("seed-*/result.json"))
    if not manifests:
        raise ValueError("Teacher evaluation has not finished any episodes yet")
    out.mkdir(parents=True, exist_ok=True)
    with (out/"recovery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        selected, skipped = [], []
        for manifest in manifests:
            row = read(manifest)
            if not 372000 <= row["seed"] < 373000 or manifest.parent.name != f"seed-{row['seed']}" or row["condition"] != "A":
                raise ValueError("Teacher seed/condition mismatch; refuse selection and formal sets")
            if row["native_success"] or len(selected) == args.limit:
                continue
            original = manifest.parent
            initial, trace, _ = source_data(original)
            entry = trace_entry(trace, initial)
            if not entry:
                skipped.append(row["seed"])
                continue
            selected.append((original, entry))
        round_name = dev.parent.parent.name
        round_dir = out/round_name
        report = dict(source=str(dev), completed=len(manifests), actual_failures=sum(not read(f)["native_success"] for f in manifests),
                      unlocalized=skipped, selected=[{"origin":str(s),**e} for s,e in selected], results=[])
        save(round_dir/"selection.json", report)
        for source, entry in selected:
            seed = read(source/"result.json")["seed"]
            case = round_dir/f"seed-{seed}"
            report["results"].append(recover_one(source,case,entry,args.gpu,args.timeout))
        entries = {}
        for file in sorted(out.glob("*/seed-*/attempt-*/admitted.json")):
            entry = read(file)
            entries.setdefault(entry["scene"], entry)
        save(out/"pool.json",dict(schema="size-dev-recovery-v1", recovery=list(entries.values())))
        save(round_dir/"summary.json",report)
        return report


def run_bounded(args):
    for _ in range(2):
        report=driver(args)
        if not any(row["status"] in ("infrastructure_error","pack_error") for row in report["results"]):
            return report
    raise RuntimeError("Outstanding infrastructure/encoding error after one retry. See per-case outcome.json.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dev", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--gpu", type=int, choices=(5,6), default=5)
    cli.add_argument("--limit", type=int, default=2)
    cli.add_argument("--timeout", type=int, default=2400)
    cli.add_argument("--worker",choices=("native","pack","case"),help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker == "native":
        native_attempt(args.dev,args.output,read(args.output/"entry.json"))
    elif args.worker == "pack":
        save(args.output/"admitted.json",prepare(args.dev,args.output))
    elif args.worker=="case":
        plan_case(args.output)
    else:
        print(json.dumps(run_bounded(args),ensure_ascii=False),flush=True)
