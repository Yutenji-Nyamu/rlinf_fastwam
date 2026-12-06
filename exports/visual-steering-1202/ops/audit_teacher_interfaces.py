"""Count what the executed offline teacher programs actually referenced before native stages shipped."""
import ast
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
CUTOFF=datetime(2026,12,6,20,32,tzinfo=timezone(timedelta(hours=8)))


def main():
    root=Path(json.loads((BASE/'collection-queue.json').read_bytes())['output'])
    counts=Counter()
    cases=set()
    tasks=set()
    revisions=set()
    for path in root.glob('*/seed-*/recovery-[0-9][0-9]/teacher_program.executed.py'):
        if path.stat().st_mtime>CUTOFF.timestamp():continue
        code=path.read_bytes()
        tree=ast.parse(code)
        attrs={node.attr for node in ast.walk(tree) if isinstance(node,ast.Attribute)}
        literals={node.value for node in ast.walk(tree) if isinstance(node,ast.Constant) and isinstance(node.value,str)}
        counts['executed_programs']+=1
        counts['low_level_motion_api']+=bool({'move_to','move_to_candidates','release','set_gripper'}&attrs)
        counts['world_xyz_image_lookup']+='world_xyz' in literals
        counts['task_specific_native_outcome_query']+='measure_placement' in attrs
        counts['official_hanging_pose_query']+='mug_hang_poses' in attrs
        counts['shared_official_stage_api']+='run_expert_stage' in attrs
        tasks.add(path.parents[2].name)
        cases.add(path.parents[1])
        revisions.add(hashlib.sha256(code).hexdigest())
    result=dict(through=CUTOFF.isoformat(),scope='Executed numbered recovery programs. Counts refer to API references in the code, not call frequencies. Targeted rechecks are excluded.',
                tasks=len(tasks),scenes=len(cases),distinct_programs=len(revisions),counts=dict(counts))
    (BASE/'results/teacher-interface-audit-1206.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
    live=Counter()
    tasks_with_state=Counter()
    handle_examples=[]
    direct_cases=[]
    for path in root.glob('*/seed-*/recovery-[0-9][0-9]/expert-scene.json'):
        task=path.parents[2].name
        scene=json.loads(path.read_bytes())
        tasks_with_state[task]+=1
        pot_points=scene.get('pot',{}).get('points',{})
        has_handles=task=='lift_pot' and {'contact:0','contact:1'}<=pot_points.keys()
        if has_handles:
            live['pot_with_both_native_handle_points']+=1
        metadata=path.parent/'teacher.json'
        if metadata.is_file():
            candidate=json.loads(metadata.read_bytes())
            if candidate.get('execution_evidence',{}).get('native_expert_scene_and_stages'):
                live['model_received_native_inventory']+=1
                if has_handles:
                    live['pot_both_handle_names_in_prompt_and_xyz_in_teacher_api']+=1
                    if len(handle_examples)<3:
                        handle_examples.append(dict(seed=path.parents[1].name,attempt=path.parent.name,
                                                    left_handle_xyz_m=pot_points['contact:0'],right_handle_xyz_m=pot_points['contact:1']))
            if candidate.get('model_configuration',{}).get('model')=='official-task-code':
                live['direct_official_teacher']+=1
                final_path=path.parent/'receipt.json'
                final=json.loads(final_path.read_bytes()) if final_path.is_file() else {}
                passed=final.get('successful_teacher_candidate')
                live['direct_finished_native']+=passed is not None
                live['direct_native_success']+=passed is True
                direct_cases.append(dict(task=task,seed=path.parents[1].name,attempt=path.parent.name,
                                         native_success=passed,corrective_action=final.get('has_corrective_action'),
                                         prefix=final.get('replayed_policy_actions'),
                                         recorded_actions=final.get('final_status',{}).get('native_actions')))
        call_receipt=path.parent/'native-teacher-calls.json'
        if call_receipt.is_file():
            actual=json.loads(call_receipt.read_bytes())
            live['programs_with_finished_call_record']+=1
            live['programs_using_native_geometry_or_stage']+=bool(actual)
    report=dict(snapshot=datetime.now().astimezone().isoformat(timespec='seconds'),
                regular_queue_snapshots=dict(tasks_with_state),counts=dict(live),handle_examples=handle_examples,
                direct_cases=sorted(direct_cases,key=lambda row:(row['task'],row['seed'],row['attempt'])))
    (BASE/'results/active-official-teacher-1206.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
