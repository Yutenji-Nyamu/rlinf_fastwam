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

if __name__=='__main__':main()
