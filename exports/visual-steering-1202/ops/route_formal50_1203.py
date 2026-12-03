"""Keep one SFT after GRPO, now requiring the complete joint 50-task input."""
import json
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
p=b/'formal-queue.json';plan=json.loads(p.read_text())
assert plan['configs']==['sidney_visual']
assert not (b/'formal-complete.json').exists()
old=plan.get('dataset_complete')
plan['dataset_complete']='/data2/chenyiteng/visual-steering-20261203/robotwin50/joint/BUILD_COMPLETE.json'
plan['data_scope']='all_50_tasks_joint_visual_and_current_subtask_language'
tmp=p.with_suffix('.next');tmp.write_text(json.dumps(plan,indent=2));tmp.replace(p)
print(json.dumps(dict(before=old,plan=plan)))
