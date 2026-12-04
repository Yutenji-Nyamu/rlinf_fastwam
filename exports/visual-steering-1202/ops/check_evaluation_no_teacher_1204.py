"""A complete policy failure must finish evaluation without invoking a teacher."""
import importlib.util,json,sys,tempfile
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
s=importlib.util.spec_from_file_location('natural_eval',B/'inference/natural_failure_pipeline.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
with tempfile.TemporaryDirectory(prefix='visual-eval-cpu-') as directory:
 root=Path(directory);m.BASE=root;(root/'inference').mkdir()
 (root/'inference/agent_monitor_smoke_argv.json').write_text('[]')
 trial=root/'runs/test/seed-200000/policy';trial.mkdir(parents=True)
 (trial/'collection.json').write_text(json.dumps(dict(policy_actions=4,
  policy_status=dict(eval_success=False,policy_actions=4),run_finished_normally=True)))
 (trial/'process-exit.json').write_text('{"returncode":0}')
 plan=root/'plan.json';plan.write_text(json.dumps(dict(output=str(root/'runs'),physical_gpus=[5,6],
  source_cache=str(root),evaluation_only=True,episodes=[dict(task='test',seed=200000)])))
 def forbidden(*a,**k):raise AssertionError('Evaluation attempted to launch a recovery teacher')
 m.execute=forbidden;sys.argv=['test','--plan',str(plan)]
 assert m.main()==0
 result=json.loads((root/'runs/COLLECTION_COMPLETE.json').read_text())
 assert result['complete'] and result['episodes'][0]['status']=='natural_failure'
 assert result['episodes'][0]['recovery_deferred'] is False
 print(json.dumps(dict(passed=True,policy_failure_retained=True,teacher_not_called=True)))
