import importlib.util,json
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
s=importlib.util.spec_from_file_location('collection',b/'inference/natural_failure_pipeline.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
zero=dict(policy_actions=0)
assert m.rejected_initialization(zero,'RoboTwin exact seed mismatch: requested 3, initialized 4','')['suggested_seed']==4
assert m.rejected_initialization(zero,'env.reset: SubEnv 0 reset error:','Objects is unstable in seed(3)')['reason'].startswith('native object')
assert m.rejected_initialization(zero,'connection refused','') is None
assert m.rejected_initialization(dict(policy_actions=50),'SubEnv 0 reset error','Objects is unstable in seed(3)') is None
full=dict(policy_actions=400,policy_status=dict(eval_success=False,policy_actions=400),run_finished_normally=True)
assert m.is_finished_failure(full,0)
assert not m.is_finished_failure({**full,'policy_actions':435},143)
assert not m.is_finished_failure({**full,'run_finished_normally':False},143)
print(json.dumps(dict(checks=7,passed=True)))
