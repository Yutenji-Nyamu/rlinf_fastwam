import json
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');r=b/'rpent';slot=b/'slot-01';out=b/'results/rpc-a2b-left-01'
py='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
argv=[py,'-uB',str(b/'inference/rpc_smoke.py'),'--vla-backend','pi05','--pi05-python','/data/chenyiteng/deployment-20261015/rpent-pi05-g4/pi05-runtime/bin/python','--pi05-rlinf-repo','/data/chenyiteng/projects/rlinf-shenzhen/worktrees/sidney-pi05-current-rlinf','--vla-model-path','/data/chenyiteng/models/rlinf-native/sidney-pi05-robotwin-e49e2ab','--robotwin-assets-path','/data/chenyiteng/projects/rlinf-shenzhen/RoboTwin-RLinf-support','--task-name','place_a2b_left','--task-config','demo_clean','--seed','100000','--cuda-device','5','--chunks','1','--output-dir',str(out),'--request-json',str(out/'guidance-request.json'),'--request-wait-seconds','180']
spec=[{'name':'frozen-pi05-guided-rpc','argv':argv,'environment':str(b/'inference-environment.json'),'cwd':str(r),'log':'inference.log','timeout':1200}]
(slot/'commands.json').write_text(json.dumps(spec,indent=2))
print(json.dumps({'commands':spec,'return':'existing Dojo retry owner resumes after run_job returns'}))
