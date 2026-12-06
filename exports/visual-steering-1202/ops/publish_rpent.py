"""Publish only reviewed native RPent changes to the user's existing repository."""
import json,subprocess
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
ssh='ssh -i /home/chenyiteng/.ssh/github_yutenji_account_ed25519 -o IdentitiesOnly=yes -o UserKnownHostsFile=/home/chenyiteng/.ssh/github_rlinf_fastwam_known_hosts -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=15'
url='git@github.com:Yutenji-Nyamu/rlinf_fastwam.git'
common=['robots/robotwin/pi05.py','robots/robotwin/primitives.py','robots/robotwin/prompt_bundle.py','robots/robotwin/visual_guidance.py','robots/robotwin/visual_path_guidance.py','robots/robotwin/agent_tools.py','robots/robotwin/g2_monitor_example.py','robots/robotwin/toolkit.py','tests/unit_tests/robots/robotwin/test_guided_stage_tools.py']
cases=[('rpent','codex/rpent-visual-steering-20261202',common+['rpent/planner/codex.py','tests/test_robotwin_guidance.py','robots/robotwin/rlinf_env.py','robots/robotwin/recovery_capture.py','tests/test_recovery_capture.py']),('rpent-latest','codex/rpent-latest-visual-steering-20261202',common+['robots/robotwin/agent_tools.py','tests/unit_tests/robots/robotwin/test_guided_stage_tools.py','robots/robotwin/robot_spec.py','robots/robotwin/toolkit.py','rpent/components/models/backends.py','tests/unit_tests/robots/robotwin/test_robotwin_toolkit_contracts.py','tests/unit_tests/robots/test_robotwin_guidance.py','tests/unit_tests/robots/test_robotwin_guidance_registration.py'])]
receipts=[]
for name,branch,files in cases:
 files += ['robots/robotwin/lazy_curobo.py','robots/robotwin/release_monitor_example.py']
 if name=='rpent':files=files+['robots/robotwin/collection_rendering.py','robots/robotwin/env_server.py','robots/robotwin/scene_points.py','robots/robotwin/expert_stages.py','tests/test_scene_points.py','tests/test_lazy_curobo.py']
 else:files+=['components/sim/robotwin/env_server.py','robots/robotwin/collection_rendering.py']
 r=b/name
 def git(*args):return subprocess.check_output(['git',*args],cwd=r,text=True,stderr=subprocess.STDOUT)
 assert git('branch','--show-current').strip()==branch
 for f in files:
  p=r/f;data=p.read_bytes();p.write_bytes(data.replace(b'\r\n',b'\n'))
 git('config','user.name','Yutenji-Nyamu');git('config','user.email','1842710211@qq.com');git('config','core.sshCommand',ssh)
 if 'publication' not in git('remote').split():git('remote','add','publication',url)
 assert git('remote','get-url','publication').strip()==url
 git('add','--',*files);git('diff','--cached','--check')
 changed=git('diff','--cached','--name-only').splitlines();assert set(changed)<=set(files)
 if changed:print(git('commit','-s','-m','chore(robotwin): synchronize reviewed monitor and camera helpers'),flush=True)
 head=git('rev-parse','HEAD').strip()
 print(git('push','publication','HEAD:refs/heads/'+branch),flush=True)
 remote=git('ls-remote','publication','refs/heads/'+branch).split()[0];assert remote==head
 receipt={'repo':url,'branch':branch,'commit':head,'files':files,'verified_remote':True}
 receipts.append(receipt);print(json.dumps(receipt),flush=True)
(b/'results/published-rpent.json').write_text(json.dumps(receipts,indent=2))
