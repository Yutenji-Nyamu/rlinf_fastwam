"""Scope lazy planning to the existing shared-policy collector and test imports."""
import hashlib,json,subprocess,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
probe=json.loads((B/'results/lazy-curobo-probe-1205.json').read_text())
assert probe['state_max_error']==0 and max(probe['initial_image_mae'].values())==0
assert probe['planning_status']=='Success' and not any(probe['planners_after_qpos'])
files=[]
for tree in ['rpent']:
 root=B/tree/'robots/robotwin';path=root/'env_server.py';old=path.read_text()
 anchor='    """Construct the only simulator owner used by an RPent run."""\n'
 if 'install_lazy_curobo' not in old:
  assert old.count(anchor)==1
  backup=B/'runtime-before-1205'/f'{tree}-env_server.py';backup.write_text(old)
  path.write_text(old.replace(anchor,anchor+'    from robots.robotwin.lazy_curobo import install_lazy_curobo\n    install_lazy_curobo()\n'))
 (root/'lazy_curobo.py').write_bytes((B/'inference/lazy_curobo.py').read_bytes())
 files += [dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in [path,root/'lazy_curobo.py']]
test=subprocess.run(['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-m','pytest','-q',str(B/'inference/test_lazy_curobo.py')],cwd=B/'inference',capture_output=True,text=True)
assert test.returncode==0,test.stdout+test.stderr
receipt=dict(time=time.time(),files=files,test=test.stdout,probe=probe,scope='new shared-policy environment processes; QPOS unchanged, original planner initialized on demand')
(B/'results/lazy-curobo-deployed-1205.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
