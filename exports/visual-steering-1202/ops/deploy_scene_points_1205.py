import json,shutil,subprocess,tarfile,time
from pathlib import Path
B=Path('/data/chenyiteng/deployment-20261202/visual-steering56');R=B/'rpent'
mapping={'scene_points.py':'robots/robotwin/scene_points.py','recovery_capture.py':'robots/robotwin/recovery_capture.py','test_scene_points.py':'tests/test_scene_points.py'}
with tarfile.open(B/'scene-points-1205.tar.gz') as archive:
 for member in archive:
  assert member.isfile() and member.name in mapping
  dest=R/mapping[member.name]
  if dest.exists():
   backup=B/'runtime-before-1205'/member.name
   if not backup.exists():shutil.copy2(dest,backup)
  dest.write_bytes(archive.extractfile(member).read())
test=subprocess.run(['/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python','-m','pytest','-q','tests/test_scene_points.py','tests/test_recovery_capture.py'],cwd=R,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
print(test.stdout);assert test.returncode==0
record=dict(time=time.time(),files=list(mapping.values()),tests=test.stdout,metadata_only=True,policy_observation_changed=False)
(B/'results/scene-points-deployed-1205.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
