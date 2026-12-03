"""Use one point-guidance prompt in both existing RPent checkouts; CPU only."""
import json,os,shutil,subprocess,tarfile
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
with tarfile.open(b/'points-prompts.tar') as archive:
 for item in archive:
  target=b/'inference'/item.name
  assert item.isfile() and target.resolve().is_relative_to((b/'inference').resolve())
  target.write_bytes(archive.extractfile(item).read())
results=[]
py='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
for name in ['rpent','rpent-latest']:
 repo=b/name
 for filename in ['visual_guidance.py','agent_tools.py']:
  shutil.copyfile(b/'inference'/filename,repo/'robots/robotwin'/filename)
 p=repo/'robots/robotwin/prompt_bundle.py';text=p.read_text()
 if 'from robots.robotwin.visual_guidance import POINT_GUIDANCE_PROMPT' not in text:
  text=text.replace('from collections.abc import Mapping\n','from collections.abc import Mapping\nfrom robots.robotwin.visual_guidance import POINT_GUIDANCE_PROMPT\n')
 anchor='            prompt["VISUAL GUIDANCE"] = ('
 if anchor in text:
  start=text.index(anchor);end=text.index('\n            )',start)+len('\n            )')
  text=text[:start]+'            prompt["VISUAL GUIDANCE"] = POINT_GUIDANCE_PROMPT'+text[end:]
 p.write_text(text)
 p=repo/'robots/robotwin/primitives.py';text=p.read_text()
 text=text.replace('{arm: left|right, grasp: [u,v]|null, release: [u,v]|null,\n        frame_id: optional source-frame label}',
  '{schema: gr00t2-points-v1, event_points: [\n        {arm: left|right, kind: grasp|release, uv: [u,v]}], frame_id: optional label}')
 p.write_text(text)
 tests=(b/'inference/test_rpent_guidance.py').read_text()
 if name=='rpent':target=repo/'tests/test_robotwin_guidance.py'
 else:
  tests=tests.replace('vla_backend="pi05"','policy_backend="pi05"')
  target=repo/'tests/unit_tests/robots/test_robotwin_guidance.py'
 target.write_text(tests)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',PYTHONPATH=str(repo))
 for test in [target,b/'inference/test_agent_tools.py']:
  result=subprocess.run([py,'-m','pytest',str(test),'-q'],cwd=repo,env=env,text=True,capture_output=True)
  results.append(dict(repo=name,test=str(test),returncode=result.returncode,stdout=result.stdout[-1800:],stderr=result.stderr[-1000:]))
  if result.returncode:print(json.dumps(results));raise SystemExit(result.returncode)
(b/'results/points-adapter-tests-1203.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results))
