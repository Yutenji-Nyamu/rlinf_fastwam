"""Exercise the existing point/tool contracts on both adapter checkouts (CPU)."""
import json,os,subprocess
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56')
py='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
cases=[('rpent',['tests/test_robotwin_guidance.py','tests/test_recovery_capture.py',
                'tests/unit_tests/robots/robotwin/test_guided_stage_tools.py']),
       ('rpent-latest',['tests/unit_tests/robots/test_robotwin_guidance.py',
                        'tests/unit_tests/robots/test_robotwin_guidance_registration.py',
                        'tests/unit_tests/robots/robotwin/test_guided_stage_tools.py'])]
rows=[]
for name,tests in cases:
    repo=b/name;env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(repo),OMP_NUM_THREADS='1')
    result=subprocess.run([py,'-B','-m','pytest','-q',*tests],cwd=repo,env=env,text=True,capture_output=True)
    row=dict(repo=name,returncode=result.returncode,output=(result.stdout+result.stderr)[-3000:]);rows.append(row)
    print(json.dumps(row),flush=True)
    assert result.returncode==0
(b/'results/contact-adapters-check.json').write_text(json.dumps(rows,indent=2))
