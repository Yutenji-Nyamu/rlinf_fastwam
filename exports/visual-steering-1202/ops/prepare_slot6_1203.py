import json, os, subprocess, tarfile
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56'); slot=b/'slot-06-1203'
with tarfile.open(b/'increment-1203.tar') as archive:
 for member in archive.getmembers():
  assert member.isfile() and '..' not in Path(member.name).parts and not member.name.startswith('/')
 archive.extractall(b)
py='/data/chenyiteng/projects/rpent_robotwin_lingbotvla/.venv-robotwin/bin/python'
env=json.loads((b/'inference-environment.json').read_text());env['CUDA_VISIBLE_DEVICES']=''
env['RPENT_VISUAL_STAGE_TOOLS']='1'
for repo in ['rpent','rpent-latest']:
 subprocess.run([py,'-B',str(b/'inference/apply_agent_tools_patch.py'),'--repo',str(b/repo)],env=env,check=True)
 (b/repo/'robots/robotwin/visual_guidance.py').write_bytes((b/'inference/visual_guidance.py').read_bytes())
subprocess.run([py,'-B','-m','pytest','-q',str(b/'inference/test_agent_tools.py')],cwd=b/'rpent',env=env,check=True)
slot.mkdir(exist_ok=True)
(slot/'pose_job.py').write_bytes((b/'ops/pose_job.py').read_bytes())
e=json.loads((b/'sft-environment.json').read_text())
e.update(SFT_MICROBATCH='8',SFT_RECEIPT_DIR=str(b/'training/runs/benchmark1203-micro8'))
(slot/'micro8-environment.json').write_text(json.dumps(e,indent=2))
spec=[dict(name='sft-micro8',argv=['bash',str(b/'training/launch_sft.sh'),'sidney_visual_benchmark','VisualSteeringSftBenchmarkMicro8'],environment=str(slot/'micro8-environment.json'),cwd=str(b/'rlinf'),log='micro8.log',timeout=1250)]
e=json.loads((b/'inference-environment.json').read_text());e['RPENT_VISUAL_STAGE_TOOLS']='1'
(slot/'inference-environment.json').write_text(json.dumps(e,indent=2))
base=json.loads((b/'slot-05-1203/commands.json').read_text())[-1]
monitor=json.loads(json.dumps(base));monitor.update(name='larger-marker-resident-monitor',log='monitor.log',environment=str(slot/'inference-environment.json'))
argv=monitor['argv'];argv[argv.index('--output-dir')+1]=str(b/'results/monitor-1203-01')
argv+=['--monitor-code-file',str(b/'inference/release_monitor_example.py')]
spec.append(monitor)
recovery=json.loads(json.dumps(base));recovery.update(name='controlled-drop-recovery',log='recovery.log',environment=str(slot/'inference-environment.json'))
argv=recovery['argv'];i=argv.index('--max-policy-chunks');del argv[i:i+2]
out=b/'results/recovery-1203-01';argv[argv.index('--output-dir')+1]=str(out)
argv+=['--replay-source-run',str(b/'results/behavior-1203-01'),'--replay-prefix-steps','100',
       '--perturbation-script',str(b/'inference/controlled_release_left.py'),
       '--teacher-script',str(out/'teacher.py'),'--teacher-wait-seconds','180']
spec.append(recovery)
spec.append(dict(name='codex-registers-resident-monitor',
 argv=json.loads((b/'inference/agent_monitor_smoke_argv.json').read_text()),
 environment=str(slot/'inference-environment.json'),cwd=str(b/'rpent'),log='agent-monitor.log',timeout=1200))
(slot/'commands.json').write_text(json.dumps(spec,indent=2))
print(json.dumps(dict(root=str(slot),commands=spec)))
