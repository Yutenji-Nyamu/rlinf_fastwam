"""Publish the reviewed native SFT changes, project sources and light evidence."""
import json,subprocess,tarfile,sys
from pathlib import Path
b=Path('/data/chenyiteng/deployment-20261202/visual-steering56');r=b/'rlinf'
branch='codex/visual-steering-sft-20261202'
url='git@github.com:Yutenji-Nyamu/rlinf_fastwam.git'
native=['rlinf/data/datasets/openpi_rlinf/official_sft_data_loader.py','rlinf/hybrid_engines/fsdp/strategy/fsdp.py','rlinf/hybrid_engines/fsdp/utils.py','rlinf/models/embodiment/openpi/__init__.py','rlinf/models/embodiment/openpi/openpi_action_model.py','rlinf/workers/sft/fsdp_vla_sft_worker.py','rlinf/workers/sft/visual_sft_benchmark_worker.py']
files=[]
project_docs={'README.md','HANDOFF_VISUAL_STEERING_20261202.md','REUSE.md','DESIGN.md','EXECUTION.md',
              'PLAN.md','RESULTS.md','RUN.md','GPU_HANDOFF.md','ISSUES.md','OPERATIONS.md'}
payload=Path(sys.argv[1]) if len(sys.argv)>1 else b/'source-payload.tar.gz'
assert payload.resolve().parent==b.resolve()
with tarfile.open(payload) as tf:
 for item in tf:
  rel=Path(item.name)
  assert item.isfile() and (item.name.startswith(('exports/visual-steering-1202/','docs/rpent_robotwin_pi05/visual_steering_20261202/'))
                            or rel.parent.as_posix()=='docs/rpent_robotwin_pi05' and rel.name in project_docs)
  path=r/item.name;assert path.resolve().is_relative_to(r.resolve())
  assert not set(Path(item.name).parts)&{'private','upstream','__pycache__'}
  data=tf.extractfile(item).read()
  if path.suffix in ('.py','.sh','.md','.txt','.json','.yaml'):data=data.rstrip(b'\r\n')+b'\n'
  path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data);files.append(item.name)
for name in native:
 p=r/name;p.write_bytes(p.read_bytes().replace(b'\r\n',b'\n'))
def git(*args):
 p=subprocess.run(['git',*args],cwd=r,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 if p.returncode:
  print(p.stdout,flush=True)
  raise RuntimeError(f'git {args[0]} failed with {p.returncode}')
 return p.stdout
assert git('branch','--show-current').strip()==branch
git('config','user.name','Yutenji-Nyamu');git('config','user.email','1842710211@qq.com')
git('config','core.sshCommand','ssh -i /home/chenyiteng/.ssh/github_yutenji_account_ed25519 -o IdentitiesOnly=yes -o UserKnownHostsFile=/home/chenyiteng/.ssh/github_rlinf_fastwam_known_hosts -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=15')
if 'publication' not in git('remote').split():git('remote','add','publication',url)
assert git('remote','get-url','publication').strip()==url
prompts=[f for f in files if f.endswith('.txt')]
git('add','--',*native,*[f for f in files if f not in prompts])
git('add','-f','--',*prompts)  # Repository-wide *.txt ignore; reviewed source only.
retired='exports/visual-steering-1202/public/failed-online-commands-1206.json'
gallery='exports/visual-steering-1202/gallery/local-review.html'
retire_failed_preview=gallery in files and retired not in files and 'data-source="failed"' not in (r/gallery).read_text()
if retire_failed_preview:git('rm','--ignore-unmatch','--',retired)
git('diff','--cached','--check')
changed=git('diff','--cached','--name-only').splitlines();assert set(changed)<=set(native+files+([retired] if retire_failed_preview else []))
if changed:print(git('commit','-s','-m',sys.argv[2] if len(sys.argv)>2 else 'fix: align RoboTwin50 high-level goals and review rendered labels'),flush=True)
head=git('rev-parse','HEAD').strip()
print(git('push','publication','HEAD:refs/heads/'+branch),flush=True)
remote=git('ls-remote','publication','refs/heads/'+branch).split()[0];assert remote==head
record={'repo':url,'branch':branch,'commit':head,'native_files':native,'payload_files':len(files),'verified_remote':True}
(b/'results/published-sft.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
